"""
Tests for what an energy-stopped solve (``cg_stop="energy"``) does when CG
does not converge: a breakdown raises and leaves no warm start behind.
"""
import numpy as np
import pytest

from muGrid.Solvers import ConvergenceError

from muTopOpt import Homogenization, SimpMaterial, StressTargetProblem
from muTopOpt import homogenization
from muTopOpt.loadcases import isotropic_stiffness_tensor, target_load_cases

if homogenization.conjugate_gradients_energy is None:
    pytest.skip("needs muGrid.Solvers.conjugate_gradients_energy",
                allow_module_level=True)

N = 16
STRAIN = np.array([[1.0, 0.0], [0.0, 0.0]])


def design():
    return np.random.default_rng(0).uniform(0.3, 0.7, (N, N))


def make_homogenization(**options):
    options.setdefault("cg_stop", "energy")
    material = SimpMaterial(E_solid=1.0, nu=0.3, penalty=3.0, void_ratio=1e-2)
    h = Homogenization((N, N), material, cg_tol=1e-7, **options)
    h.set_density(design())
    return h


def make_problem(h):
    cases = target_load_cases(
        2, isotropic_stiffness_tensor(2, K=0.15, G=0.08), magnitude=0.01)
    return StressTargetProblem(h, cases, warm_start="device")


def not_a_number(source, result):
    result.s[...] = np.nan


def negated(source, result):
    result.s[...] *= -1.0


def break_operator(h, first_call, damage):
    """From its ``first_call``-th product on, the operator of ``h`` returns
    ``damage`` of the product. The energy-stopped CG forms K x_0 first, so
    product ``k + 1`` belongs to iteration ``k``."""
    healthy = h._hessp
    calls = {"n": 0}

    def hessp(source, result):
        healthy(source, result)
        calls["n"] += 1
        if calls["n"] >= first_call:
            damage(source, result)

    h._hessp = hessp


def break_preconditioner(h, first_call, damage):
    """As :func:`break_operator` for the preconditioner, whose call ``k + 1``
    belongs to iteration ``k``."""
    healthy = h._prec
    calls = {"n": 0}

    def prec(source, result):
        healthy(source, result)
        calls["n"] += 1
        if calls["n"] >= first_call:
            damage(source, result)

    h._prec = prec


BREAKDOWNS = {
    "NaN from the operator at the start": (break_operator, 1, not_a_number),
    "NaN from the operator": (break_operator, 5, not_a_number),
    "indefinite operator": (break_operator, 5, negated),
    "NaN from the preconditioner at the start":
        (break_preconditioner, 1, not_a_number),
    "indefinite preconditioner at the start":
        (break_preconditioner, 1, negated),
    "NaN from the preconditioner": (break_preconditioner, 4, not_a_number),
    "indefinite preconditioner": (break_preconditioner, 4, negated),
}


@pytest.mark.parametrize("breakdown", BREAKDOWNS)
def test_breakdown_raises(breakdown):
    """A NaN, or an operator or preconditioner that is not positive
    definite, is an error at any iteration, not a less accurate solve."""
    sabotage, first_call, damage = BREAKDOWNS[breakdown]
    h = make_homogenization()
    u = h.vector_field("u")
    sabotage(h, first_call, damage)
    with pytest.raises(ConvergenceError):
        h.solve_macro(STRAIN, u)
    assert h.cg_stagnation_count == 0
    # nothing of the broken solve is left to start the next one from
    assert not np.any(h.to_host(u.p))


def test_breakdown_at_the_last_iteration_raises():
    """A preconditioner that turns indefinite in the very iteration the cap
    allows is a breakdown, not the cap."""
    h = make_homogenization()
    u = h.vector_field("u")
    break_preconditioner(h, 4, negated)
    with pytest.raises(ConvergenceError, match="not positive definite"):
        h.solve_macro(STRAIN, u, maxiter=3)


def test_breakdown_does_not_replace_the_warm_start():
    """The evaluation fails and the vectors kept for the next one are those
    of the last evaluation that worked."""
    h = make_homogenization()
    problem = make_problem(h)
    rho = design()
    f, _ = problem.objective_and_gradient(rho)
    kept = {key: np.array(h.to_host(field.s))
            for key, field in problem.warm_starts._kept.items()}
    assert len(kept) == 6
    healthy = h._hessp
    break_operator(h, 4, not_a_number)
    with pytest.raises(ConvergenceError):
        problem.objective_and_gradient(np.clip(rho + 1e-3, 0, 1))
    for key, field in problem.warm_starts._kept.items():
        np.testing.assert_array_equal(h.to_host(field.s), kept[key])
    # and the problem works again once the operator does
    h._hessp = healthy
    assert problem.objective_and_gradient(rho)[0] == pytest.approx(f)
