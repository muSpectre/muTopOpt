"""
The optimizers on fields against NuMPI's, which muTopOpt ran up to 1.6:
``optimize_bounded_lbfgs`` against ``NuMPI.Optimization.l_bfgs_subspace``
and ``optimize_trust_region`` against ``NuMPI.Optimization.tr_newton_bounded``,
wired to the problem as muTopOpt 1.6 did. muGrid's kernels round differently
from NuMPI's numpy arithmetic, so the objectives agree iterate by iterate to
the accuracy of the inner solves, not bitwise.

NuMPI comes with the test extra; without it these tests are skipped.
"""
import numpy as np
import pytest

import muGrid

from muTopOpt import (
    Homogenization,
    PhaseFieldRegularization,
    SimpMaterial,
    StressTargetProblem,
)
from muTopOpt.loadcases import isotropic_stiffness_tensor, target_load_cases
from muTopOpt.optimize import (
    AdaptiveInnerTolerance,
    _gradient_scale,
    initial_density,
    optimize_bounded_lbfgs,
    optimize_trust_region,
)

pytestmark = pytest.mark.skipif(
    muGrid.Communicator.world().size > 1, reason="serial test")

#: Tolerance of every inner solve: the objectives then agree to round-off
CG_TOL = 1e-10


def make_problem(hessian):
    material = SimpMaterial(E_solid=1.0, nu=0.3, penalty=3.0, void_ratio=1e-3)
    homogenization = Homogenization((16, 16), material, cg_tol=CG_TOL,
                                    cg_maxiter=2000)
    cases = target_load_cases(
        2, isotropic_stiffness_tensor(2, K=0.08, G=0.03), magnitude=0.01)
    regularization = PhaseFieldRegularization(homogenization)
    problem = StressTargetProblem(homogenization, cases,
                                  regularization=regularization,
                                  hessian=hessian)
    rho0 = initial_density(homogenization.nb_grid_pts, kind="random", seed=0)
    return problem, rho0


def numpi_optimization(name):
    optimization = pytest.importorskip("NuMPI.Optimization")
    if not hasattr(optimization, name):
        pytest.skip(f"NuMPI without {name}")
    return getattr(optimization, name)


def test_bounded_lbfgs_follows_numpi():
    l_bfgs_subspace = numpi_optimization("l_bfgs_subspace")
    maxiter = 12

    problem, rho0 = make_problem(hessian=False)
    reference = []
    result = l_bfgs_subspace(
        problem.objective_and_gradient, np.asarray(rho0, dtype=float),
        bounds_lo=0.0, bounds_hi=1.0, gtol=2.5 * _gradient_scale(problem),
        maxiter=maxiter, maxcor=10, comm=problem.h.comm,
        callback=lambda x: reference.append(problem.last["objective"]))

    problem, rho0 = make_problem(hessian=False)
    rho, info = optimize_bounded_lbfgs(problem, rho0, maxiter=maxiter)

    assert info["nit"] == result.nit
    np.testing.assert_allclose(info["history"], reference, rtol=1e-8)
    np.testing.assert_allclose(rho, result.x, atol=1e-6)


def test_trust_region_follows_numpi():
    tr_newton_bounded = numpi_optimization("tr_newton_bounded")
    maxiter = 12

    # muTopOpt 1.6's wiring, with the inner tolerances fixed at CG_TOL
    problem, rho0 = make_problem(hessian=True)
    problem.inner_tolerance = AdaptiveInnerTolerance(CG_TOL, CG_TOL)
    reference = []

    def hessp(x, v):
        problem.ensure_state(x)
        return problem.hessian_vector_product(v, rtol=CG_TOL)

    def fun_error():
        return float(sum(abs(c) for c in problem.last["corrections"]))

    result = tr_newton_bounded(
        problem.objective_and_gradient, np.asarray(rho0, dtype=float), hessp,
        bounds_lo=0.0, bounds_hi=1.0, gtol=2.5 * _gradient_scale(problem),
        maxiter=maxiter, delta0=0.05, delta_max=0.5, eta=0.1,
        fun_error=fun_error, request_accuracy=lambda target: None,
        eta_f=0.25, comm=problem.h.comm,
        callback=lambda x: reference.append(problem.last["objective"]))

    problem, rho0 = make_problem(hessian=True)
    rho, info = optimize_trust_region(
        problem, rho0, maxiter=maxiter, cg_tol_start=CG_TOL,
        cg_tol_min=CG_TOL, hv_rtol=CG_TOL)

    assert info["nit"] == result.nit
    assert info["nb_hessp"] == result.nb_hessp
    np.testing.assert_allclose(info["history"], reference, rtol=1e-8)
    np.testing.assert_allclose(rho, result.x, atol=1e-6)
