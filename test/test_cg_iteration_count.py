"""The number of CG iterations a solve reports is the number it took: on a
homogeneous cell the Green preconditioner is the exact inverse of the
stiffness, so CG converges in one iteration."""

import numpy as np
import pytest

from muTopOpt import Homogenization, SimpMaterial


@pytest.mark.parametrize("cg_stop", ["residual", "energy"])
@pytest.mark.parametrize("dim", [2, 3])
def test_green_solves_a_homogeneous_cell_in_one_iteration(dim, cg_stop):
    material = SimpMaterial(E_solid=1.0, nu=0.3, penalty=3.0, void_ratio=1e-3)
    h = Homogenization((8,) * dim, material, preconditioner="green",
                       cg_tol=1e-8, cg_stop=cg_stop, cg_delay=2)
    h.set_density(np.full(h.nb_pixels, 0.5))
    b, x = h.vector_field("b"), h.vector_field("x")
    rhs = np.random.default_rng(0).standard_normal(b.p.shape)
    rhs -= rhs.reshape(dim, -1).mean(axis=1).reshape((dim,) + (1,) * dim)
    b.p[...] = h.to_device(rhs)
    h.solve_rhs(b, x)
    if cg_stop == "residual":
        assert h.last_cg_iters == 1
    else:
        # the energy estimate needs a few more steps than the solution
        assert h.last_cg_iters <= 4
    Kx = h.vector_field("Kx")
    h._hessp(x, Kx)
    assert np.linalg.norm(h.to_host(Kx.p) - rhs) <= 1e-8 * np.linalg.norm(rhs)
