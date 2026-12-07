#
# Copyright 2026 Lars Pastewka
#
# MIT License (see LICENSE)
#
"""
Stress-matching topology optimization problem.

Objective. For load cases Γ with prescribed macro strain ``Ē^Γ``, target
stress ``σ*^Γ`` and weight ``a_Γ``, minimize over the density ``ρ ∈ [0, 1]``

    f(ρ) = Σ_Γ a_Γ ‖σ̄^Γ(ρ) − σ*^Γ‖² / ‖σ*^Γ‖²  +  f_reg(ρ),

with Frobenius norms, the homogenized stress
``σ̄^Γ = (1/V) ∫ C(ρ):(Ē^Γ + ∇ˢu^Γ) dV`` and the fluctuation ``u^Γ`` solving
the cell problem ``K(ρ) u^Γ = b^Γ = −Bᵀ C(ρ):Ē^Γ`` (see
:mod:`muTopOpt.homogenization`). ``f_reg`` is the phase-field term of
:mod:`muTopOpt.regularization`. In 2D, 3 independent load cases constrain
the effective stiffness, in 3D 6 (:mod:`muTopOpt.loadcases`).

Energy objective. A load case with ``energy_terms`` (see
:class:`LoadCase` and :func:`muTopOpt.loadcases.energy_load_cases`) matches
energies instead of stresses,

    f^Γ = a_Γ Σ_k c_k (E_k : σ̄^Γ − W*_k)² / W*_k²,   W*_k = E_k : C* : Ē^Γ,

with "left" strains ``E_k``. Each entry ``C̄_ijkl`` of the effective
stiffness then enters with the weight of its own target, so small entries
(the off-diagonal ones that make a material auxetic) count as much as large
ones; the stress objective weighs every entry of a column by the norm of the
whole column. Everything below holds for both: only ``f^Γ`` and its
derivative ``S^Γ = ∂f^Γ/∂σ̄^Γ`` differ.

Adjoint gradient. With ``S^Γ = ∂f/∂σ̄^Γ`` (for the stress objective
``2 a_Γ (σ̄^Γ − σ*^Γ)/‖σ*^Γ‖²``) the
Lagrangian

    L(ρ, u, v) = f + Σ_Γ v^Γᵀ (K u^Γ − b^Γ)

is stationary in ``u^Γ`` when the adjoint (costate) ``v^Γ`` solves

    K v^Γ = −∂f/∂u^Γ = −(1/V) Bᵀ C:S^Γ.

``K`` is symmetric, so the adjoint problem uses the same operator and the
same preconditioner as the forward problem. The total derivative is then

    df/dρ_e = ∫_e (Ē^Γ + ∇ˢu^Γ) : ∂C/∂ρ_e : (S^Γ/V + ∇ˢv^Γ) dV + ∂f_reg/∂ρ_e,

summed over Γ: the macro part ``S^Γ/V`` of the costate strain carries the
explicit dependence of ``σ̄^Γ`` on ``ρ``. Since ``∂C/∂ρ_e = 2 μ'(ρ_e) G +
λ'(ρ_e) V`` (the SIMP derivatives of :mod:`muTopOpt.material`), the fused
``compute_sensitivity`` kernel only returns the two geometric contractions
``g_shear = ∫_e ε(u):ε(v)`` and ``g_vol = ∫_e tr ε(u) tr ε(v)`` of the total
strains, and ``df/dρ_e = Σ_Γ [2 μ' g_shear + λ' g_vol]``.

Adjoint-corrected objective. The CG solves are truncated at a relative
tolerance, leaving residuals ``r^Γ = b^Γ − K u^Γ``. The reported objective is
``L = f − Σ_Γ v^Γᵀ r^Γ`` rather than ``f``: because the adjoint equation
makes ``∂f/∂u δu + vᵀ K δu`` vanish, the first-order effect of the forward
solve error cancels, so ``L`` differs from the exact objective by a term of
the order of the product of the forward and adjoint solve errors,
``O(rtol²)``, whereas ``f`` differs by ``O(rtol)``. ``L`` is also exactly
the function whose ``ρ``-derivative the adjoint gradient is, which keeps line
searches consistent with loose inner tolerances.

Hessian-vector products. :meth:`StressTargetProblem.hessian_vector_product`
differentiates the gradient once more along a direction ``δρ`` (second-order
adjoint): per load case one forward-sensitivity solve for ``δu`` and one
second-adjoint solve for ``δv``, again with ``K`` and its preconditioner.

Nodal design. With ``design="nodal"`` the design variable is a nodal density;
the element densities are its exact element averages
(:class:`muTopOpt.nodal.NodalElementMap`) and the element gradient is pulled
back with the transpose of that map.
"""

from dataclasses import dataclass

import numpy as np
from muGrid import linalg

from .timing import timer


@dataclass
class LoadCase:
    """A prescribed macro strain and what the homogenized stress it produces
    is compared with.

    Without ``energy_terms`` the stress itself is matched (the stress
    objective of the module docstring). With ``energy_terms``, a list of
    ``(E_k, W*_k, c_k)``, the energies ``W_k = E_k : σ̄`` of the stress with
    the "left" strains ``E_k`` are matched to their targets ``W*_k``
    instead (the energy objective), with the weights ``c_k``.
    """
    macro_strain: np.ndarray  # (dim, dim)
    target_stress: np.ndarray  # (dim, dim)
    weight: float = 1.0
    energy_terms: list = None  # [(left strain, target energy, weight), ...]

    def misfit(self, stress):
        """This case's part ``f^Γ`` of the objective for the homogenized
        stress ``σ̄`` and its derivative ``S^Γ = ∂f^Γ/∂σ̄``."""
        if self.energy_terms is None:
            norm = float(np.sum(self.target_stress**2))
            difference = stress - self.target_stress
            return (self.weight * float(np.sum(difference**2)) / norm,
                    2.0 * self.weight * difference / norm)
        value = 0.0
        derivative = np.zeros_like(stress)
        for left, target, c in self.energy_terms:
            relative = (float(np.sum(left * stress)) - target) / target
            value += c * relative**2
            derivative += 2.0 * c * relative / target * left
        return self.weight * value, self.weight * derivative

    def misfit_derivative_increment(self, stress_increment):
        """Change ``δS^Γ`` of the derivative for a change ``δσ̄`` of the
        stress (the misfit is quadratic in the stress, so this is linear)."""
        if self.energy_terms is None:
            norm = float(np.sum(self.target_stress**2))
            return 2.0 * self.weight * stress_increment / norm
        increment = np.zeros_like(stress_increment)
        for left, target, c in self.energy_terms:
            increment += (2.0 * c * float(np.sum(left * stress_increment))
                          / target**2 * left)
        return self.weight * increment


class StressTargetProblem:
    def __init__(self, homogenization, load_cases, regularization=None,
                 design="element", consistent_objective=True, hessian=False,
                 hv_warm_start=False, warm_start=None):
        """Stress-matching objective over a set of load cases (see the module
        docstring for the mathematics).

        Parameters
        ----------
        homogenization : Homogenization
            Solver of the cell problem; its material and preconditioner are
            updated on every evaluation.
        load_cases : sequence of LoadCase
            Macro strains, target stresses and weights (any object with
            ``macro_strain``, ``target_stress`` and ``weight`` attributes).
        regularization : object, optional
            A :class:`~muTopOpt.regularization.PhaseFieldRegularization` or
            :class:`~muTopOpt.regularization.NodalPhaseFieldRegularization`
            (default None: no regularization). Added to the objective,
            gradient and Hessian-vector product; it acts on the design
            variable itself (nodal for the nodal design).
        design : {"element", "nodal"}, optional
            ``"element"`` (default) optimizes a per-pixel density; the
            material of element ``e`` is ``C(ρ_e)``. ``"nodal"`` optimizes a
            *nodal* FE density whose exact element averages ``ρ_e`` (see
            :class:`muTopOpt.nodal.NodalElementMap`) set the material, so
            every nodal degree of freedom couples its ``2^d`` adjacent
            elements -- an implicit sensitivity filter. Pair it with
            :class:`~muTopOpt.regularization.NodalPhaseFieldRegularization`.
        consistent_objective : bool, optional
            If True (default), report the adjoint-corrected Lagrangian
            ``L = f − Σ_Γ v^Γᵀ r^Γ`` instead of ``f``. ``L`` is second-order
            accurate in the CG tolerance and is exactly the function whose
            derivative the adjoint gradient is, so loose inner tolerances
            (e.g. ``cg_tol ~ 1e-3``) still give consistent L-BFGS line
            searches. The correction vanishes for converged solves. The
            remaining ``O(rtol²)`` error means values computed at
            *different* inner tolerances are not directly comparable: when an
            adaptive controller tightens the tolerance between outer
            iterates, the reported objective can increase by up to the old
            tolerance's evaluation error (bounded by
            ``sum(|last['corrections']|)``) although the true objective
            decreased. Compare values at equal ``cg_rtol`` only (both are
            recorded in :attr:`last`).
        hessian : bool, optional
            If True, enable exact (second-order adjoint) Hessian-vector
            products (:meth:`hessian_vector_product`, used by the
            trust-region Newton-CG optimizer). This keeps the forward and
            adjoint solutions of every load case resident (two vector fields
            per case) plus shared scratch, so it is opt-in (default False).
        hv_warm_start : bool, optional
            Only with ``hessian=True``. If True, keep the two Hessian-vector
            solution fields per load case (another two vector fields per
            case) so that each product warm-starts its solves from the same
            case's previous product. Default False: the two fields are
            shared by all cases and every solve starts from zero (see the
            comment in the constructor for the measured trade-off).

        warm_start : {None, "device", "device32", "host", "host32"}, optional
            Start the forward and the adjoint solve of every load case from
            their solutions of the previous evaluation, kept in the named
            store (:class:`muTopOpt.warmstart.WarmStarts`). Between two
            evaluations of an optimisation the design changes little, so
            this cuts the CG iterations several times. It costs two vector
            fields per load case: in the solver's precision or in single
            precision, on the device or in host memory. Default None: every
            solve starts from zero and nothing is kept.

        Raises
        ------
        ValueError
            If ``design`` is neither ``"element"`` nor ``"nodal"``, or
            ``warm_start`` names no store.
        """
        self.h = homogenization
        self.dim = homogenization.dim
        self.load_cases = [self._as_case(lc) for lc in load_cases]
        self.regularization = regularization
        if design not in ("element", "nodal"):
            raise ValueError(f"unknown design space '{design}'")
        self.design = design
        if design == "nodal":
            from .nodal import NodalElementMap

            self._nodal_map = NodalElementMap(homogenization)
        self.consistent_objective = bool(consistent_objective)
        self.hessian = bool(hessian)
        if warm_start is None:
            self.warm_starts = None
        else:
            from .warmstart import WarmStarts

            self.warm_starts = WarmStarts(homogenization, warm_start)

        # Optional adaptive inner-solve tolerance controller
        # (:class:`muTopOpt.optimize.AdaptiveInnerTolerance`). When set, every
        # forward/adjoint solve uses ``inner_tolerance.current`` as its CG
        # relative tolerance instead of the fixed ``Homogenization.cg_tol``,
        # and each evaluation reports its box-KKT gradient norm back to the
        # controller. Attached by the optimizer drivers; ``None`` = fixed tol.
        self.inner_tolerance = None
        # Mesh-invariant gradient scale V/V_e (= the global pixel count):
        # stationarity norms are reported on the volume-fraction derivative
        # ĝ = (V/V_e) ∂f/∂ρ, whose magnitude does not depend on the grid
        # resolution (the raw per-pixel gradient is O(V_e/V)). Matches the
        # units of the optimizer drivers' gtol (muTopOpt.optimize.
        # _gradient_scale is the reciprocal).
        self._gnorm_scale = (homogenization.domain_volume
                             / float(np.prod(homogenization.grid_spacing)))

        # Per-load-case solver fields, reused across iterations.
        self._u = self.h.vector_field("to_prob_u")
        self._adj = self.h.vector_field("to_prob_adjoint")
        self._adj_rhs = self.h.vector_field("to_prob_adjoint_rhs")
        self._g_shear = self.h.scalar_field("to_prob_g_shear")
        self._g_vol = self.h.scalar_field("to_prob_g_vol")
        if self.consistent_objective:
            # Final residual of the forward solve, kept until the adjoint of
            # the same load case is available.
            self._res_u = self.h.vector_field("to_prob_forward_residual")

        if self.hessian:
            # Per-case solution/adjoint fields (the Hessian-vector product
            # needs u^Γ and v^Γ of *every* case, so they cannot share the
            # single scratch fields above) plus Hv scratch.
            n = len(self.load_cases)
            self._u_cases = [
                self.h.vector_field(f"to_prob_u_case{i}") for i in range(n)]
            self._adj_cases = [
                self.h.vector_field(f"to_prob_adjoint_case{i}")
                for i in range(n)]
            self._dlam_v = self.h.scalar_field("to_prob_hv_dlam")
            self._dmu_v = self.h.scalar_field("to_prob_hv_dmu")
            self._hv_rhs = self.h.vector_field("to_prob_hv_rhs")
            self._hv_tmp = self.h.vector_field("to_prob_hv_tmp")
            # Sensitivity/co-state fields (du, dv) of the Hessian-vector
            # product. Kept per case with hv_warm_start=True, so each product
            # warm-starts its two solves from the same load case's previous
            # solution: successive Hv products (trust-region CG iterations)
            # have a slowly varying rhs. Zero-initialized, so the first Hv
            # cold-starts.
            #
            # Per case they are 2*n_cases vector fields, at scale the largest
            # block of device memory the optimizer holds (2x6 fields of
            # 3x98^3 floats incl. ghosts = 135 MB at 96^3 in single
            # precision, ~28% of the resident set). Shared fields with cold
            # starts cost 2-4% more inner CG iterations (3D runs, 32^3: 5779
            # -> 5989 iterations; wall time 11.14 s -> 11.15 s at 32^3 and
            # 33.6 s -> 34.0 s at 48^3). Hence shared fields by default.
            # TODO: record the hardware and command of these timings.
            self.hv_warm_start = bool(hv_warm_start)
            if self.hv_warm_start:
                self._du_cases = [
                    self.h.vector_field(f"to_prob_hv_du_case{i}")
                    for i in range(n)]
                self._dadj_cases = [
                    self.h.vector_field(f"to_prob_hv_dadj_case{i}")
                    for i in range(n)]
            else:
                du = self.h.vector_field("to_prob_hv_du")
                dadj = self.h.vector_field("to_prob_hv_dadj")
                self._du_cases = [du] * n
                self._dadj_cases = [dadj] * n
        # Host-side snapshot of the last evaluation (design iterate, per-case
        # sensitivity kernels and stress data) that hessian_vector_product
        # differentiates around; None until the first evaluation.
        self._cache = None

        self.last = {}  # diagnostics from the most recent evaluation

    def _as_case(self, lc):
        d = self.dim
        E = np.asarray(lc.macro_strain, dtype=float).reshape(d, d)
        S = np.asarray(lc.target_stress, dtype=float).reshape(d, d)
        terms = getattr(lc, "energy_terms", None)
        if terms is not None:
            terms = [(np.asarray(left, dtype=float).reshape(d, d),
                      float(target), float(c)) for left, target, c in terms]
        return LoadCase(E, S, float(lc.weight), terms)

    def objective_and_gradient(self, rho):
        """Return ``(f, df/dρ)`` for a density array of shape
        :attr:`Homogenization.nb_pixels` (element-wise or nodal, per the
        ``design`` chosen at construction).

        ``f`` is the MPI-reduced objective (the adjoint-corrected Lagrangian
        if ``consistent_objective``) including the regularization; the
        gradient is the rank-local slice. Diagnostics of the evaluation are
        stored in :attr:`last`: ``objective``, ``stresses`` (``σ̄^Γ``),
        ``cg_iters`` (forward and adjoint per case), ``corrections`` (the
        Lagrangian corrections ``−v^Γᵀ r^Γ``) and ``cg_rtol`` (``None`` for
        the fixed ``Homogenization.cg_tol``).
        """
        with timer("objective_and_gradient"):
            return self._objective_and_gradient(rho)

    def _objective_and_gradient(self, rho):
        h = self.h
        xp = h.xp
        V = h.domain_volume
        # All work runs in the fields' array module (on the device for a GPU
        # run), in double precision. The design and the gradient are of the
        # caller's kind: arrays of that module stay there (the trust region),
        # host arrays (L-BFGS, the tests) cost one copy each way.
        given = rho
        rho = xp.asarray(rho, dtype=float)
        if self.design == "nodal":
            # Element material from the exact element average of the nodal
            # interpolant; sensitivities are scattered back through the
            # transpose of this map after the load-case loop.
            rho_e = xp.asarray(self._nodal_map.gather_mean(rho, on_device=True),
                               dtype=float)
        else:
            rho_e = rho
        h.set_density(rho_e)

        # SIMP derivatives per element, the shear one times two as the
        # sensitivity uses it: 2 dμ/dρ (scaled in place, no temporary)
        dlam, two_dmu = h.material.dlame(rho_e)
        two_dmu *= 2.0

        # Adaptive inner tolerance: the current (frozen-per-outer-iterate)
        # forcing-term value, or None to use the fixed Homogenization.cg_tol.
        rtol = (self.inner_tolerance.current
                if self.inner_tolerance is not None else None)

        f = 0.0
        grad = xp.zeros_like(rho_e)
        stresses = []
        corrections = []  # adjoint-weighted forward residuals (one per case)
        cg_iters = []  # CG iteration count of each (forward, adjoint) solve
        hv_cache = ({"g_shear": [], "g_vol": [], "S": []}
                    if self.hessian else None)
        for i, lc in enumerate(self.load_cases):
            # Forward equilibrium. With Hessian support the solution must
            # survive the loop (one field per case).
            u = self._u_cases[i] if self.hessian else self._u
            with timer("forward solve"):
                h.solve_macro(
                    lc.macro_strain, u, rtol=rtol,
                    residual=self._res_u if self.consistent_objective else None,
                    label=f"case {i + 1} fwd",
                    warm_start=self._load_warm_start(("forward", i), u))
            self._store_warm_start(("forward", i), u)
            cg_iters.append(h.last_cg_iters)
            sigma = h.homogenized_stress(u, lc.macro_strain)
            stresses.append(sigma)
            # This case's misfit and S = df/d<sigma> (stress or energy
            # objective, see LoadCase).
            f_case, S = lc.misfit(sigma)
            f += f_case

            # Adjoint: rhs = -(1/V) Bᵀ C : S; solve K adj = rhs.
            h.macro_rhs_tensor(S, self._adj_rhs, scale=-1.0 / V)
            adj_scale = h.mat_scale * max(float(np.abs(S / V).max()), 1e-300)
            adj = self._adj_cases[i] if self.hessian else self._adj
            with timer("adjoint solve"):
                h.solve_rhs(self._adj_rhs, adj, rtol=rtol,
                            rhs_scale=adj_scale, label=f"case {i + 1} adj",
                            warm_start=self._load_warm_start(
                                ("adjoint", i), adj))
            self._store_warm_start(("adjoint", i), adj)
            cg_iters.append(h.last_cg_iters)

            if self.consistent_objective:
                # Lagrangian correction λᵀ(K u - b) = -λᵀ r with the CG
                # residual r = b - K u: cancels the first-order effect of the
                # truncated forward solve on the objective (the adjoint
                # equation K λ = -∂f/∂u makes ∂f/∂u δu + λᵀ K δu vanish), so
                # the reported value is second-order accurate in the solve
                # error and exactly the function whose ρ-derivative the
                # gradient below is.
                # vecdot reduces the interior in double and needs no
                # temporary, whereas `xp.sum(adj.p * res.p)` would build a
                # full-size product array (~dim*N*4 bytes in float32) and sum
                # it in the field precision. This value is the reported
                # objective *and* feeds the trust region's accuracy control,
                # so its error budget is the tightest in the package.
                corr = -h.comm.sum(float(linalg.vecdot(adj, self._res_u)))
                f += corr
                corrections.append(corr)

            # Sensitivity: geometry contractions with total forward strain
            # (macro Ē) and total costate strain (fluctuation adj + macro S/V);
            # the S/V macro folds in the explicit d<sigma>/drho term.
            with timer("sensitivity"):
                h.op.compute_sensitivity(
                    u, list(lc.macro_strain.ravel()),
                    adj, list((S / V).ravel()),
                    self._g_shear, self._g_vol,
                )
                g_shear = self._g_shear.p
                g_vol = self._g_vol.p
                grad += two_dmu * g_shear
                grad += dlam * g_vol

            if self.hessian:
                # Snapshot the per-case kernels and adjoint source for the
                # Hessian-vector product (the kernel fields are reused by the
                # next case, so copy them), next to the fields.
                hv_cache["g_shear"].append(xp.array(g_shear, copy=True))
                hv_cache["g_vol"].append(xp.array(g_vol, copy=True))
                hv_cache["S"].append(S)

        if self.hessian:
            hv_cache["rho"] = xp.array(rho, copy=True)
            hv_cache["rho_e"] = (rho_e if self.design == "nodal"
                                 else hv_cache["rho"])
            self._cache = hv_cache

        # The element arrays are not needed any more; dropping them now lets
        # the nodal scatter and the regularization reuse their memory.
        del dlam, two_dmu
        if self.design == "nodal":
            # Chain rule through the element average: the per-element
            # sensitivity is distributed onto the element's corner nodes with
            # the averaging weights (exact transpose of gather_mean).
            del rho_e
            grad = self._nodal_map.scatter_mean(grad, on_device=True)

        if self.regularization is not None:
            # The regularization acts on the design variables themselves
            # (nodal for the nodal design).
            with timer("regularization"):
                f_reg, g_reg = self.regularization.value_and_gradient(rho)
            f += f_reg
            grad += g_reg

        if self.inner_tolerance is not None:
            # Report the box-KKT gradient norm to the tolerance controller so
            # it can retune the inner accuracy at the next accepted outer
            # iterate. This is the *masked* infinity norm -- box-active
            # components whose gradient points further into the bound are
            # zeroed, matching the stationarity measure l_bfgs_bounded
            # converges on (NuMPI ``_kkt_residual``). ``rho`` is the design
            # variable (element or nodal) the optimizer bounds in [lo, hi].
            lo, hi = self.inner_tolerance.bounds
            tol_box = 1e-12
            r = abs(grad)
            if lo is not None:
                r = xp.where((rho <= lo + tol_box) & (grad >= 0.0), 0.0, r)
            if hi is not None:
                r = xp.where((rho >= hi - tol_box) & (grad <= 0.0), 0.0, r)
            local = float(r.max()) if r.size else 0.0
            # Reported in mesh-invariant ĝ units (see _gnorm_scale) so the
            # controller history is human-readable and consistent with the
            # drivers' gtol/max_grad; the relative forcing term itself is
            # unit-agnostic.
            gnorm = float(h.comm.max(local)) * self._gnorm_scale
            self.inner_tolerance.observe(gnorm)

        self.last = {"objective": f, "stresses": stresses,
                     "cg_iters": cg_iters, "corrections": corrections,
                     "cg_rtol": rtol}
        return f, (grad if isinstance(given, xp.ndarray) else h.to_host(grad))

    def _load_warm_start(self, key, field):
        """Put the kept start vector of ``key`` into ``field``; False if
        warm starts are off or nothing is kept yet."""
        if self.warm_starts is None:
            return False
        with timer("warm start"):
            return self.warm_starts.load(key, field)

    def _store_warm_start(self, key, field):
        """Keep the solution of the solve that has just returned as the start
        vector of the next evaluation. An energy-stopped solve that ran into
        the iteration cap is not kept: nothing has checked its iterate, and
        the next solve would take it without a check as well. (The residual
        path returns an iterate it has checked against the zero solution, and
        checks every warm start; a solve that breaks down raises before it
        gets here.)"""
        if self.warm_starts is None:
            return
        if self.h.cg_stop == "energy" and not self.h.last_cg_converged:
            return
        with timer("warm start"):
            self.warm_starts.store(key, field)

    def ensure_state(self, rho):
        """Make the cached linearization point match ``rho``, re-evaluating
        the objective/gradient if it does not. Raises ``RuntimeError`` if
        the problem was constructed with ``hessian=False``.

        The Hessian-vector product differentiates around the *last evaluated*
        iterate (cached per-case solutions, material state, preconditioner).
        A trust-region optimizer evaluates trial points that may be rejected,
        after which the cache belongs to the rejected point -- this guard
        re-primes it at the current iterate. The mismatch decision is
        MPI-reduced so all ranks take the same path."""
        if not self.hessian:
            raise RuntimeError(
                "Hessian support is off; construct the problem with "
                "hessian=True")
        rho = self.h.xp.asarray(rho, dtype=float)
        stale = 1.0
        if self._cache is not None:
            c = self._cache["rho"]
            if c.shape == rho.shape and bool((c == rho).all()):
                stale = 0.0
        if self.h.comm.max(stale) > 0.0:
            self.objective_and_gradient(rho)

    def hessian_vector_product(self, v, rtol=None):
        """Return the reduced-Hessian action ``H δρ`` on a design-space
        direction ``δρ`` (the argument ``v``) by the second-order adjoint
        method, around the last evaluated iterate (see :meth:`ensure_state`).

        Let ``δC = ∂C/∂ρ · δρ`` (the perturbed Lamé fields ``λ'δρ, μ'δρ``) and
        ``δK`` the stiffness assembled from them. Per load case this costs
        two CG solves with the *same* operator and preconditioner as the
        forward problem:

        * forward sensitivity  ``K δu = −δK u − Bᵀ δC:Ē``;
        * second adjoint       ``K δv = −δK v − (1/V) Bᵀ [δC:S + C:δS]``,

        with ``δS = 2a (δσ̄)/‖σ*‖²`` and
        ``δσ̄ = (1/V) ∫ [δC:(Ē + ∇ˢu) + C:∇ˢδu] dV``. ``K`` is linear in the
        Lamé fields, so ``δK u`` is the fused stiffness ``apply`` with the
        perturbed fields -- no further kernels are needed. Differentiating
        the gradient ``∫_e (Ē + ∇ˢu):∂C/∂ρ_e:(S/V + ∇ˢv)`` gives, per
        element,

            (H δρ)_e = [2 μ'' g_shear + λ'' g_vol]_e δρ_e
                     + ∫_e ∇ˢδu : ∂C/∂ρ_e : (S/V + ∇ˢv)
                     + ∫_e (Ē + ∇ˢu) : ∂C/∂ρ_e : (δS/V + ∇ˢδv),

        summed over load cases, plus the regularization term ``H_reg δρ``;
        for the nodal design ``δρ`` is mapped to elements and the result back
        to nodes with :class:`~muTopOpt.nodal.NodalElementMap`. The product
        is exact up to the CG tolerance ``rtol`` of the two solves (``None``
        uses ``Homogenization.cg_tol``); a trust-region method only
        requires it to be bounded, so ``rtol`` may be loose. The solves use
        the unit direction ``δρ/‖δρ‖`` and the result is rescaled, so the
        relative tolerance means the same accuracy for every direction.

        ``W''(1/2) < 0`` of the double well makes ``H`` indefinite; the
        product is intended for optimizers that exploit negative curvature
        (Steihaug-CG).

        Raises
        ------
        RuntimeError
            If no linearization point has been evaluated yet.
        """
        with timer("hessian_vector_product"):
            return self._hessian_vector_product(v, rtol=rtol)

    def _hessian_vector_product(self, v, rtol=None):
        if self._cache is None:
            raise RuntimeError(
                "no cached linearization point; call ensure_state(rho) or "
                "objective_and_gradient(rho) first")
        h = self.h
        xp = h.xp
        V = h.domain_volume
        d = self.dim
        cache = self._cache
        rho_e = cache["rho_e"]  # in the fields' array module

        given = v
        v = xp.asarray(v, dtype=float)
        # The reduced Hessian is a linear operator, so H v = ||v|| * H (v/||v||)
        # exactly. Solve for the *unit* direction and rescale: this keeps every
        # Hv-solve right-hand side at a comparable magnitude regardless of the
        # trust-region CG direction's scale, which (a) makes warm-starting from
        # the previous product well-scaled and (b) makes the fixed relative CG
        # tolerance mean the same accuracy every time.
        vnorm = float(np.sqrt(h.comm.sum(float((v * v).sum()))))
        if vnorm == 0.0:
            self.last_hv_cg_iters = []
            zero = xp.zeros_like(v)
            return zero if isinstance(given, xp.ndarray) else h.to_host(zero)
        vhat = v / vnorm
        # As in the gradient, the element-wise work stays in the fields'
        # array module, in double precision.
        v_e = (xp.asarray(self._nodal_map.gather_mean(vhat, on_device=True),
                          dtype=float)
               if self.design == "nodal" else vhat)

        dlam, dmu = h.material.dlame(rho_e)
        d2lam, d2mu = h.material.d2lame(rho_e)

        # Perturbed Lamé fields: (dC v) as material fields for the fused ops.
        dlam_v = dlam * v_e
        dmu_v = dmu * v_e
        self._dlam_v.p[...] = h.to_device(dlam_v)
        self._dmu_v.p[...] = h.to_device(dmu_v)
        h.engine.communicate_ghosts(self._dlam_v)
        h.engine.communicate_ghosts(self._dmu_v)
        # Force scale of the perturbed material (for negligible-rhs detection
        # in the solves below), MPI-reduced.
        local = (max(float(abs(dlam_v).max()), float(2.0 * abs(dmu_v).max()))
                 if dlam_v.size else 0.0)
        pert_scale = h.comm.max(local)

        hv_e = xp.zeros_like(v_e)
        cg_iters = []
        zero_E = [0.0] * (d * d)
        for i, lc in enumerate(self.load_cases):
            u = self._u_cases[i]
            adj = self._adj_cases[i]
            # Without hv_warm_start these are shared scratch holding the
            # previous *case's* solution; solve_rhs then starts from zero.
            du = self._du_cases[i]
            dadj = self._dadj_cases[i]
            E = lc.macro_strain
            S = cache["S"][i]

            # Forward sensitivity: K du = -(dK v) u - Bᵀ (dC v):Ē. With
            # hv_warm_start, warm-started from this case's previous product
            # (the rhs is O(1) in the unit direction, so the guess is
            # well-scaled); otherwise a cold start, which spares solve_rhs
            # the operator apply that checks a warm start.
            with timer("hv forward solve"):
                h.engine.communicate_ghosts(u)
                h.op.apply(u, self._dlam_v, self._dmu_v, self._hv_rhs)
                h.op.apply_macro_rhs(self._dlam_v, self._dmu_v,
                                     list(E.ravel()), self._hv_tmp)
                self._hv_rhs.s[...] = -self._hv_rhs.s - self._hv_tmp.s
                scale_fwd = pert_scale * max(float(np.abs(E).max()), 1e-300)
                h.solve_rhs(self._hv_rhs, du, rtol=rtol, rhs_scale=scale_fwd,
                            warm_start=self.hv_warm_start,
                            label=f"case {i + 1} hv-fwd")
            cg_iters.append(h.last_cg_iters)

            # d<sigma> = (1/V)∫ (dC v):(Ē + ∇u) + (1/V)∫ C:∇du.
            dsigma = (
                h.homogenized_stress(u, E, lam=self._dlam_v, mu=self._dmu_v)
                + h.homogenized_stress(du, np.zeros((d, d)))
            )
            dS = lc.misfit_derivative_increment(dsigma)

            # Second adjoint:
            # K dl = -(dK v) l - (1/V) Bᵀ [(dC v):S + C:dS].
            with timer("hv adjoint solve"):
                h.engine.communicate_ghosts(adj)
                h.op.apply(adj, self._dlam_v, self._dmu_v, self._hv_rhs)
                h.op.apply_macro_rhs(self._dlam_v, self._dmu_v,
                                     list(S.ravel()), self._hv_tmp)
                self._hv_rhs.s[...] = -self._hv_rhs.s - self._hv_tmp.s / V
                h.op.apply_macro_rhs(h.lam, h.mu, list(dS.ravel()),
                                     self._hv_tmp)
                self._hv_rhs.s[...] -= self._hv_tmp.s / V
                scale_adj = max(
                    pert_scale * float(np.abs(S / V).max()),
                    h.mat_scale * float(np.abs(dS / V).max()), 1e-300)
                h.solve_rhs(self._hv_rhs, dadj, rtol=rtol,
                            rhs_scale=scale_adj,
                            warm_start=self.hv_warm_start,
                            label=f"case {i + 1} hv-adj")
            cg_iters.append(h.last_cg_iters)

            # Chain rule of grad = dC (Ē+∇u):(S/V+∇v), term by term:
            with timer("hv sensitivity"):
                # (a) second material derivative, with the cached kernels;
                hv_e += ((2.0 * d2mu * cache["g_shear"][i]
                          + d2lam * cache["g_vol"][i]) * v_e)
                # (b) state variation: dC (∇du):(S/V + ∇l);
                h.engine.communicate_ghosts(du)
                h.op.compute_sensitivity(
                    du, zero_E, adj, list((S / V).ravel()),
                    self._g_shear, self._g_vol)
                hv_e += 2.0 * dmu * self._g_shear.p
                hv_e += dlam * self._g_vol.p
                # (c) costate variation: dC (Ē+∇u):(dS/V + ∇dv).
                h.engine.communicate_ghosts(dadj)
                h.op.compute_sensitivity(
                    u, list(E.ravel()), dadj, list((dS / V).ravel()),
                    self._g_shear, self._g_vol)
                hv_e += 2.0 * dmu * self._g_shear.p
                hv_e += dlam * self._g_vol.p

        if self.design == "nodal":
            hv = self._nodal_map.scatter_mean(hv_e, on_device=True)
        else:
            hv = hv_e

        if self.regularization is not None:
            # Also linear in the direction; evaluate on the unit direction to
            # match hv_e, then the common vnorm rescaling below recovers H v.
            with timer("regularization"):
                hv = hv + self.regularization.hessian_vector_product(
                    cache["rho"], vhat)

        self.last_hv_cg_iters = cg_iters
        # Undo the unit-direction normalization: H v = ||v|| * H (v/||v||).
        hv = vnorm * hv
        return hv if isinstance(given, xp.ndarray) else h.to_host(hv)
