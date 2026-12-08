# muTopOpt

FFT-accelerated finite-element **topology optimization** of mechanical
metamaterials, built on [muGrid](https://github.com/muSpectre/muGrid).

muTopOpt designs a periodic unit cell whose homogenized (effective) stiffness
matches a prescribed target — e.g. a given bulk/shear modulus or a negative
Poisson's ratio. It uses a SIMP material interpolation, a stress-matching
objective with Modica–Mortola phase-field regularization (no explicit volume
constraint), and the discrete adjoint method for exact sensitivities. The
micromechanical equilibrium and the adjoint problem — the two expensive parts
of every optimization step — are solved by muGrid's matrix-free, GPU-capable
conjugate gradient, preconditioned with J-FFT (Green–Jacobi) or, for large
high-contrast cells, with a geometric multigrid. Unit cells can be 2D or 3D,
the density can live on elements or on nodes, and runs can be MPI-parallel. A
heat-conduction (scalar diffusion) variant is included.

The mathematics is documented in the module docstrings:

| Topic | Module |
|---|---|
| SIMP interpolation $C(\rho) = C_\text{void} + \rho^p (C_\text{solid} - C_\text{void})$ | `muTopOpt/material.py` |
| Cell problem $K u = -B^T C : \bar E$, homogenized stress, CG safeguards, multigrid, energy-error stopping test, GPU memory | `muTopOpt/homogenization.py` |
| Macro-strain load cases, isotropic and auxetic targets, stress and energy objectives | `muTopOpt/loadcases.py` |
| Objective, adjoint gradient, adjoint-corrected Lagrangian, Hessian-vector products | `muTopOpt/problem.py` |
| Warm starts of the forward and adjoint solves between evaluations | `muTopOpt/warmstart.py` |
| Modica–Mortola regularization, one-point gradient term | `muTopOpt/regularization.py` |
| Nodal design field, exact double-well integration | `muTopOpt/nodal.py` |
| Voigt / Hashin–Shtrikman feasibility bounds | `muTopOpt/bounds.py` |
| Optimizers (incl. L-BFGS on fields with a Helmholtz smoother) and inner-tolerance control | `muTopOpt/optimize.py` |
| Restarts, resampling between grids, grid continuation | `muTopOpt/restart.py` |

References:
* J-FFT preconditioner: https://doi.org/10.1016/j.cma.2026.119269
* Topology optimization: https://arxiv.org/abs/2107.04123

## Install

Requires `muGrid` (≥ 1.7.2, with FFT support), `muTimer` and `numpy`;
these are installed as dependencies. The optimizers are muGrid's, on fields
(`muGrid.Optimize`). MPI runs need
muGrid built with MPI, but not `mpi4py`: muGrid starts MPI itself
(`muGrid.Communicator.world()`). Optional extras: `scipy` (for the serial
`optimize_lbfgs`), `mpi4py` (only for tools that use it directly) and
`test` (`pytest`, and `NuMPI` as the reference of the optimizer tests). For
GPU support, `muGrid` must be compiled with CUDA or ROCm/HIP support and you
additionally need `cupy`.

muTopOpt is not published on PyPI. Install it from a checkout, or directly
from GitHub:

```bash
pip install -e ".[test,scipy]"                                  # from a checkout
pip install "muTopOpt @ git+https://github.com/muSpectre/muTopOpt@1.6.0"
```

### GPU memory

With `compute.device` set to `"gpu"`, muTopOpt allocates everything on the GPU as
plain device memory (`hipMalloc`/`cudaMalloc`), on every kind of GPU. Managed
memory (`hipMallocManaged`/`cudaMallocManaged`) is slower everywhere:

- on discrete GPUs (NVIDIA, AMD MI200/MI300X, …) host and device memories are
  separate, so managed pages migrate between them whenever the other side
  touches them;
- on unified-memory APUs (AMD MI300A) nothing migrates, but MPI moves managed
  buffers like host memory, with the CPU: an all-to-all between the four GPUs
  of a Hunter node is ~40x slower than on plain device buffers.

The measurements are in the device-memory notes in `muTopOpt/homogenization.py`.

The run prints which memory it uses (`device memory: ...`) and records it in
the output file (`device_memory` attribute). `MUTOPOPT_MANAGED=1` asks for
managed memory instead, for a system whose plain allocations stop short of
what one rank's fields need; it makes MPI exchanges slower.

muTopOpt sets nothing for MPI or NetCDF for either kind of memory: muGrid asks
the MPI library whether it takes device buffers, and the GPU runtime whether
the host can read each buffer, and stages through the host where it cannot.
The log and the output file (`gpu_aware_mpi` attribute) say which it found.

## Usage

### Python API

```python
from muTopOpt import (SimpMaterial, Homogenization, StressTargetProblem,
                      PhaseFieldRegularization)
from muTopOpt.loadcases import isotropic_stiffness_tensor, target_load_cases
from muTopOpt.optimize import initial_density, optimize_lbfgs

material = SimpMaterial(E_solid=1.0, nu=0.3, penalty=3.0, void_ratio=1e-3)
homog    = Homogenization((64, 64), material)              # or (n, n, n) for 3D
cases    = target_load_cases(2, isotropic_stiffness_tensor(2, K=0.1, G=0.05))
reg      = PhaseFieldRegularization(homog, weight=1.0)  # weight per unit relative interfacial area
problem  = StressTargetProblem(homog, cases, regularization=reg)

rho0     = initial_density(homog.nb_pixels, kind="random", seed=0)
rho, info = optimize_lbfgs(problem, rho0, maxiter=200)
```

### Large 3D cells

For grids of 128³ and more, the fast settings are: muGrid's multigrid
preconditioner with CG stopped on the energy error, warm starts between
evaluations, the energy objective, and L-BFGS on fields with the Helmholtz
smoother; designs move coarse to fine. On one L40S, 30 iterations of the 3D
auxetic problem at 128³ took 101 s with these settings instead of 1730 s with
Green–Jacobi, residual stopping and NuMPI's L-BFGS, and reached a lower
objective. `benchmarks/large_3d.py` runs that problem (with an option for every
piece, a memory report and grid continuation):

```bash
python benchmarks/large_3d.py --nb-grid-pts 64 --device gpu --maxiter 30
python benchmarks/large_3d.py --nb-grid-pts 32 64 128 --output chain --maxiter 200
```

In Python:

```python
from muTopOpt import (Homogenization, NodalPhaseFieldRegularization,
                      SimpMaterial, StressTargetProblem)
from muTopOpt.loadcases import auxetic_target, energy_load_cases
from muTopOpt.optimize import initial_density, optimize_helmholtz_lbfgs

n, E_solid = 128, 1.0
material = SimpMaterial(E_solid, nu=0.3, penalty=2.0, void_ratio=1e-3)
homog = Homogenization((n, n, n), material, device="gpu",
                       preconditioner="multigrid", multigrid_precision="single",
                       cg_stop="energy", cg_tol=1e-6)
reg = NodalPhaseFieldRegularization(homog, eta=2.0 / n, weight=0.2, dwell="lumped")
cases = energy_load_cases(3, auxetic_target(3, E_solid, nu=-0.5, scale=0.3))
problem = StressTargetProblem(homog, cases, regularization=reg, design="nodal",
                              warm_start="host")
rho0 = initial_density((n, n, n), kind="filtered_random", length=0.1,
                       grid_spacing=homog.grid_spacing,
                       subdomain_locations=homog.engine.subdomain_locations,
                       nb_subdomain_grid_pts=homog.nb_pixels)
rho, info = optimize_helmholtz_lbfgs(problem, rho0, maxiter=500, gtol=0.0,
                                     xtol=1e-3, pair_store="host")
```

`multigrid_coarsening="rediscretised"` re-discretises the coarse levels instead
(no probing at a design update, 13 % less GPU memory at 256³, 6–10 % more CG
iterations); Galerkin is the default.

Use `cg_stop="energy"` with the multigrid. With a weaker preconditioner CG can
stagnate before it resolves soft regions, and the estimate of the energy error
then misses their energy and stops far above the tolerance; that combination
warns unless `cg_delay` sets a minimal delay (see `muTopOpt/homogenization.py`
and muGrid's `docs/cg_energy.md`). In single precision the lowest tolerance of
the energy test is 1e-5.

With more than one MPI rank the elasticity solves overlap the halo exchange
with the stencil, where every rank holds at least three planes of the grid;
`Homogenization.OVERLAP_HALO_EXCHANGE = False` switches this off for
comparisons. On CPU ranks this makes the operator 1.4–1.6× faster with 4 and
8 ranks at 96³ and 128³. With two ranks sharing one GPU and MPI that is not
GPU-aware it was 12–15 % slower; it has not been measured on several GPUs yet.

The device memory of this setting is about 900 bytes per voxel with the warm
starts and the L-BFGS pairs in host memory (`warm_start="host"`,
`pair_store="host"`): a 512³ cell fits on one 141 GB GPU.

### Command line

The elasticity driver is installed as the `mutopopt` command (from a source
checkout, `python simulate.py` runs the same driver). It reads a JSON control
file. Write one with every key at its default, edit it, and run it:

```bash
mutopopt --write-defaults run.json   # also writes simulate.schema.json
mutopopt run.json
mpirun -np 4 mutopopt run.json
mutopopt --help                      # every key, its default and meaning
```

A control file only needs the keys that differ from the defaults; `null`
means the value is determined automatically, as each key's help describes.
Unknown keys are rejected. For example, a 96³ run that restarts from a
previous output (the density is Fourier-interpolated when the grids differ):

```json
{
  "grid": {"nb_grid_pts": [96, 96, 96]},
  "target": {"bulk_modulus": 0.1, "shear_modulus": 0.05},
  "regularization": {"interface_width": 0.02},
  "initial_density": {"source": "cell.nc"},
  "output": {"file": "cell96.nc"}
}
```

`regularization.interface_width` is in the length units of the cell (unit
length by default), so 0.02 is about two grid spacings at 96 points. The
editor can check a file against `simulate.schema.json` (its `"$schema"`
key points there). Every output file stores the complete control it was run
with in its `control` attribute, so a run can be reproduced from its output.

The conduction driver `simulate_conduction.py` keeps its command-line
options (`python simulate_conduction.py --help`).

### Reading the log

`f` is the full objective — the normalized stress misfit summed over all load
cases plus the regularization — reported as the adjoint-corrected Lagrangian
$L = f + \sum_\Gamma v_\Gamma^T (K u_\Gamma - b_\Gamma)$ (with adjoints
$v_\Gamma$; see `muTopOpt/problem.py`) evaluated with the *current* inner CG
tolerance (the `cg-rtol` column). Its evaluation error is
$O(\text{cg-rtol}^2)$, so values printed at *different* `cg-rtol` are not
directly comparable: when the accuracy control tightens the tolerance (typically right
after the first iteration), `f` can appear to jump up by roughly the old
tolerance's evaluation error even though the true objective did not increase.
At constant `cg-rtol` the printed sequence decreases monotonically. Only
*accepted* iterates print a line; the `iters=` count in the final `done:`
line also includes rejected trial steps, so it can exceed the number of
printed iterations.

A `cg-stalled=N` entry in an iterate line counts the inner solves of that
outer step that hit their finite-precision residual floor before the
requested tolerance (common in single precision, where the achievable
relative residual is ~$10^{-6}$ for a healthy right-hand side and far coarser
for the near-round-off right-hand sides that Hessian-vector products can
produce). Such a solve is cut short — on stagnation, divergence, or the
iteration cap — and its best iterate is used (never worse than the zero
solution, with the true residual $b - Kx$ recomputed) instead of aborting
the run; the adjoint-corrected objective and the trust-region accuracy
control account for the extra solve error. `inner_solver.print_iterations`
prints a detail line per cut-short solve.

## Releasing

The version number comes from the git tag
([hatch-vcs](https://github.com/ofek/hatch-vcs)); it is written nowhere in
the source. The change log is assembled from the fragments in
[`changelog.d/`](changelog.d/README.md) with
[towncrier](https://towncrier.readthedocs.io) and never edited by hand. To
release version `X.Y.Z`:

1. On a branch off the current `main`, collect the fragments into
   `CHANGELOG.md` (this also deletes them), using today's date:

       pip install towncrier
       towncrier build --version X.Y.Z --date 07Dec26

   `--draft` shows the result without writing anything.
2. Commit, open a pull request with the label `no-changelog` and merge it
   once CI is green. Merge any stacked pull requests into their base branch
   before that branch goes into `main`.
3. Tag the merge commit on `main` with the bare version number (no `v`) and
   push the tag:

       git tag X.Y.Z
       git push origin X.Y.Z

4. The tag triggers the `Release` workflow, which creates the
   [release page](https://github.com/muSpectre/muTopOpt/releases) from the
   section of the version in `CHANGELOG.md`, and fails if there is none.
   muTopOpt is not published on PyPI.

## License

MIT — see [LICENSE](LICENSE).
