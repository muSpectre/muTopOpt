`optimize_bounded_lbfgs` calls NuMPI's `l_bfgs_subspace` instead of the deprecated `l_bfgs_bounded`, which in NuMPI
0.19.0 wraps it: the iterates are the same, and the `DeprecationWarning` is gone
