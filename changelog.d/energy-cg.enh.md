CG can stop on an estimate of the energy-norm error, the error that enters the
homogenized stiffness, instead of the residual; in single precision its default and
lowest tolerance is the float32 floor of the estimate (1e-5), and without the multigrid and a minimal delay it
warns that it can stop early on soft regions
