"""
Time one elasticity product K u with the blocking and with the overlapped
halo exchange (Homogenization.OVERLAP_HALO_EXCHANGE).

    mpirun -np 4 --bind-to core python benchmarks/halo_overlap.py 128 cpu 10
    mpirun -np 2 python benchmarks/halo_overlap.py 128 gpu 30

Arguments: grid points per axis, device ("cpu" or "gpu"), repetitions. Each
mode is timed twice, interleaved, and the faster of the two is reported (the
maximum over the ranks).
"""

import sys
import time

import muGrid
import numpy as np

from muTopOpt import Homogenization, SimpMaterial


def main():
    n, device, reps = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    comm = muGrid.Communicator.world()
    material = SimpMaterial(E_solid=1.0, nu=0.3, penalty=3.0, void_ratio=1e-3)
    h = Homogenization((n, n, n), material, comm=comm,
                       device=None if device == "cpu" else device)
    rng = np.random.default_rng(comm.rank)
    h.set_density(rng.uniform(0.2, 1.0, h.nb_pixels))
    u, Au = h.vector_field("u_bench"), h.vector_field("Au_bench")
    u.p[...] = h.to_device(rng.standard_normal(u.p.shape))

    if device == "cpu":
        def sync():
            pass
    else:
        import cupy

        def sync():
            cupy.cuda.Device().synchronize()

    overlap_nz = h._overlap_nz
    times = {False: [], True: []}
    for overlapped in (False, True, False, True):
        h._overlap_nz = overlap_nz if overlapped else None
        for _ in range(3):
            h._hessp(u, Au)
        sync()
        comm.barrier()
        start = time.perf_counter()
        for _ in range(reps):
            h._hessp(u, Au)
        sync()
        comm.barrier()
        times[overlapped].append(comm.max((time.perf_counter() - start) / reps))
    h._overlap_nz = overlap_nz

    if comm.rank == 0:
        blocking, overlapped = min(times[False]), min(times[True])
        print(f"{n}^3 {device} {comm.size} ranks: blocking "
              f"{blocking * 1e3:.2f} ms, overlapped {overlapped * 1e3:.2f} ms, "
              f"speed-up {blocking / overlapped:.2f}x (overlap active: "
              f"{overlap_nz is not None})")


if __name__ == "__main__":
    main()
