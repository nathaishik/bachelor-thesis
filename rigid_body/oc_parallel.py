"""Parallel / GPU port of oc.py.

Frames are read in parallel CPU processes (see msd_parallel.load_trajectories) and
C(m) = < u(t0) . u(t0+m) > is computed for all lags at once with an FFT
autocorrelation on the GPU (CuPy) or on all CPU cores (scipy.fft) as a fallback,
instead of one Python-level product per lag.

The fit (oc_fit) is unchanged and imported from oc.py.
"""
import argparse

import numpy as np

from msd_parallel import autocorr_sum, backend_name, load_trajectories


def oc_from_orientations(u):
    """C(m) = < u(t0) . u(t0+m) >, averaged over all t0 and particles. u: (T, N, 2) unit vectors."""
    T, N = u.shape[:2]
    return autocorr_sum(u) / ((T - np.arange(T)) * N)


def oc_data(filename, dt=0.02, executor=None, workers=None):
    """Drop-in replacement for oc.oc_data: returns (tau, C)."""
    traj = load_trajectories([filename], positions=False, dipoles=True, executor=executor, workers=workers)[0]
    T = len(traj["steps"])
    tau = np.arange(T) * traj["dstep"] * dt
    return tau, oc_from_orientations(traj["dip"])


if __name__ == "__main__":
    import time
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    import scienceplots  # noqa: F401
    from oc import oc_fit

    parser = argparse.ArgumentParser(description="Orientation correlation of ABPs from a LAMMPS trajectory (parallel)")
    inputgroup = parser.add_mutually_exclusive_group(required=True)
    inputgroup.add_argument("--run_id", help="Provide Run ID")
    inputgroup.add_argument("--filename", help="Provide filename")
    parser.add_argument("--dt", type=float, default=0.01, help="time per step")
    parser.add_argument("--workers", type=int, default=None, help="CPU processes for reading frames")
    parser.add_argument("--out", default="orient_corr_parallel.pdf", help="output PDF")
    args = parser.parse_args()

    filename = args.filename if args.filename else f"movies/movie_{args.run_id}.lammpstrj"

    print(f"backend: {backend_name()}")
    t0 = time.perf_counter()
    tau, corr = oc_data(filename, dt=args.dt, workers=args.workers)
    print(f"OC computed in {time.perf_counter() - t0:.2f} s")
    beta, tau_r, stopidx = oc_fit(tau, corr)
    print(f"beta = {beta:.4f}, tau_r = {tau_r:.4g}  (fit range tau < {tau[stopidx - 1]:.4g})")

    plt.style.use(["science", "no-latex"])
    fig, axs = plt.subplots(2, 1, figsize=(6, 8))
    ax1: Axes = axs[0]
    ax2: Axes = axs[1]
    fig.suptitle(f"OC for {filename}")
    ax1.plot(tau[1:], corr[1:], label=f"{filename}")
    ax1.set_xlabel("Time"); ax1.set_ylabel("OC")

    # stretched exponential: C = exp(-(tau/tau_r)^beta)
    t_fit = tau[1:stopidx]
    ax2.plot(t_fit, corr[1:stopidx], label="OC data")
    ax2.plot(t_fit, np.exp(-(t_fit / tau_r) ** beta), "--",
             label=rf"$\exp[-(\tau/\tau_r)^\beta]$, $\beta$={beta:.3f}, $\tau_r$={tau_r:.3g}")
    ax2.set_xlabel("Time"); ax2.set_ylabel("OC (fit region)")
    ax2.legend()
    for ax in (ax1, ax2):
        ax.minorticks_on()
        ax.grid(True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"saved {args.out}")
