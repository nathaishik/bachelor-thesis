"""Parallel / GPU port of msd.py.

What changed compared with msd.py:
  * Frames are read in parallel: the trajectory is split into chunks of frames
    and every chunk is parsed by OVITO in a separate CPU process.
  * Unwrapping is done in one vectorised step (minimum-image displacement between
    consecutive frames + cumulative sum) instead of OVITO's UnwrapTrajectoriesModifier.
  * The MSD for *all* lags is computed at once with the FFT (Wiener-Khinchin)
    algorithm, O(T log T) instead of the O(T^2) loop over lags. The FFTs run on
    the GPU with CuPy when available, otherwise on all CPU cores via scipy.fft.

The fit (msd_fit) is unchanged and imported from msd.py.

This module also holds the shared helpers (trajectory loader, GPU backend,
FFT autocorrelation) used by oc_parallel.py and main_parallel.py.
"""
import argparse
import math
import multiprocessing as mp
import os
from concurrent.futures import Executor, ProcessPoolExecutor

import numpy as np
import scipy.fft

# ---------------------------------------------------------------------------
# GPU / CPU backend
# ---------------------------------------------------------------------------
try:
    import cupy as cp
    cp.cuda.runtime.getDeviceCount()
    GPU = True
except Exception:   # no cupy, or no usable CUDA device -> CPU fallback
    cp = None
    GPU = False

xp = cp if GPU else np
CPU_WORKERS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()

# Bytes of GPU (or host) memory one FFT batch may use; columns are processed in
# batches so that large systems (many particles x many frames) still fit.
FFT_MEM_BUDGET = 1 << 30


def backend_name():
    if GPU:
        return f"GPU ({cp.cuda.runtime.getDeviceProperties(0)['name'].decode()})"
    return f"CPU (scipy.fft, {CPU_WORKERS} threads)"


def _to_host(a):
    return cp.asnumpy(a) if GPU else np.asarray(a)


def autocorr_sum(x):
    """S(m) = sum_t sum_cols x[t] * x[t+m] for every lag m = 0..T-1.

    x has shape (T, ...); all trailing axes are flattened into "columns" and
    summed over. Uses zero-padded FFTs (no circular wrap-around), so the result
    is exactly the direct sum. The power spectra are summed over columns before
    the inverse FFT (it is linear), so only one inverse transform is needed.
    """
    T = x.shape[0]
    flat = np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(T, -1))
    ncol = flat.shape[1]
    nfft = scipy.fft.next_fast_len(2 * T, real=True)
    # rfft output (nfft/2+1 complex128) + input copy, with some slack
    per_col = (nfft // 2 + 1) * 16 * 2 + T * 8
    batch = max(1, min(ncol, FFT_MEM_BUDGET // per_col))

    if GPU:
        power = cp.zeros(nfft // 2 + 1, dtype=cp.float64)
        for c0 in range(0, ncol, batch):
            g = cp.asarray(flat[:, c0:c0 + batch])
            F = cp.fft.rfft(g, n=nfft, axis=0)
            power += (F.real**2 + F.imag**2).sum(axis=1)
            del g, F
        out = cp.fft.irfft(power, n=nfft)[:T]
        return cp.asnumpy(out)

    power = np.zeros(nfft // 2 + 1, dtype=np.float64)
    for c0 in range(0, ncol, batch):
        F = scipy.fft.rfft(flat[:, c0:c0 + batch], n=nfft, axis=0, workers=-1)
        power += (F.real**2 + F.imag**2).sum(axis=1)
    return scipy.fft.irfft(power, n=nfft, workers=-1)[:T]


# ---------------------------------------------------------------------------
# Parallel trajectory reading
# ---------------------------------------------------------------------------
_PIPELINES = {}   # per worker process: filename -> OVITO pipeline


def _pipeline(filename):
    from ovito.io import import_file
    if filename not in _PIPELINES:
        _PIPELINES[filename] = import_file(filename)
    return _PIPELINES[filename]


def _read_chunk(filename, f0, f1, want_pos, want_dip):
    """Read frames [f0, f1) of one file. Runs inside a worker process."""
    pipeline = _pipeline(filename)
    steps, pos, dip, box = [], [], [], []
    for frame in range(f0, f1):
        data = pipeline.compute(frame)
        p = data.particles
        order = np.argsort(p["Particle Identifier"][...])
        n_heads = int(np.sum(p.particle_types[...] == 1))
        assert len(order) % n_heads == 0, "atom count not divisible by number of type-1 heads"
        if want_pos:
            pos.append(p.positions[...][order][:, :2])
            box.append(np.diag(data.cell[...][:2, :2]))
        if want_dip:
            dip.append(p["Dipole Orientation"][...][order][:, :2])
        steps.append(data.attributes["Timestep"])
    return (np.array(steps),
            np.array(pos) if want_pos else None,
            np.array(dip) if want_dip else None,
            np.array(box) if want_pos else None)


def make_executor(workers=None):
    """Process pool using 'spawn' (OVITO/Qt is not fork-safe)."""
    return ProcessPoolExecutor(max_workers=workers or CPU_WORKERS,
                               mp_context=mp.get_context("spawn"))


def unwrap(pos, box):
    """Unwrap periodic positions. pos (T, N, 2), box (T, 2).

    Displacements between consecutive frames are wrapped by minimum image and
    accumulated -- the same rule OVITO's UnwrapTrajectoriesModifier applies when
    the dump has no image flags.
    """
    d = np.diff(pos, axis=0)
    L = box[1:, None, :]
    d -= L * np.round(d / L)
    out = np.empty_like(pos)
    out[0] = pos[0]
    np.cumsum(d, axis=0, out=out[1:])
    out[1:] += pos[0]
    return out


def _trim_uniform(steps):
    """Index of the first frame of the trailing uniformly-spaced block (as in msd.py)."""
    dstep = np.diff(steps)
    good = np.where(dstep != dstep[-1])[0]
    start = good[-1] + 1 if len(good) else 0
    dstep = np.diff(steps[start:])
    assert np.all(dstep == dstep[0]), f"non-uniform output spacing: {np.unique(dstep)}"
    return start, dstep[0]


def load_trajectories(filenames, positions=True, dipoles=True, executor: Executor | None = None,
                      workers=None, min_chunk=500):
    """Read several trajectories at once; all frame chunks of all files share one pool.

    Returns a list (same order as filenames) of dicts with keys
    steps (T,), pos (T, N, 2, unwrapped) and/or dip (T, N, 2, unit vectors),
    already trimmed to the uniformly spaced part, plus 'dstep'.
    Raises the worker's exception for a file that fails to load.
    """
    from ovito.io import import_file
    own = executor is None
    ex = executor or make_executor(workers)
    nworkers = getattr(ex, "_max_workers", CPU_WORKERS)
    try:
        jobs = []
        for filename in filenames:
            nframes = import_file(filename).num_frames
            nchunks = max(1, min(nworkers * 2, nframes // min_chunk))
            size = math.ceil(nframes / nchunks)
            jobs.append([ex.submit(_read_chunk, filename, f0, min(f0 + size, nframes), positions, dipoles)
                         for f0 in range(0, nframes, size)])

        results = []
        for futs in jobs:
            parts = [f.result() for f in futs]
            steps = np.concatenate([p[0] for p in parts])
            start, dstep = _trim_uniform(steps)
            r = {"steps": steps[start:], "dstep": dstep}
            if positions:
                pos = unwrap(np.concatenate([p[1] for p in parts]), np.concatenate([p[3] for p in parts]))
                r["pos"] = pos[start:]
            if dipoles:
                e = np.concatenate([p[2] for p in parts])[start:]
                r["dip"] = e / np.linalg.norm(e, axis=-1, keepdims=True)
            results.append(r)
        return results
    finally:
        if own:
            ex.shutdown()


# ---------------------------------------------------------------------------
# MSD
# ---------------------------------------------------------------------------
def msd_from_positions(u):
    """MSD(m) = < |u(t+m) - u(t)|^2 >, averaged over all t and particles, for all lags.

    u: unwrapped positions (T, N, dim). FFT algorithm:
    sum_t |u(t+m)-u(t)|^2 = sum_t (|u(t+m)|^2 + |u(t)|^2) - 2 sum_t u(t).u(t+m).
    """
    u = np.asarray(u, dtype=np.float64)
    T, N = u.shape[:2]
    u = u - u.mean(axis=0, keepdims=True)        # constant shift per particle: MSD unchanged, less round-off
    D = (u**2).reshape(T, -1).sum(axis=1)         # sum over particles and dims, (T,)
    cum = np.concatenate([[0.0], np.cumsum(D)])
    m = np.arange(T)
    A = (cum[T] - cum[m]) + cum[T - m]            # sum_{t<T-m} |u(t+m)|^2 + |u(t)|^2
    S2 = autocorr_sum(u)
    msd = (A - 2.0 * S2) / ((T - m) * N)
    msd[0] = 0.0
    return np.maximum(msd, 0.0)


def msd_data(filename, dt=0.02, executor=None, workers=None):
    """Drop-in replacement for msd.msd_data: returns (tau, msd)."""
    traj = load_trajectories([filename], positions=True, dipoles=False, executor=executor, workers=workers)[0]
    T = len(traj["steps"])
    tau = np.arange(T) * traj["dstep"] * dt
    return tau, msd_from_positions(traj["pos"])


if __name__ == "__main__":
    import time
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    import scienceplots  # noqa: F401  (registers the 'science' style)
    from msd import msd_fit

    parser = argparse.ArgumentParser(prog='MSD Calculator (parallel)', description="run scripts and generate msd graphs")
    inputgroup = parser.add_mutually_exclusive_group(required=True)
    inputgroup.add_argument("--run_id", help="Provide Run ID")
    inputgroup.add_argument("--filename", help="Provide filename")
    parser.add_argument("--dt", type=float, default=0.01, help="time per step")
    parser.add_argument("--workers", type=int, default=None, help="CPU processes for reading frames")
    parser.add_argument("--out", default="msd_plots_parallel.pdf", help="output PDF")
    args = parser.parse_args()

    filename = args.filename if args.filename else f"movies/movie_{args.run_id}.lammpstrj"

    print(f"backend: {backend_name()}")
    t0 = time.perf_counter()
    lags, msd = msd_data(filename, dt=args.dt, workers=args.workers)
    print(f"MSD computed in {time.perf_counter() - t0:.2f} s")
    m_b, c_b, m_d, c_d, start, two, one = msd_fit(lags[1:], msd[1:])

    plt.style.use(["science", "no-latex"])
    fig, axs = plt.subplots(2, 1, figsize=(6, 8), sharex=True, sharey=True)
    ax1: Axes = axs[0]
    ax2: Axes = axs[1]
    fig.suptitle(f"MSD for {filename}")
    ax1.loglog(lags[1:], msd[1:], label=f"{filename}")
    ax1.set_xlabel("Time"); ax1.set_ylabel("MSD")

    # fits were done in ln-space: ln MSD = m ln tau + c  =>  MSD = e^c * tau^m
    tau_c = np.exp(two)
    tau_b = np.geomspace(np.exp(start), tau_c, 100)
    tau_d = np.geomspace(tau_c, np.exp(one), 100)
    ax2.loglog(lags[1:], msd[1:], color="grey", alpha=0.4, label="data")
    ax2.loglog(tau_b, np.exp(c_b) * tau_b**m_b, label=f"slope: {m_b:.3f}")
    ax2.loglog(tau_d, np.exp(c_d) * tau_d**m_d, label=f"slope: {m_d:.3f}")
    ax2.axvline(x=tau_c, color="k", ls="--", label=rf"$\tau_C$ = {tau_c:.3g}")
    ax2.set_xlabel("Time"); ax2.set_ylabel("MSD Fit")
    ax2.legend()
    for ax in (ax1, ax2):
        ax.minorticks_on()
        ax.grid(True)
    plt.savefig(args.out, bbox_inches="tight")
    print(f"saved {args.out}")
