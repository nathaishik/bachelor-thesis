"""Parallel / GPU port of main.py.

Differences from main.py:
  * Simulations can run concurrently (--sim-workers, default 1 = sequential as before).
  * Every trajectory is read only ONCE (positions and orientations together), and
    the frames of all files are parsed at the same time in a pool of CPU processes.
  * MSD and orientation correlation for all lags are computed with FFTs on the GPU
    (CuPy), falling back to multi-threaded scipy.fft on the CPU.
  * The fits are the unchanged msd_fit / oc_fit from msd.py / oc.py.
  * Output goes to graphs/<time>_parallel.pdf.
"""
import argparse
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
import scienceplots  # noqa: F401
from telert import send

from msd import msd_fit
from msd_parallel import CPU_WORKERS, backend_name, load_trajectories, make_executor, msd_from_positions
from oc import oc_fit
from oc_parallel import oc_from_orientations

SOURCEFILE = "md_mpc"
ERRORFILE = "analysiserror.log"
DT = 0.01


def notify(*args):
    msg = " ".join(str(arg) for arg in args)
    print(msg)
    try:
        send(msg)
    except Exception:
        trace = traceback.format_exc()
        with open(ERRORFILE, "a") as f:
            f.write(f"\nCOULD NOT NOTIFY. ERROR: {trace}")


def err(trace):
    with open(ERRORFILE, "a") as f:
        f.write(f"{trace}\n")
    notify(f"ERROR: {trace}")


def run_simulation(beta, args):
    notify(f"Simulation started for beta {beta}")
    simulation = subprocess.run([f"./{SOURCEFILE}.out", str(args.pe), str(beta), str(args.niter), str(args.nskip), str(args.seed)],
                                capture_output=True, text=True, check=True)
    if simulation.stderr:
        notify("ERROR", simulation.stderr)
    out = simulation.stdout.split()
    if not out:
        raise RuntimeError(f"Run ID not received for {beta}.")
    notify(f"Simulation complete for beta {beta}.")
    return out[0]


def analyse(traj, want_msd, want_oc):
    """GPU part for one trajectory. Returns a dict of curves and fit results (or errors)."""
    T = len(traj["steps"])
    tau = np.arange(T) * traj["dstep"] * DT
    res = {"tau": tau}
    if want_msd:
        res["msd"] = msd_from_positions(traj["pos"])
        try:
            res["msd_fit"] = msd_fit(tau[1:], res["msd"][1:])
        except Exception:
            res["msd_fit_err"] = traceback.format_exc()
    if want_oc:
        res["oc"] = oc_from_orientations(traj["dip"])
        try:
            res["oc_fit"] = oc_fit(tau, res["oc"])
        except Exception:
            res["oc_fit_err"] = traceback.format_exc()
    return res


def main():
    parser = argparse.ArgumentParser(description="Graph Plotter (parallel)")
    parser.add_argument("--betas", nargs="*", default=[], help="Provide Betas to compare.")
    filegroup = parser.add_mutually_exclusive_group()
    filegroup.add_argument("--runids", nargs="*", default=[], help="Provide RunIDs to compare.")
    filegroup.add_argument("--files", nargs="*", default=[], help="Provide files to compare.")
    parser.add_argument("--pe", type=float, default=20, help="Peclet Number")
    parser.add_argument("--niter", type=int, default=1000000, help="NITER")
    parser.add_argument("--nskip", type=int, default=10000, help="NSKIP")
    parser.add_argument("--seed", type=int, default=69, help="SEED")
    parser.add_argument("--compile", action="store_true", help="Whether to recompile the code")
    parser.add_argument("--msd", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--oc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", type=int, default=CPU_WORKERS, help="CPU processes for reading trajectories")
    parser.add_argument("--sim-workers", type=int, default=1,
                        help="simulations to run at the same time (they share the GPU; 1 = sequential)")
    args = parser.parse_args()

    prntstr = "".join(f"{arg}: {value}\n" for arg, value in vars(args).items())
    notify(f"Analysis Params```\n{prntstr}```")

    # * ========== COMPILING ================
    if args.compile:
        try:
            notify("Recompiling...")
            recomp = subprocess.run(["nvcc", "-O2", "-g", "-DNDEBUG", "-std=c++17", f"{SOURCEFILE}.cu", "-o", f"{SOURCEFILE}.out"],
                                    capture_output=True, text=True, check=True)
            if recomp.stderr:
                notify("ERROR", recomp.stderr)
            notify("Compiled")
        except Exception:
            err(traceback.format_exc())
            exit(1)

    beta_range = [float(m) for m in args.betas] if args.betas else [-4, -2, 0, 2, 4]

    t = time.localtime()
    if not args.runids and not args.files:
        try:
            with ThreadPoolExecutor(max_workers=max(1, args.sim_workers)) as pool:
                run_id_list = list(pool.map(lambda b: run_simulation(b, args), beta_range))
        except Exception:
            err(traceback.format_exc())
            exit(3)
        files = [f"movies/movie_{run_id}.lammpstrj" for run_id in run_id_list]
    elif len(args.runids) == len(beta_range):
        files = [f"movies/movie_{run_id}.lammpstrj" for run_id in args.runids]
    elif len(args.files) == len(beta_range):
        files = args.files
    else:
        notify("Beta value count do not with file/runid count")
        exit(4)

    # * ========== ANALYSING ================
    if not (args.msd or args.oc):
        notify("Both --no-msd and --no-oc passed. Skipping analysis.")
        exit(0)

    format_time = time.strftime("%Y_%m_%d_%H:%M:%S", t)
    Path("graphs").mkdir(parents=True, exist_ok=True)
    outfile = f"graphs/{format_time}_parallel.pdf"

    notify(f"Analysis Started ({len(files)} files, {args.workers} CPU readers, FFT on {backend_name()})")
    t0 = time.perf_counter()

    # 1. read all trajectories in parallel (CPU); each file read once for both MSD and OC
    try:
        with make_executor(args.workers) as ex:
            trajs = load_trajectories(files, positions=args.msd, dipoles=args.oc, executor=ex)
    except Exception:
        err(traceback.format_exc())
        exit(5)
    t1 = time.perf_counter()

    # 2. correlations (GPU) + fits
    results = []
    for beta, traj in zip(beta_range, trajs):
        try:
            results.append(analyse(traj, args.msd, args.oc))
        except Exception:
            err(traceback.format_exc())
            exit(5)
    t2 = time.perf_counter()
    notify(f"Read in {t1 - t0:.2f} s, correlations + fits in {t2 - t1:.2f} s")

    # 3. plotting (same layout as main.py)
    plt.style.use(["science", "no-latex"])
    msdplot: Axes | None = None
    msdfit: Axes | None = None
    ocplot: Axes | None = None
    ocfit: Axes | None = None
    if args.msd and args.oc:
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        msdplot, ocplot = axs[0]
        msdfit, ocfit = axs[1]
        fig.suptitle("MSD and Orientation Correlation")
    elif args.msd:
        fig, (msdplot, msdfit) = plt.subplots(2, 1, figsize=(6, 8), sharex=True, sharey=True)
        fig.suptitle("MSD")
    else:
        fig, (ocplot, ocfit) = plt.subplots(2, 1, figsize=(6, 8))
        fig.suptitle("Orientation Correlation")

    if msdplot is not None and msdfit is not None:
        msdplot.set_xlabel("Time"); msdplot.set_ylabel("MSD")
        msdfit.set_xlabel("Time"); msdfit.set_ylabel("MSD Fit")
    if ocplot is not None and ocfit is not None:
        ocplot.set_xlabel("Time"); ocplot.set_ylabel("OC")
        ocfit.set_xlabel("Time"); ocfit.set_ylabel("OC (fit region)")

    tau_c_rows = []   # (beta, tau_C) for the table on the MSD fit panel
    for i, (beta, res) in enumerate(zip(beta_range, results)):
        color = f"C{i % 10}"
        tau = res["tau"]
        if msdplot is not None and msdfit is not None:
            msdplot.loglog(tau[1:], res["msd"][1:], color=color, label=f"{beta}")
            if "msd_fit" in res:
                m_b, c_b, m_d, c_d, ln_start, ln_tau_c, ln_end = res["msd_fit"]
                tau_c = np.exp(ln_tau_c)
                tau_lo, tau_hi = tau[1], tau[-1]
                tau_b = np.geomspace(np.exp(ln_start), tau_c, 100)
                tau_d = np.geomspace(tau_c, np.exp(ln_end), 100)
                tau_b_ext = np.geomspace(tau_lo, np.exp(ln_start), 100)
                tau_d_ext = np.geomspace(np.exp(ln_end), tau_hi, 100)
                msdfit.loglog(tau_b, np.exp(c_b) * tau_b**m_b, color=color, ls="-",
                              label=rf"$\beta$={beta}: slopes {m_b:.3f}, {m_d:.3f}")
                msdfit.loglog(tau_d, np.exp(c_d) * tau_d**m_d, color=color, ls="-")
                msdfit.loglog(tau_b_ext, np.exp(c_b) * tau_b_ext**m_b, color=color, ls=":")
                msdfit.loglog(tau_d_ext, np.exp(c_d) * tau_d_ext**m_d, color=color, ls=":")
                tau_c_rows.append((beta, tau_c))
                notify(f"beta {beta}: MSD slopes {m_b:.3f} / {m_d:.3f}, tau_C = {tau_c:.3g}")
            else:
                err(f"MSD fit failed for beta {beta}:\n{res['msd_fit_err']}")
        if ocplot is not None and ocfit is not None:
            ocplot.plot(tau[1:], res["oc"][1:], color=color, label=f"{beta}")
            if "oc_fit" in res:
                kww_beta, tau_r, stopidx = res["oc_fit"]
                t_fit = tau[1:stopidx]
                ocfit.plot(t_fit, np.exp(-(t_fit / tau_r) ** kww_beta), "--", color=color,
                           label=rf"$\beta$={beta}: $\beta_{{KWW}}$={kww_beta:.3f}, $\tau_r$={tau_r:.3g}")
                notify(f"beta {beta}: OC beta_KWW = {kww_beta:.4f}, tau_r = {tau_r:.4g}")
            else:
                err(f"OC fit failed for beta {beta}:\n{res['oc_fit_err']}")
        notify(f"Analysed beta {beta}")

    for ax in (msdplot, msdfit, ocplot, ocfit):
        if ax is not None:
            ax.grid(True)
            ax.minorticks_on()
            # MSD fit: upper left, keeping the lower right free for the tau_C table
            ax.legend(loc="upper left" if ax is msdfit else "best")

    if msdfit is not None and tau_c_rows:
        table = "\n".join([rf"{'β':>6}  {'τ_C':>9}"] +
                          [f"{b:>6g}  {tc:>9.3g}" for b, tc in tau_c_rows])
        msdfit.text(0.98, 0.02, table, transform=msdfit.transAxes, ha="right", va="bottom",
                    family="monospace", fontsize="small",
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    plt.savefig(outfile, bbox_inches="tight")
    notify(f"Saved {outfile} (total analysis {time.perf_counter() - t0:.2f} s)")


if __name__ == "__main__":   # required: worker processes are started with 'spawn'
    main()
