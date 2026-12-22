import argparse
import subprocess
import sys
from pathlib import Path
from telert import send
# msd.py / oc.py now live in <repo root>/analysis
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from msd import msd_data, msd_fit
from oc import oc_data, oc_fit
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import traceback
import scienceplots

from pathlib import Path

import time

SOURCEFILE = "md_mpc"
ERRORFILE = "analysiserror.log"

errorcount = 1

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

parser = argparse.ArgumentParser(description="Graph Plotter")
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


run_id_list = []
files = []
DATA_MODE = 0
# 1 for run_id
# 2 for filenames

args = parser.parse_args()

prntstr = "".join(f"{arg}: {value}\n" for arg, value in vars(args).items())

notify(f"Analysis Params```\n{prntstr}```")

# * ========== COMPILING ================

if args.compile == True:
    try:
        notify("Recompiling...")
        recomp = subprocess.run(["nvcc", "-O2", "-g", "-DNDEBUG", "-std=c++17", f"{SOURCEFILE}.cu", "-o", f"{SOURCEFILE}.out"], capture_output=True, text=True, check=True)
        if recomp.stderr:
            notify("ERROR", recomp.stderr)
        notify("Compiled")
    except Exception:
        trace = traceback.format_exc()
        err(trace)
        exit(1)

if len(args.betas) != 0:
    beta_range = [float(m) for m in args.betas]
else:
    beta_range = [-4, -2, 0, 2, 4]

t = time.localtime()
if len(args.runids) == 0 and len(args.files) == 0:
    for beta in beta_range:
        try:
            notify(f"Simulation started for beta {beta}")
            simulation = subprocess.run([f"./{SOURCEFILE}.out", str(args.pe), str(beta), str(args.niter), str(args.nskip), str(args.seed)], capture_output=True, text=True, check=True)
            run_id = simulation.stdout.split()[0]
            if simulation.stderr:
                notify("ERROR", simulation.stderr)
            if run_id == "":
                notify(f"Run ID not received for {beta}. Aborting.")
                exit(2)
            run_id_list.append(run_id)
            notify(f"Simulation complete for beta {beta}.")
        except Exception:
            trace = traceback.format_exc()
            err(trace)
            exit(3)
    DATA_MODE = 1
elif len(args.runids) == len(beta_range):
    run_id_list = args.runids
    DATA_MODE = 1
elif len(args.files) == len(beta_range):
    files = args.files
    DATA_MODE = 2
else:
    notify("Beta value count do not with file/runid count")
    exit(4)


# * ========== ANALYSING ================

if not (args.msd or args.oc):
    notify("Both --no-msd and --no-oc passed. Skipping analysis.")
    exit(0)

format_time = time.strftime("%Y_%m_%d_%H:%M:%S", t)

plt.style.use(["science", "no-latex"])
msdplot: Axes | None = None
msdfit: Axes | None = None
ocplot: Axes | None = None
ocfit: Axes | None = None
# layout: one column per quantity, data on top and fit below (as in msd.py / oc.py)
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

# Creates 'graphs' if it doesn't exist
Path("graphs").mkdir(parents=True, exist_ok=True)
plt.savefig(f"graphs/{format_time}.pdf", bbox_inches="tight")

notify("Analysis Started")
if DATA_MODE == 1:
    for run_id in run_id_list:
        files.append(f"movies/movie_{run_id}.lammpstrj")

tau_c_rows = []   # (beta, tau_C) for the table on the MSD fit panel

for i, filename in enumerate(files):
    # filename = f"movies/movie_{run_id}.lammpstrj"
    try:
        beta = beta_range[i]
        # same colour for a given beta in the data and fit panels
        color = f"C{i % 10}"
        notify(f"Analysing beta {beta}")
        if msdplot is not None and msdfit is not None:
            msdTime, msdData = msd_data(filename, dt=0.01)
            msdplot.loglog(msdTime[1:], msdData[1:], color=color, label=f"{beta}")
            try:
                m_b, c_b, m_d, c_d, ln_start, ln_tau_c, ln_end = msd_fit(msdTime[1:], msdData[1:])
                # fits were done in ln-space: ln MSD = m ln tau + c  =>  MSD = e^c * tau^m
                tau_c = np.exp(ln_tau_c)
                tau_lo, tau_hi = msdTime[1], msdTime[-1]
                tau_b = np.geomspace(np.exp(ln_start), tau_c, 100)
                tau_d = np.geomspace(tau_c, np.exp(ln_end), 100)
                # dotted extensions: early fit back to the first lag, late fit out to the last lag
                tau_b_ext = np.geomspace(tau_lo, np.exp(ln_start), 100)
                tau_d_ext = np.geomspace(np.exp(ln_end), tau_hi, 100)
                msdfit.loglog(tau_b, np.exp(c_b) * tau_b**m_b, color=color, ls="-",
                              label=rf"$\beta$={beta}: slopes {m_b:.3f}, {m_d:.3f}")
                msdfit.loglog(tau_d, np.exp(c_d) * tau_d**m_d, color=color, ls="-")
                msdfit.loglog(tau_b_ext, np.exp(c_b) * tau_b_ext**m_b, color=color, ls=":")
                msdfit.loglog(tau_d_ext, np.exp(c_d) * tau_d_ext**m_d, color=color, ls=":")
                tau_c_rows.append((beta, tau_c))
                notify(f"beta {beta}: MSD slopes {m_b:.3f} / {m_d:.3f}, tau_C = {tau_c:.3g}")
            except Exception:
                err(f"MSD fit failed for beta {beta}:\n{traceback.format_exc()}")
        if ocplot is not None and ocfit is not None:
            corrTime, corrData = oc_data(filename, dt=0.01)
            ocplot.plot(corrTime[1:], corrData[1:], color=color, label=f"{beta}")
            try:
                kww_beta, tau_r, stopidx = oc_fit(corrTime, corrData)
                # stretched exponential: C = exp(-(tau/tau_r)^beta_KWW)
                t_fit = corrTime[1:stopidx]
                ocfit.plot(t_fit, np.exp(-(t_fit / tau_r) ** kww_beta), "--", color=color,
                           label=rf"$\beta$={beta}: $\beta_{{KWW}}$={kww_beta:.3f}, $\tau_r$={tau_r:.3g}")
                notify(f"beta {beta}: OC beta_KWW = {kww_beta:.4f}, tau_r = {tau_r:.4g}")
            except Exception:
                err(f"OC fit failed for beta {beta}:\n{traceback.format_exc()}")

        notify(f"Analysed beta {beta}")
        plt.savefig(f"graphs/{format_time}.pdf", bbox_inches="tight")
    except Exception:
        trace = traceback.format_exc()
        err(trace)
        exit(5)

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

plt.savefig(f"graphs/{format_time}.pdf", bbox_inches="tight")
