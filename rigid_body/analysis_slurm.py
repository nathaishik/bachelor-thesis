import argparse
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

ERRORFILE = "analysiserror.log"

def notify(*args):
    msg = " ".join(str(arg) for arg in args)
    print(msg, flush=True)

def err(trace):
    with open(ERRORFILE, "a") as f:
        f.write(f"{trace}\n")
    notify(f"ERROR: {trace}")

parser = argparse.ArgumentParser(
    description="Graph Plotter",
    usage="%(prog)s [--no-msd] [--no-oc] BETA... RUNID... [PULLER_ID PUSHER_ID passive]",
)
parser.add_argument("items", nargs="*",
                    help="betas, then one run ID per beta; if the last item is 'passive', "
                         "two extra run IDs (puller, then pusher) follow the beta run IDs")
parser.add_argument("--msd", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--oc", action=argparse.BooleanOptionalAction, default=True)

args = parser.parse_args()

prntstr = "".join(f"{arg}: {value}\n" for arg, value in vars(args).items())
notify(f"Analysis Params```\n{prntstr}```")

# * ========== PARSING POSITIONAL ARGS ================
# Layout (as built by simulate.py):
#   active only : b_1 .. b_N  id_1 .. id_N
#   with passive: b_1 .. b_N  id_1 .. id_N  id_puller id_pusher  passive

items = list(args.items)
passive = len(items) > 0 and items[-1] == "passive"
if passive:
    items.pop()

n_extra = 2 if passive else 0
n_active2 = len(items) - n_extra
if n_active2 < 0 or n_active2 % 2 != 0:
    notify(f"Bad argument count: got {len(items)} items (passive={passive}). "
           f"Expected 2*N{' + 2' if passive else ''}.")
    exit(4)

n_betas = n_active2 // 2
try:
    beta_range = [float(b) for b in items[:n_betas]]
except ValueError:
    notify(f"Could not parse betas: {items[:n_betas]}")
    exit(4)
run_id_list = items[n_betas:2 * n_betas]

# (legend label, run ID) for every curve
runs = [(f"{b:g}", rid) for b, rid in zip(beta_range, run_id_list)]
if passive:
    puller_id, pusher_id = items[2 * n_betas:]
    runs += [("puller", puller_id), ("pusher", pusher_id)]

if not runs:
    notify("No runs given. Nothing to analyse.")
    exit(4)

t = time.localtime()

def thin(n, npts=3000):
    """Indices 1..n-1, log- and linearly spaced, for plotting long curves (fits use all points)."""
    if n <= 2 * npts:
        return np.arange(1, n)
    return np.unique(np.concatenate([np.geomspace(1, n - 1, npts), np.linspace(1, n - 1, npts)]).astype(int))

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
tau_c_rows = []   # (label, tau_C) for the table on the MSD fit panel

for i, (label, run_id) in enumerate(runs):
    filename = f"movies/movie_{run_id}.lammpstrj"
    try:
        # same colour for a given beta in the data and fit panels
        color = f"C{i % 10}"
        notify(f"Analysing {label}")
        if msdplot is not None and msdfit is not None:
            msdTime, msdData = msd_data(filename, dt=0.01)
            pi = thin(len(msdTime))
            msdplot.loglog(msdTime[pi], msdData[pi], color=color, label=label)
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
                              label=rf"{label}: slopes {m_b:.3f}, {m_d:.3f}")
                msdfit.loglog(tau_d, np.exp(c_d) * tau_d**m_d, color=color, ls="-")
                msdfit.loglog(tau_b_ext, np.exp(c_b) * tau_b_ext**m_b, color=color, ls=":")
                msdfit.loglog(tau_d_ext, np.exp(c_d) * tau_d_ext**m_d, color=color, ls=":")
                tau_c_rows.append((label, tau_c))
                notify(f"{label}: MSD slopes {m_b:.3f} / {m_d:.3f}, tau_C = {tau_c:.3g}")
            except ValueError as e:
                # no crossover in the data: show the raw curve faintly so the panel isn't empty
                msdfit.loglog(msdTime[pi], msdData[pi], color=color, alpha=0.4,
                              label=f"{label}: no crossover")
                notify(f"{label}: MSD fit skipped: {e}")
            except Exception:
                err(f"MSD fit failed for {label}:\n{traceback.format_exc()}")
        if ocplot is not None and ocfit is not None:
            corrTime, corrData = oc_data(filename, dt=0.01)
            pi = thin(len(corrTime))
            ocplot.plot(corrTime[pi], corrData[pi], color=color, label=label)
            try:
                kww_beta, tau_r, stopidx = oc_fit(corrTime, corrData)
                # stretched exponential: C = exp(-(tau/tau_r)^beta_KWW)
                t_fit = corrTime[thin(stopidx)]
                ocfit.plot(t_fit, np.exp(-(t_fit / tau_r) ** kww_beta), "--", color=color,
                           label=rf"{label}: $\beta_{{KWW}}$={kww_beta:.3f}, $\tau_r$={tau_r:.3g}")
                notify(f"{label}: OC beta_KWW = {kww_beta:.4f}, tau_r = {tau_r:.4g}")
            except Exception:
                err(f"OC fit failed for {label}:\n{traceback.format_exc()}")

        notify(f"Analysed {label}")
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
        if ax.get_legend_handles_labels()[1]:
            ax.legend(loc="upper left" if ax is msdfit else "best")

if msdfit is not None and tau_c_rows:
    table = "\n".join([rf"{'β':>6}  {'τ_C':>9}"] +
                      [f"{b:>6}  {tc:>9.3g}" for b, tc in tau_c_rows])
    msdfit.text(0.98, 0.02, table, transform=msdfit.transAxes, ha="right", va="bottom",
                family="monospace", fontsize="small",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

plt.savefig(f"graphs/{format_time}.pdf", bbox_inches="tight")
