"""FFT version of analysis_slurm.py: same arguments, same plots, but reads each trajectory once
(traj.read_lammpstrj) and computes MSD / OC with FFT correlations (O(T log T)).

Usage: python analysis/plotting.py [--dir SIMDIR] [--no-msd] [--no-oc] [--no-flow] -- BETA... RUNID... [PULLER_ID PUSHER_ID passive]
Input:  SIMDIR/movies/movie_<RUNID>.lammpstrj, SIMDIR/flow/flow_data_<RUNID>.dat (flow page, if present)
Output: SIMDIR/graphs/<start time>_fft.pdf (page 1: MSD / OC, page 2: flow fields)
SIMDIR is the simulation folder (e.g. rigid_body or multi); it defaults to the current directory.
"""
import argparse
import os
import time
import traceback
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
import scienceplots

from traj import read_lammpstrj, uniform_tail, msd_fft, corr_fft
from msd import msd_fit
from oc import oc_fit
from flow_plot import flow_data, flow_file, has_flow

DT = 0.01
ERRORFILE = "analysiserror.log"   # set to SIMDIR/... (or $ANALYSIS_ERRORFILE) once --dir is parsed


def notify(*args):
    print(" ".join(str(arg) for arg in args), flush=True)


def err(trace):
    with open(ERRORFILE, "a") as f:
        f.write(f"{trace}\n")
    notify(f"ERROR: {trace}")


def thin(n, npts=3000):
    """Indices 1..n-1, log- and linearly spaced, for plotting long curves (fits use all points)."""
    if n <= 2 * npts:
        return np.arange(1, n)
    return np.unique(np.concatenate([np.geomspace(1, n - 1, npts),
                                     np.linspace(1, n - 1, npts)]).astype(int))


def load(filename, dt=DT):
    """Read once; return lag times, unwrapped positions and unit orientations on the uniform part."""
    steps, pos, mu, _ = read_lammpstrj(filename)
    start = uniform_tail(steps)
    steps, pos = steps[start:], pos[start:]
    dstep = np.diff(steps)
    assert np.all(dstep == dstep[0]), f"non-uniform output spacing: {np.unique(dstep)}"
    tau = np.arange(len(steps)) * dstep[0] * dt
    u = None
    if mu is not None:
        mu = mu[start:]
        u = mu / np.linalg.norm(mu, axis=-1, keepdims=True)
    return tau, pos, u


# * ========== PARSING ARGS ================
parser = argparse.ArgumentParser(
    description="Graph Plotter (FFT)",
    usage="%(prog)s [--dir SIMDIR] [--no-msd] [--no-oc] [--no-flow] -- BETA... RUNID... [PULLER_ID PUSHER_ID passive]",
)
parser.add_argument("--dir", default=".",
                    help="simulation folder: reads SIMDIR/movies, writes SIMDIR/graphs (default: cwd)")
parser.add_argument("items", nargs="*",
                    help="betas, then one run ID per beta; if the last item is 'passive', "
                         "two extra run IDs (puller, then pusher) follow the beta run IDs")
parser.add_argument("--msd", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--oc", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--flow", action=argparse.BooleanOptionalAction, default=True,
                    help="add a page with the flow field of every run that has a flow file")
args = parser.parse_args()

SIM_DIR = Path(args.dir).resolve()
GRAPH_DIR = SIM_DIR / "graphs"
# slurm analysis.sh points this into slurm_output/; local runs use SIMDIR/analysiserror.log
ERRORFILE = os.environ.get("ANALYSIS_ERRORFILE", str(SIM_DIR / "analysiserror.log"))

prntstr = "".join(f"{arg}: {value}\n" for arg, value in vars(args).items())
notify(f"Analysis Params (FFT)```\n{prntstr}```")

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

runs = [(f"{b:g}", rid) for b, rid in zip(beta_range, run_id_list)]
if passive:
    puller_id, pusher_id = items[2 * n_betas:]
    runs += [("puller", puller_id), ("pusher", pusher_id)]

if not runs:
    notify("No runs given. Nothing to analyse.")
    exit(4)

do_traj = args.msd or args.oc
if not (do_traj or args.flow):
    notify("--no-msd, --no-oc and --no-flow all passed. Skipping analysis.")
    exit(0)

# * ========== FIGURE ================
format_time = time.strftime("%Y_%m_%d_%H:%M:%S", time.localtime())
outfile = GRAPH_DIR / f"{format_time}_fft.pdf"

plt.style.use(["science", "no-latex"])
msdplot: Axes | None = None
msdfit: Axes | None = None
ocplot: Axes | None = None
ocfit: Axes | None = None
fig = None
if args.msd and args.oc:
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    msdplot, ocplot = axs[0]
    msdfit, ocfit = axs[1]
    fig.suptitle("MSD and Orientation Correlation")
elif args.msd:
    fig, (msdplot, msdfit) = plt.subplots(2, 1, figsize=(6, 8), sharex=True, sharey=True)
    fig.suptitle("MSD")
elif args.oc:
    fig, (ocplot, ocfit) = plt.subplots(2, 1, figsize=(6, 8))
    fig.suptitle("Orientation Correlation")

if msdplot is not None and msdfit is not None:
    msdplot.set_xlabel("Time"); msdplot.set_ylabel("MSD")
    msdfit.set_xlabel("Time"); msdfit.set_ylabel("MSD Fit")
if ocplot is not None and ocfit is not None:
    ocplot.set_xlabel("Time"); ocplot.set_ylabel("OC")
    ocfit.set_xlabel("Time"); ocfit.set_ylabel("OC (fit region)")

GRAPH_DIR.mkdir(parents=True, exist_ok=True)

# * ========== ANALYSING ================
notify("Analysis Started")
tau_c_rows = []   # (label, tau_C) for the table on the MSD fit panel

for i, (label, run_id) in enumerate(runs if do_traj else []):
    filename = str(SIM_DIR / "movies" / f"movie_{run_id}.lammpstrj")
    color = f"C{i % 10}"
    try:
        notify(f"Analysing {label}")
        t0 = time.time()
        tau, pos, u = load(filename)
        notify(f"  read {len(tau)} frames in {time.time() - t0:.1f} s")

        if msdplot is not None and msdfit is not None:
            t0 = time.time()
            msd = msd_fft(pos)
            notify(f"  MSD (FFT) in {time.time() - t0:.1f} s")
            pi = thin(len(tau))
            msdplot.loglog(tau[pi], msd[pi], color=color, label=label)
            try:
                m_b, c_b, m_d, c_d, ln_start, ln_tau_c, ln_end = msd_fit(tau[1:], msd[1:])
                tau_c = np.exp(ln_tau_c)
                tau_b = np.geomspace(np.exp(ln_start), tau_c, 100)
                tau_d = np.geomspace(tau_c, np.exp(ln_end), 100)
                tau_b_ext = np.geomspace(tau[1], np.exp(ln_start), 100)
                tau_d_ext = np.geomspace(np.exp(ln_end), tau[-1], 100)
                msdfit.loglog(tau_b, np.exp(c_b) * tau_b**m_b, color=color, ls="-",
                              label=rf"{label}: slopes {m_b:.3f}, {m_d:.3f}")
                msdfit.loglog(tau_d, np.exp(c_d) * tau_d**m_d, color=color, ls="-")
                msdfit.loglog(tau_b_ext, np.exp(c_b) * tau_b_ext**m_b, color=color, ls=":")
                msdfit.loglog(tau_d_ext, np.exp(c_d) * tau_d_ext**m_d, color=color, ls=":")
                tau_c_rows.append((label, tau_c))
                notify(f"{label}: MSD slopes {m_b:.3f} / {m_d:.3f}, tau_C = {tau_c:.3g}")
            except ValueError as e:
                msdfit.loglog(tau[pi], msd[pi], color=color, alpha=0.4,
                              label=f"{label}: no crossover")
                notify(f"{label}: MSD fit skipped: {e}")
            except Exception:
                err(f"MSD fit failed for {label}:\n{traceback.format_exc()}")

        if ocplot is not None and ocfit is not None:
            assert u is not None, f"{filename} has no mux/muy columns"
            t0 = time.time()
            corr = corr_fft(u)
            notify(f"  OC (FFT) in {time.time() - t0:.1f} s")
            pi = thin(len(tau))
            ocplot.plot(tau[pi], corr[pi], color=color, label=label)
            try:
                kww_beta, tau_r, stopidx = oc_fit(tau, corr)
                t_fit = tau[thin(stopidx)]
                ocfit.plot(t_fit, np.exp(-(t_fit / tau_r) ** kww_beta), "--", color=color,
                           label=rf"{label}: $\beta_{{KWW}}$={kww_beta:.3f}, $\tau_r$={tau_r:.3g}")
                notify(f"{label}: OC beta_KWW = {kww_beta:.4f}, tau_r = {tau_r:.4g}")
            except Exception:
                err(f"OC fit failed for {label}:\n{traceback.format_exc()}")

        notify(f"Analysed {label}")
        fig.savefig(outfile, bbox_inches="tight")
    except Exception:
        err(traceback.format_exc())
        exit(5)

for ax in (msdplot, msdfit, ocplot, ocfit):
    if ax is not None:
        ax.grid(True)
        ax.minorticks_on()
        if ax.get_legend_handles_labels()[1]:
            ax.legend(loc="upper left" if ax is msdfit else "best")

if msdfit is not None and tau_c_rows:
    table = "\n".join([rf"{'β':>6}  {'τ_C':>9}"] +
                      [f"{b:>6}  {tc:>9.3g}" for b, tc in tau_c_rows])
    msdfit.text(0.98, 0.02, table, transform=msdfit.transAxes, ha="right", va="bottom",
                family="monospace", fontsize="small",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

# * ========== FLOW FIELDS ================
flow_fig = None
if args.flow:
    flow_runs = [(label, run_id, flow_file(SIM_DIR, run_id)) for label, run_id in runs]
    for label, run_id, f in flow_runs:
        if not has_flow(f):
            notify(f"{label}: no flow file ({f}), skipping its flow field")
    flow_runs = [r for r in flow_runs if has_flow(r[2])]
    if flow_runs:
        ncols = min(len(flow_runs), 3)
        nrows = -(-len(flow_runs) // ncols)
        flow_fig, faxs = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows), squeeze=False)
        flow_fig.suptitle("Flow fields (swimmer frame)")
        for ax, (label, run_id, f) in zip(faxs.flat, flow_runs):
            try:
                strm = flow_data(f, ax)
                flow_fig.colorbar(strm.lines, ax=ax, label="|v|", fraction=0.046, pad=0.04)
                ax.set_title(rf"$\beta$ = {label}" if label not in ("puller", "pusher") else f"passive {label}")
                notify(f"Plotted flow field for {label}")
            except Exception:
                err(f"Flow plot failed for {label}:\n{traceback.format_exc()}")
                ax.set_visible(False)
        for ax in faxs.flat[len(flow_runs):]:
            ax.set_visible(False)
    else:
        notify("No flow files found for any run; no flow page.")

pages = [f for f in (fig, flow_fig) if f is not None]
if pages:
    with PdfPages(outfile) as pdf:
        for page in pages:
            pdf.savefig(page, bbox_inches="tight")
    notify(f"saved {outfile} ({len(pages)} page{'s' if len(pages) > 1 else ''})")
else:
    notify("Nothing to plot.")
