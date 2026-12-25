"""FFT version of analysis_slurm.py: same arguments, same plots, but reads each trajectory once
(traj.read_lammpstrj) and computes MSD / OC with FFT correlations (O(T log T)).

Usage: python analysis/plotting.py [--dir SIMDIR] [--no-msd] [--no-oc] [--no-flow] [--no-rdf] [--rdf-dr DR] -- LABEL... RUNID... [PASSIVE_ID passive]
LABEL is a beta (single-species runs, e.g. rigid_body) or BETA1,BETA2,PP_FRAC (two-species runs, e.g. multi).
Input:  SIMDIR/movies/movie_<RUNID>.lammpstrj, SIMDIR/flow/flow_data_<RUNID>.dat (flow page, if present)
Output: SIMDIR/graphs/<start time>_fft.pdf, pages:
  MSD / OC (all swimmers), g(r) (all swimmers),
  [two-species labels only: type 1 MSD / OC, type 1 g11(r), type 2 MSD / OC, type 2 g22(r),
   cross g12(r), diffusion coefficient D of each type vs pp_frac],
  flow fields (runs with a flow file).
Type 1 swimmers have beta1, type 2 have beta2 (the dump's type column).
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

from traj import read_lammpstrj, uniform_tail, msd_fft, corr_fft, rdf_fft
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


def run_label(item):
    """'2' -> ('2', None); '-2,2,0.5' -> ('(-2,2) f=0.5', (-2.0, 2.0, 0.5)) (beta pair and pp_frac)."""
    nums = [float(x) for x in item.split(",")]
    if len(nums) == 1:
        return f"{nums[0]:g}", None
    if len(nums) == 3:
        return f"({nums[0]:g},{nums[1]:g}) f={nums[2]:g}", tuple(nums)
    raise ValueError(f"expected BETA or BETA1,BETA2,PP_FRAC, got {item!r}")


def run_colors(n):
    """n distinct colours: tab10 (n <= 10), tab20 (n <= 20), else n samples of turbo (ends trimmed)."""
    if n <= 10:
        return [plt.get_cmap("tab10")(i) for i in range(n)]
    if n <= 20:
        return [plt.get_cmap("tab20")(i) for i in range(n)]
    return list(plt.get_cmap("turbo")(np.linspace(0.05, 0.95, n)))


def run_text(label, nums, t=None, tex=True, partner=False):
    """Legend (tex) or log / table (plain) text of a run, or of species t of a two-species run.

    all swimmers: 'β1=4, β2=-4, f=0.25'; type t: 'β1=4, f=0.25' (f is always the type-1 fraction),
    with the other species' beta appended when partner is set (several beta pairs share a page).
    """
    B = (lambda i: rf"$\beta_{i}$") if tex else (lambda i: f"β{i}")
    if nums is None:
        if label == "passive":
            return label
        return (r"$\beta$" if tex else "β") + f"={label}"
    b1, b2, f = nums
    fpart = "" if f is None else f", f={f:g}"
    if t is None:
        return f"{B(1)}={b1:g}, {B(2)}={b2:g}{fpart}"
    other = 2 if t == 1 else 1
    text = f"{B(t)}={(b1 if t == 1 else b2):g}{fpart}"
    if partner:
        text += f" ({B(other)}={(b2 if t == 1 else b1):g})"
    return text


def thin(n, npts=3000):
    """Indices 1..n-1, log- and linearly spaced, for plotting long curves (fits use all points)."""
    if n <= 2 * npts:
        return np.arange(1, n)
    return np.unique(np.concatenate([np.geomspace(1, n - 1, npts),
                                     np.linspace(1, n - 1, npts)]).astype(int))


def load(filename, dt=DT):
    """Read once; return lag times, unwrapped positions, unit orientations (uniform part), box, types."""
    steps, pos, mu, box, types = read_lammpstrj(filename)
    start = uniform_tail(steps)
    steps, pos = steps[start:], pos[start:]
    dstep = np.diff(steps)
    assert np.all(dstep == dstep[0]), f"non-uniform output spacing: {np.unique(dstep)}"
    tau = np.arange(len(steps)) * dstep[0] * dt
    u = None
    if mu is not None:
        mu = mu[start:]
        u = mu / np.linalg.norm(mu, axis=-1, keepdims=True)
    return tau, pos, u, box, types


class MsdOcFig:
    """One MSD / OC page (2x2, or 2x1 when only one of them is on) and its tau_C table."""

    def __init__(self, title, msd, oc):
        self.msdplot: Axes | None = None
        self.msdfit: Axes | None = None
        self.ocplot: Axes | None = None
        self.ocfit: Axes | None = None
        self.fig = None
        self.tau_c_rows = []
        if msd and oc:
            self.fig, axs = plt.subplots(2, 2, figsize=(12, 8))
            self.msdplot, self.ocplot = axs[0]
            self.msdfit, self.ocfit = axs[1]
            self.fig.suptitle(f"MSD and Orientation Correlation{title}")
        elif msd:
            self.fig, (self.msdplot, self.msdfit) = plt.subplots(2, 1, figsize=(6, 8), sharex=True, sharey=True)
            self.fig.suptitle(f"MSD{title}")
        elif oc:
            self.fig, (self.ocplot, self.ocfit) = plt.subplots(2, 1, figsize=(6, 8))
            self.fig.suptitle(f"Orientation Correlation{title}")
        if self.msdplot is not None and self.msdfit is not None:
            self.msdplot.set_xlabel("Time"); self.msdplot.set_ylabel("MSD")
            self.msdfit.set_xlabel("Time"); self.msdfit.set_ylabel("MSD Fit")
        if self.ocplot is not None and self.ocfit is not None:
            self.ocplot.set_xlabel("Time"); self.ocplot.set_ylabel("OC")
            self.ocfit.set_xlabel("Time"); self.ocfit.set_ylabel("OC (fit region)")

    def plot(self, label, color, tau, pos, u, filename="", text=None):
        """MSD and OC curves + fits of one run (or one species of it). Returns D (2D) or None.
        label goes in the legends, text (default: label) in the tau_C table and the log."""
        text = label if text is None else text
        D = None
        msdplot, msdfit, ocplot, ocfit = self.msdplot, self.msdfit, self.ocplot, self.ocfit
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
                self.tau_c_rows.append((text, tau_c))
                # D from MSD = 4 D tau over the diffusive window [tau_C, end of the late fit]
                late = (tau >= tau_c) & (tau <= np.exp(ln_end)) & (tau > 0)
                if late.any():
                    D = float(np.mean(msd[late] / (4 * tau[late])))
                notify(f"{text}: MSD slopes {m_b:.3f} / {m_d:.3f}, tau_C = {tau_c:.3g}"
                       + (f", D = {D:.4g}" if D is not None else ""))
            except ValueError as e:
                msdfit.loglog(tau[pi], msd[pi], color=color, alpha=0.2,
                                   label=f"{label}: no crossover")
                notify(f"{text}: MSD fit skipped (no D): {e}")
            except Exception:
                err(f"MSD fit failed for {text}:\n{traceback.format_exc()}")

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
                notify(f"{text}: OC beta_KWW = {kww_beta:.4f}, tau_r = {tau_r:.4g}")
            except Exception:
                err(f"OC fit failed for {text}:\n{traceback.format_exc()}")
        return D

    def finish(self):
        for ax in (self.msdplot, self.msdfit, self.ocplot, self.ocfit):
            if ax is not None:
                ax.minorticks_on()
                if ax.get_legend_handles_labels()[1]:
                    ax.legend(loc="upper left" if ax is self.msdfit else "best")
        if self.msdfit is not None and self.tau_c_rows:
            w = max(6, *(len(b) for b, _ in self.tau_c_rows))
            table = "\n".join([rf"{'run':>{w}}  {'τ_C':>9}"] +
                              [f"{b:>{w}}  {tc:>9.3g}" for b, tc in self.tau_c_rows])
            self.msdfit.text(0.98, 0.02, table, transform=self.msdfit.transAxes, ha="right", va="bottom",
                             family="monospace", fontsize="small",
                             bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))


def rdf_page(title, rows, ylabel="g(r)"):
    """One g(r) page from rows (label, color, r, g); None if there are no rows."""
    if not rows:
        return None
    f, ax = plt.subplots(figsize=(7, 5))
    f.suptitle(title)
    for label, color, r, g in rows:
        ax.plot(r, g, color=color, label=label)
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xlabel("r"); ax.set_ylabel(ylabel)
    ax.minorticks_on(); ax.legend(loc="best")
    return f


def try_rdf(rows, label, text, color, what, *a, **kw):
    """g(r) of one run into rows, with label for the legend and text for the log."""
    try:
        t0 = time.time()
        r, g = rdf_fft(*a, **kw)
        rows.append((label, color, r, g))
        notify(f"  {what} (FFT) in {time.time() - t0:.1f} s")
    except Exception:
        err(f"{what} failed for {text}:\n{traceback.format_exc()}")


# * ========== PARSING ARGS ================
parser = argparse.ArgumentParser(
    description="Graph Plotter (FFT)",
    usage="%(prog)s [--dir SIMDIR] [--no-msd] [--no-oc] [--no-flow] [--no-rdf] [--rdf-dr DR] -- LABEL... RUNID... [PASSIVE_ID passive]",
)
parser.add_argument("--dir", default=".",
                    help="simulation folder: reads SIMDIR/movies, writes SIMDIR/graphs (default: cwd)")
parser.add_argument("items", nargs="*",
                    help="labels (BETA or BETA1,BETA2,PP_FRAC), then one run ID per label; if the last item is 'passive', "
                         "one passive (Pe = 0) run ID follows the beta run IDs")
parser.add_argument("--msd", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--oc", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--flow", action=argparse.BooleanOptionalAction, default=True,
                    help="add a page with the flow field of every run that has a flow file")
parser.add_argument("--rdf", action=argparse.BooleanOptionalAction, default=True,
                    help="add a page with the radial distribution function g(r) of every run")
parser.add_argument("--rdf-dr", type=float, default=0.5, help="g(r) bin width (default 0.5)")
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

n_extra = 1 if passive else 0
n_active2 = len(items) - n_extra
if n_active2 < 0 or n_active2 % 2 != 0:
    notify(f"Bad argument count: got {len(items)} items (passive={passive}). "
           f"Expected 2*N{' + 1' if passive else ''}.")
    exit(4)

n_betas = n_active2 // 2
try:
    parsed = [run_label(b) for b in items[:n_betas]]
except ValueError:
    notify(f"Could not parse labels: {items[:n_betas]}")
    exit(4)
run_id_list = items[n_betas:2 * n_betas]

# each run: (label, run ID, (beta1, beta2, pp_frac) for two-species runs else None)
runs = [(label, run_id, nums) for (label, nums), run_id in zip(parsed, run_id_list)]
if passive:
    # Pe = 0 reference run: its beta / pp_frac do not matter, it is only for comparison
    runs.append(("passive", items[2 * n_betas], None))
paired = any(nums is not None for *_, nums in runs)
# several beta pairs: per-type legends also name the other species' beta, to tell the pairs apart
partner = len({nums[:2] for *_, nums in runs if nums is not None}) > 1
colors = run_colors(len(runs))

if not runs:
    notify("No runs given. Nothing to analyse.")
    exit(4)

do_traj = args.msd or args.oc or args.rdf
if not (do_traj or args.flow):
    notify("--no-msd, --no-oc, --no-flow and --no-rdf all passed. Skipping analysis.")
    exit(0)

# * ========== FIGURE ================
format_time = time.strftime("%Y_%m_%d_%H:%M:%S", time.localtime())
outfile = GRAPH_DIR / f"{format_time}_fft.pdf"

plt.style.use(["science", "no-latex"])
plt.rcParams["axes.grid"] = True          # grid on every axis (the science style turns it off)
plt.rcParams["axes.grid.which"] = "both"  # minor lines too: a log axis spanning ~1 decade has almost no major ticks


def style_grid(f):
    """Lighter minor grid lines than major ones, on every axis of figure f."""
    for ax in f.axes:
        ax.minorticks_on()
        ax.grid(True, which="major", alpha=0.6, linewidth=0.6)
        ax.grid(True, which="minor", alpha=0.25, linewidth=0.4)
do_msd_oc = args.msd or args.oc
F_NOTE = " (f = fraction of type 1)" if paired else ""
main = MsdOcFig(F_NOTE, args.msd, args.oc) if do_msd_oc else None
fig = main.fig if main is not None else None
# per-species pages, only for two-species runs
species = {}
if paired and do_msd_oc:
    species = {t: MsdOcFig(rf" — type {t} ($\beta_{t}$){F_NOTE}", args.msd, args.oc) for t in (1, 2)}

GRAPH_DIR.mkdir(parents=True, exist_ok=True)

# * ========== ANALYSING ================
notify("Analysis Started")
rdf_rows = []                       # (label, color, r, g) for the g(r) page
rdf_type_rows = {1: [], 2: []}      # g11, g22
rdf_cross_rows = []                 # g12
d_rows = []                         # (beta1, beta2, pp_frac, type, D)

for i, (label, run_id, nums) in enumerate(runs if do_traj else []):
    filename = str(SIM_DIR / "movies" / f"movie_{run_id}.lammpstrj")
    color = colors[i]
    try:
        lab, txt = run_text(label, nums), run_text(label, nums, tex=False)
        notify(f"Analysing {txt}")
        t0 = time.time()
        tau, pos, u, box, types = load(filename)
        notify(f"  read {len(tau)} frames in {time.time() - t0:.1f} s")

        if main is not None:
            main.plot(lab, color, tau, pos, u, filename, text=txt)

        if args.rdf:
            if pos.shape[1] < 2:
                notify(f"{txt}: only {pos.shape[1]} particle, skipping g(r)")
            else:
                try_rdf(rdf_rows, lab, txt, color, "g(r)", pos, box, dr=args.rdf_dr)

        if nums is not None:
            masks = {t: types == t for t in (1, 2)}
            for t, mask in masks.items():
                n_t = int(mask.sum())
                tlab = run_text(label, nums, t, partner=partner)
                tlabel = run_text(label, nums, t, tex=False, partner=partner)
                if n_t == 0:
                    notify(f"{tlabel} [type {t}]: no swimmers, skipping")
                    continue
                notify(f"Analysing {tlabel} [type {t}] ({n_t} swimmers)")
                if t in species:
                    D = species[t].plot(tlab, color, tau, pos[:, mask],
                                        None if u is None else u[:, mask], filename, text=tlabel)
                    if D is not None:
                        d_rows.append((*nums, t, D))
                if args.rdf:
                    if n_t < 2:
                        notify(f"{tlabel}: only {n_t} swimmer, skipping g{t}{t}(r)")
                    else:
                        try_rdf(rdf_type_rows[t], tlab, tlabel, color, f"g{t}{t}(r)",
                                pos[:, mask], box, dr=args.rdf_dr)
            if args.rdf and masks[1].any() and masks[2].any():
                try_rdf(rdf_cross_rows, lab, txt, color, "g12(r)",
                        pos[:, masks[1]], box, dr=args.rdf_dr, pos_b=pos[:, masks[2]])

        notify(f"Analysed {txt}")
        if fig is not None:
            fig.savefig(outfile, bbox_inches="tight")
    except Exception:
        err(traceback.format_exc())
        exit(5)

for f in (main, *species.values()):
    if f is not None:
        f.finish()

# * ========== RADIAL DISTRIBUTION ================
rdf_fig = None
rdf_type_figs = {1: None, 2: None}
cross_fig = None
if args.rdf:
    rdf_fig = rdf_page(f"Radial distribution function{F_NOTE}", rdf_rows)
    if rdf_fig is None:
        notify("No g(r) computed for any run; no g(r) page.")
    if paired:
        rdf_type_figs = {t: rdf_page(rf"Radial distribution function — type {t} ($\beta_{t}$){F_NOTE}",
                                     rdf_type_rows[t], ylabel=f"$g_{{{t}{t}}}(r)$") for t in (1, 2)}
        cross_fig = rdf_page(f"Radial distribution function — type 1 to type 2{F_NOTE}",
                             rdf_cross_rows, ylabel="$g_{12}(r)$")

# * ========== DIFFUSION COEFFICIENT vs PP_FRAC ================
d_fig = None
if d_rows:
    pairs = list(dict.fromkeys((b1, b2) for b1, b2, *_ in d_rows))
    pair_colors = run_colors(len(pairs))
    d_fig, dax = plt.subplots(figsize=(7, 5))
    d_fig.suptitle(r"Diffusion coefficient vs pp_frac (MSD = 4D$\tau$, diffusive regime)")
    for (b1, b2), pc in zip(pairs, pair_colors):
        for t, style, marker in ((1, "-", "o"), (2, "--", "s")):
            pts = sorted((f, D) for a, b, f, tt, D in d_rows if (a, b) == (b1, b2) and tt == t)
            if not pts:
                continue
            fs, Ds = zip(*pts)
            beta_t = b1 if t == 1 else b2
            dax.plot(fs, Ds, ls=style, marker=marker, color=pc,
                     label=f"type {t}: " + run_text("", (b1, b2, None), t, partner=len(pairs) > 1))
    dax.set_xlabel("pp_frac (fraction of type 1)"); dax.set_ylabel("D")
    dax.minorticks_on(); dax.legend(loc="best")
elif paired and args.msd:
    notify("No diffusion coefficient for any species; no D page.")

# * ========== FLOW FIELDS ================
flow_fig = None
if args.flow:
    flow_runs = [(run_text(label, nums), run_id, flow_file(SIM_DIR, run_id)) for label, run_id, nums in runs]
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
                ax.set_title(label)
                notify(f"Plotted flow field for {label}")
            except Exception:
                err(f"Flow plot failed for {label}:\n{traceback.format_exc()}")
                ax.set_visible(False)
        for ax in faxs.flat[len(flow_runs):]:
            ax.set_visible(False)
    else:
        notify("No flow files found for any run; no flow page.")

pages = [f for f in (fig, rdf_fig,
                     species[1].fig if 1 in species else None, rdf_type_figs[1],
                     species[2].fig if 2 in species else None, rdf_type_figs[2],
                     cross_fig, d_fig, flow_fig) if f is not None]
if pages:
    with PdfPages(outfile) as pdf:
        for page in pages:
            if page is not flow_fig:
                style_grid(page)
            pdf.savefig(page, bbox_inches="tight")
    notify(f"saved {outfile} ({len(pages)} page{'s' if len(pages) > 1 else ''})")
else:
    notify("Nothing to plot.")
