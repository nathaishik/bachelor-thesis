# ! THIS IS WORSE THAN THE SPECIALISED CASE

"""MSD of 2D ABPs from a LAMMPS dump, with automatic detection of power-law regimes.

Pipeline
--------
1. Read the dump with OVITO and unwrap the trajectories.
2. Drop the leading frame(s) whose dump spacing differs from the rest.
3. Per-particle MSD on log-spaced lags (time-origin average only), shape (n_lags, N).
4. Local slope alpha(tau) = d ln MSD / d ln tau and its jackknife error sigma_alpha
   (leave-one-particle-out; leave-one-block-out if N < 10).
5. Cut the tail at the first lag with sigma_alpha > SIGMA_TOL.
6. Plateaus of alpha: runs with |kappa| < KAPPA_TOL, kappa = d alpha / d ln tau.
7. Fit ln MSD = alpha ln tau + c on each plateau; crossovers from line intersections.
"""
import argparse

import numpy as np

# below this many particles the jackknife is done over time blocks
MIN_PARTICLES_JK = 10


# ---------------------------------------------------------------- input

def load_positions(filename):
    """Return (steps, u) with u the unwrapped 2D positions, shape (T, N, 2), sorted by id."""
    from ovito.io import import_file
    from ovito.modifiers import UnwrapTrajectoriesModifier

    pipeline = import_file(filename)
    pipeline.modifiers.append(UnwrapTrajectoriesModifier())

    steps, U = [], []
    for frame in range(pipeline.num_frames):
        data = pipeline.compute(frame)
        p = data.particles
        order = np.argsort(p["Particle Identifier"][...])
        U.append(p.positions[...][order][:, :2])
        steps.append(data.attributes["Timestep"])
    return np.array(steps), np.array(U)


def drop_irregular_start(steps, u):
    """Remove the leading frames whose spacing differs from the final dump interval.

    Returns (u, dstep) with uniformly spaced frames.
    """
    dstep = np.diff(steps)
    bad = np.where(dstep != dstep[-1])[0]
    start = bad[-1] + 1 if len(bad) else 0
    u, steps = u[start:], steps[start:]
    dstep = np.diff(steps)
    assert np.all(dstep == dstep[0]), f"non-uniform output spacing: {np.unique(dstep)}"
    return u, int(dstep[0])


# ---------------------------------------------------------------- MSD

def log_lags(max_lag, per_decade):
    """Unique integer lags 1..max_lag, approximately `per_decade` per decade."""
    n = int(np.ceil(np.log10(max_lag) * per_decade)) + 1
    return np.unique(np.round(np.geomspace(1, max_lag, n)).astype(int))


def msd_per_particle(u, lags):
    """MSD for every particle, averaged over time origins only. Shape (n_lags, N)."""
    T = u.shape[0]
    out = np.empty((len(lags), u.shape[1]))
    for i, m in enumerate(lags):
        d = u[m:] - u[:T - m]
        out[i] = np.mean(np.sum(d**2, axis=-1), axis=0)
    return out


def msd_per_block(u, lags, n_blocks):
    """MSD of each of `n_blocks` consecutive time blocks (averaged over particles
    and over the origins inside the block). Shape (n_lags, n_blocks)."""
    L = u.shape[0] // n_blocks
    blocks = [u[b * L:(b + 1) * L] for b in range(n_blocks)]
    return np.column_stack([msd_per_particle(blk, lags).mean(axis=1) for blk in blocks])


def local_slope(lntau, msd):
    """alpha = d ln MSD / d ln tau along axis 0."""
    return np.gradient(np.log(msd), lntau, axis=0)


def jackknife_alpha(lntau, samples):
    """Jackknife the local slope over the columns of `samples` (n_lags, n).

    Each column is one independent sample (a particle or a time block); the MSD
    estimate is their mean. Leave-one-out means in closed form: (S - x_j)/(n - 1).
    Returns (msd, alpha, sigma_alpha).
    """
    n = samples.shape[1]
    S = samples.sum(axis=1)
    msd = S / n
    alpha = local_slope(lntau, msd)
    loo = (S[:, None] - samples) / (n - 1)
    alpha_j = local_slope(lntau, loo)
    sigma = np.sqrt((n - 1) / n * np.sum((alpha_j - alpha_j.mean(axis=1, keepdims=True))**2, axis=1))
    return msd, alpha, sigma


def compute_msd(u, frame_time, per_decade=8, n_blocks=10):
    """MSD(tau), alpha(tau) and sigma_alpha(tau) on log-spaced lags.

    Uses a particle jackknife if N >= MIN_PARTICLES_JK, else a time-block jackknife
    with lags limited to the block length. Returns a dict.
    """
    T, N = u.shape[:2]
    if N >= MIN_PARTICLES_JK:
        method = f"particle jackknife (N = {N})"
        lags = log_lags(T - 1, per_decade)
        samples = msd_per_particle(u, lags)
    else:
        L = T // n_blocks
        if L < 3:
            raise ValueError(f"block length {L} too short for {T} frames and {n_blocks} blocks")
        method = f"block jackknife (N = {N} < {MIN_PARTICLES_JK}; {n_blocks} blocks of {L} frames)"
        lags = log_lags(L - 1, per_decade)
        samples = msd_per_block(u, lags, n_blocks)
    tau = lags * frame_time
    msd, alpha, sigma = jackknife_alpha(np.log(tau), samples)
    return dict(tau=tau, msd=msd, alpha=alpha, sigma=sigma, method=method)


# ---------------------------------------------------------------- regimes

def tail_cut(sigma, sigma_tol):
    """Number of bins to keep: everything before the first bin with sigma > sigma_tol."""
    noisy = np.where(sigma > sigma_tol)[0]
    return int(noisy[0]) if len(noisy) else len(sigma)


def find_plateaus(lntau, alpha, kappa_tol=0.2, min_decades=0.4, merge_tol=0.1):
    """Runs of bins where alpha is flat. Returns a list of (start, end), end exclusive.

    A bin is flat if |d alpha / d ln tau| < kappa_tol. Neighbouring runs separated by
    at most one bin with mean alpha differing by < merge_tol are merged first; then
    runs spanning < min_decades (first to last bin) or with < 3 bins are dropped.
    """
    if len(alpha) < 2:
        return []
    kappa = np.gradient(alpha, lntau)
    flat = np.abs(kappa) < kappa_tol
    edges = np.diff(np.pad(flat.astype(int), 1))
    runs = list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))

    merged = []
    for s, e in runs:
        if merged:
            ps, pe = merged[-1]
            if s - pe <= 1 and abs(alpha[ps:pe].mean() - alpha[s:e].mean()) < merge_tol:
                merged[-1] = (ps, e)
                continue
        merged.append((s, e))

    ln10 = np.log(10)
    return [(int(s), int(e)) for s, e in merged
            if e - s >= 3 and (lntau[e - 1] - lntau[s]) / ln10 >= min_decades]


def fit_plateaus(lntau, lnmsd, alpha, runs):
    """Fit ln MSD = alpha ln tau + c on each run. Returns a list of dicts."""
    fits = []
    for s, e in runs:
        (a, c), cov = np.polyfit(lntau[s:e], lnmsd[s:e], 1, cov=True)
        fits.append(dict(
            alpha=a,
            alpha_err=np.sqrt(cov[0, 0]),
            alpha_mean=alpha[s:e].mean(),
            intercept=c,
            tau_lo=np.exp(lntau[s]),
            tau_hi=np.exp(lntau[e - 1]),
            decades=(lntau[e - 1] - lntau[s]) / np.log(10),
            start=s,
            end=e,
        ))
    return fits


def find_crossovers(fits):
    """Intersection of the fit lines of every neighbouring pair (k, k+1).

    `flagged` is True if tau_C is not between tau_hi[k] and tau_lo[k+1].
    """
    out = []
    for k in range(len(fits) - 1):
        f0, f1 = fits[k], fits[k + 1]
        if f0["alpha"] == f1["alpha"]:
            tau_c = np.nan
        else:
            tau_c = np.exp((f1["intercept"] - f0["intercept"]) / (f0["alpha"] - f1["alpha"]))
        flagged = not (f0["tau_hi"] <= tau_c <= f1["tau_lo"])
        out.append(dict(k=k, tau_c=tau_c, flagged=flagged))
    return out


def analyse(res, sigma_tol=0.05, kappa_tol=0.2, min_decades=0.4, merge_tol=0.1):
    """Tail cut, plateaus, fits and crossovers for the output of compute_msd.

    Adds keys 'cut', 'plateaus', 'crossovers' to a copy of `res`.
    """
    res = dict(res)
    cut = tail_cut(res["sigma"], sigma_tol)
    lntau = np.log(res["tau"][:cut])
    lnmsd = np.log(res["msd"][:cut])
    alpha = res["alpha"][:cut]
    runs = find_plateaus(lntau, alpha, kappa_tol, min_decades, merge_tol)
    res["cut"] = cut
    res["plateaus"] = fit_plateaus(lntau, lnmsd, alpha, runs)
    res["crossovers"] = find_crossovers(res["plateaus"])
    return res


def run(filename, dt=0.01, per_decade=8, n_blocks=10, particles=None, **tols):
    """Full analysis of a dump file. `particles` optionally selects a subset (index/slice)."""
    steps, u = load_positions(filename)
    u, dstep = drop_irregular_start(steps, u)
    if particles is not None:
        u = u[:, particles]
    res = compute_msd(u, dstep * dt, per_decade, n_blocks)
    return analyse(res, **tols)


# ---------------------------------------------------------------- output

def print_report(res):
    tau, cut = res["tau"], res["cut"]
    print(f"error method: {res['method']}")
    if cut < len(tau):
        print(f"tail cut: kept {cut}/{len(tau)} lags, tau <= {tau[cut - 1]:.4g}")
    else:
        print(f"tail cut: none, kept all {len(tau)} lags")

    print(f"\n{len(res['plateaus'])} plateau(s)")
    print(f"{'#':>2} {'alpha':>7} {'err':>6} {'<alpha>':>7} {'intercept':>9} "
          f"{'tau_lo':>9} {'tau_hi':>9} {'decades':>7}")
    for i, f in enumerate(res["plateaus"]):
        print(f"{i:>2} {f['alpha']:7.3f} {f['alpha_err']:6.3f} {f['alpha_mean']:7.3f} "
              f"{f['intercept']:9.3f} {f['tau_lo']:9.4g} {f['tau_hi']:9.4g} {f['decades']:7.2f}")

    print(f"\n{len(res['crossovers'])} crossover(s)")
    print(f"{'pair':>5} {'tau_C':>9}  note")
    for c in res["crossovers"]:
        note = "outside the gap between the plateaus" if c["flagged"] else ""
        print(f"{c['k']}-{c['k'] + 1:<3} {c['tau_c']:9.4g}  {note}")


def save_dat(res, path):
    np.savetxt(path, np.column_stack([res["tau"], res["msd"], res["alpha"], res["sigma"]]),
               header="tau MSD alpha sigma_alpha")


def plot(res, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scienceplots  # noqa: F401  (registers the "science" style)

    tau, msd, alpha, sigma, cut = res["tau"], res["msd"], res["alpha"], res["sigma"], res["cut"]
    plt.style.use(["science", "no-latex"])
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(6, 11), sharex=True)
    fig.suptitle(f"MSD for {title}")

    ax1.loglog(tau, msd, "o-", ms=3)
    ax1.set_ylabel("MSD")
    ax1.set_title("(a)", loc="left")

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    ax2.loglog(tau, msd, "o", ms=3, color="grey", alpha=0.5, label="data")
    for i, f in enumerate(res["plateaus"]):
        t = np.geomspace(f["tau_lo"], f["tau_hi"], 50)
        ax2.loglog(t, np.exp(f["intercept"]) * t**f["alpha"], lw=2, color=colors[(i + 1) % len(colors)],
                   label=rf"fit {i}: $\alpha$ = {f['alpha']:.3f}")
    for c in res["crossovers"]:
        if np.isfinite(c["tau_c"]):
            ax2.axvline(c["tau_c"], color="k", ls="--", lw=0.8,
                        label=rf"$\tau_C$ ({c['k']},{c['k'] + 1}) = {c['tau_c']:.3g}")
    ax2.set_ylabel("MSD")
    ax2.set_title("(b)", loc="left")
    ax2.legend(fontsize=7)

    ax3.errorbar(tau, alpha, yerr=sigma, fmt="o-", ms=3, capsize=2, color=colors[0])
    for i, f in enumerate(res["plateaus"]):
        col = colors[(i + 1) % len(colors)]
        ax3.axvspan(f["tau_lo"], f["tau_hi"], color=col, alpha=0.2)
        ax3.hlines(f["alpha"], f["tau_lo"], f["tau_hi"], color=col, lw=2)
    if cut < len(tau):
        ax3.axvline(tau[cut], color="r", ls=":", label="tail cut")
        ax3.legend(fontsize=7)
    ax3.set_xscale("log")
    ax3.set_xlabel(r"$\tau$")
    ax3.set_ylabel(r"$\alpha = d\ln\mathrm{MSD}/d\ln\tau$")
    ax3.set_title("(c)", loc="left")

    for ax in (ax1, ax2, ax3):
        ax.minorticks_on()
        ax.grid(True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def build_parser():
    parser = argparse.ArgumentParser(prog="msd_gen", description="MSD and power-law regimes of ABP trajectories")
    inputgroup = parser.add_mutually_exclusive_group(required=True)
    inputgroup.add_argument("--run_id", help="Provide Run ID")
    inputgroup.add_argument("--filename", help="Provide filename")
    parser.add_argument("--dt", type=float, default=0.01, help="time per step")
    parser.add_argument("--per_decade", type=int, default=8, help="log-spaced lags per decade")
    parser.add_argument("--sigma_tol", type=float, default=0.05, help="tail cut: max jackknife error on alpha")
    parser.add_argument("--kappa_tol", type=float, default=0.2, help="flat if |d alpha / d ln tau| < this")
    parser.add_argument("--min_decades", type=float, default=0.4, help="minimum plateau length in decades")
    parser.add_argument("--merge_tol", type=float, default=0.1, help="merge runs whose mean alpha differ by less")
    parser.add_argument("--blocks", type=int, default=10, help="time blocks for the jackknife when N < 10")
    parser.add_argument("--out", default="msd_plots_gen", help="output prefix (.pdf and .dat)")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    filename = args.filename or f"movies/movie_{args.run_id}.lammpstrj"

    res = run(filename, dt=args.dt, per_decade=args.per_decade, n_blocks=args.blocks,
              sigma_tol=args.sigma_tol, kappa_tol=args.kappa_tol,
              min_decades=args.min_decades, merge_tol=args.merge_tol)
    print_report(res)
    plot(res, filename, f"{args.out}.pdf")
    save_dat(res, f"{args.out}.dat")
    print(f"\nsaved {args.out}.pdf and {args.out}.dat")
