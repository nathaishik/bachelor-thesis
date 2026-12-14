from ovito.io import import_file
from ovito.modifiers import UnwrapTrajectoriesModifier
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import argparse

import scienceplots

def msd_data(filename, dt = 0.02):
    pipeline = import_file(filename)

    unwrap_mod = UnwrapTrajectoriesModifier()
    pipeline.modifiers.append(unwrap_mod)

    steps, U = [], []

    NFRAMES = pipeline.num_frames

    for frame in range(NFRAMES):
        data = pipeline.compute(frame)
        p = data.particles
        order = np.argsort(p["Particle Identifier"][...])
        n_heads = int(np.sum(p.particle_types[...] == 1))
        assert len(order) % n_heads == 0, "atom count not divisible by number of type-1 heads"
        # n_mono = len(order) // n_heads
        # pos = p.positions[...][order][:, :2].reshape(n_heads, n_mono, 2)
        pos = p.positions[...][order][:, :2]
        
        # calculation of the mean position
        # m = pos.mean(axis=1)
        U.append(pos)
        steps.append(data.attributes["Timestep"])
        
    u = np.array(U)
    steps = np.array(steps)
    T, N = u.shape[:2]

    dstep = np.diff(steps)
    good = np.where(dstep != dstep[-1])[0]
    start = good[-1] + 1 if len(good) else 0
    u, steps = u[start:], steps[start:]
    T = len(steps)
    dstep = np.diff(steps)

    assert np.all(dstep == dstep[0]), f"non-uniform output spacing: {np.unique(dstep)}"
    tau = np.arange(T) * dstep[0] * dt

    msd = np.empty(len(tau))

    for m in range(T):
        d = u[m:] -  u[:T - m]
        msd[m] = np.mean(np.sum(d**2, axis=-1)) 

    return tau, msd

def msd_fit(tau, msd):
    # the slope curve
    msd = np.asarray(msd)
    tau = np.asarray(tau)
    # bins per decade
    BINDEC = 5

    tau_min = min(tau)
    tau_max = max(tau)

    decs = np.log10(tau_max/tau_min)
    edges  = np.geomspace(tau_min, tau_max, int(np.ceil(decs*BINDEC)) + 1)

    idx = np.digitize(tau, edges)

    sums = np.bincount(idx, weights=np.log(msd))
    times = np.bincount(idx, weights=np.log(tau))
    counts = np.bincount(idx)
    mask = counts > 0
    lnmsd = sums[mask]/counts[mask]
    lntau = times[mask]/counts[mask]
    slope = np.gradient(lnmsd, lntau)

   
    NOISE_WIN = 3
    NOISE_TOL = 0.08
    dslope = np.diff(slope)
    cut = len(slope)
    for i in range(len(dslope) - NOISE_WIN + 1):
        if np.std(dslope[i:i + NOISE_WIN]) > NOISE_TOL:
            cut = i + 1
            break

    neg = np.where(slope[:cut] <= 0)[0]
    if len(neg):
        cut = neg[0]
    lntau, lnmsd, slope = lntau[:cut], lnmsd[:cut], slope[:cut]

    TOL = 0.15
    peak = int(np.argmax(slope))

    lo = peak
    while lo > 0 and slope[lo - 1] >= slope[peak] - TOL:
        lo -= 1
    hi = peak
    while hi < cut - 1 and slope[hi + 1] >= slope[peak] - TOL:
        hi += 1
    early = np.arange(lo, hi + 1)


    late = np.arange(hi + 1, cut)
    late = late[np.std(slope[late]) < TOL]
    if len(late) < 3:
        print(f"warning: only {len(late)} bins reached slope < {1 + TOL}; "
              "using the last 3 kept bins for the late fit")
        late = np.arange(max(hi + 1, cut - 3), cut)

    m_b, c_b = np.polyfit(lntau[early], lnmsd[early], 1)
    m_d, c_d = np.polyfit(lntau[late], lnmsd[late], 1)
    ln_tau_c = (c_d - c_b) / (m_b - m_d)

    print(f"kept bins: {cut}/{mask.sum()} (tail cut at tau = {np.exp(lntau[-1]):.3g})")
    print(f"early fit: tau in [{np.exp(lntau[early[0]]):.3g}, {np.exp(lntau[early[-1]]):.3g}], slope {m_b:.3f}")
    print(f"late  fit: tau in [{np.exp(lntau[late[0]]):.3g}, {np.exp(lntau[late[-1]]):.3g}], slope {m_d:.3f}")
    print(f"tau_C = {np.exp(ln_tau_c):.3g}")

    return m_b, c_b, m_d, c_d, lntau[early[0]], ln_tau_c, lntau[late[-1]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog='MSD Calcular', description="run scripts and generate msd graphs")
    inputgroup = parser.add_mutually_exclusive_group(required=True)
    inputgroup.add_argument("--run_id", help="Provide Run ID")
    inputgroup.add_argument("--filename", help="Provide filename")
    parser.add_argument("--dt", type=float, default=0.01, help="time per step")
    args = parser.parse_args()

    if args.filename:
        filename = args.filename
    else:
        filename = f"movies/movie_{args.run_id}.lammpstrj"

    lags, msd = msd_data(filename, dt=args.dt)
    m_b, c_b, m_d, c_d, start, two, one = msd_fit(lags[1:], msd[1:])

    plt.style.use(["science", "no-latex"])
    fig, axs = plt.subplots(2, 1, figsize=(6, 8),sharex=True, sharey=True)
    ax1: Axes = axs[0]
    ax2: Axes = axs[1]
    fig.suptitle(f"MSD for {filename}")
    ax1.loglog(lags[1:], msd[1:], label=f"{filename}")
    ax1.set_xlabel("Time"); ax1.set_ylabel("MSD")

    # convert ln(MSD) = m ln(tau) + c back to  MSD = e^(m*tau + c)
    tau_c = np.exp(two)
    tau_b = np.geomspace(np.exp(start), tau_c, 100)
    tau_d = np.geomspace(tau_c, np.exp(one), 100)
    ax2.loglog(lags[1:], msd[1:], color="grey", alpha=0.4, label="data")
    ax2.loglog(tau_b, np.exp(c_b) * tau_b**m_b, label=f"slope: {m_b:.3f}")
    ax2.loglog(tau_d, np.exp(c_d) * tau_d**m_d, label=f"slope: {m_d:.3f}")
    ax2.axvline(x=tau_c, color="k", ls="--", label=rf"$\tau_C$ = {tau_c:.3g}")
    ax2.set_xlabel("Time"); ax2.set_ylabel("MSD Fit")
    ax2.legend()
    ax1.minorticks_on()
    ax1.grid(True)
    ax2.minorticks_on()
    ax2.grid(True)
    plt.savefig("msd_plots.pdf", bbox_inches="tight")
    print("saved msd_plots.pdf")
