from ovito.io import import_file
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

import scienceplots


def oc_data(filename, dt = 0.01):
    pipeline = import_file(filename)

    steps, U = [], []

    NFRAMES = pipeline.num_frames

    for frame in range(NFRAMES):
        data = pipeline.compute(frame)
        p = data.particles
        order = np.argsort(p["Particle Identifier"][...])        # sort by id -> bead j of ABP i at row i*n_mono+j
        # one head (type 1) per ABP, so n_mono = n_atoms / n_heads
        # n_heads = int(np.sum(p.particle_types[...] == 1))
        # assert len(order) % n_heads == 0, "atom count not divisible by number of type-1 "
        # n_mono = len(order) // n_heads
        e = p["Dipole Orientation"][...][order][:, :2]   # (N, n_mono, 2)
        # box = np.diag(data.cell[...])[:2]                        # orthogonal box (Lx, Ly)

        # bead displacements from the head, wrapped by minimum image (bond length << L/2)
        # d = pos - pos[:, :1, :]
        # d -= box * np.round(d / box)
        # head - COM = -(mean displacement of beads from head)
        # v = -d.mean(axis=1)
        U.append(e / np.linalg.norm(e, axis=1, keepdims=True))
        steps.append(data.attributes["Timestep"])
        
    u = np.array(U)                                              # (T, N, 2)
    steps = np.array(steps)
    T, N = u.shape[:2]

    dstep = np.diff(steps)
    bad = np.where(dstep != dstep[-1])[0]
    start = bad[-1] + 1 if len(bad) else 0
    u, steps = u[start:], steps[start:]
    T = len(steps)
    dstep = np.diff(steps)

    assert np.all(dstep == dstep[0]), f"non-uniform output spacing: {np.unique(dstep)}"
    tau = np.arange(T) * dstep[0] * dt

    # C(m) = < u(t0) . u(t0+m) >, averaged over all t0 and all particles
    C = np.array([(u[m:] * u[:T - m]).sum(axis=-1).mean() for m in range(T)])

    return tau, C

def oc_fit(tau, oc, cmin=0.05, bindec=5):

    oc = np.asarray(oc)
    tau = np.asarray(tau)

    below = np.where(oc <= cmin)[0]
    stopidx = below[0] if len(below) else len(tau)

    keep = (tau > 0) & (oc < 1)
    keep[stopidx:] = False
    t, c = tau[keep], oc[keep]
    assert len(t) >= 2, "not enough points with 0 < C < 1 to fit"

    decs = np.log10(t.max() / t.min())
    edges = np.geomspace(t.min(), t.max(), max(int(np.ceil(decs * bindec)), 1) + 1)
    idx = np.digitize(t, edges)

    y = np.log(-np.log(c))
    counts = np.bincount(idx)
    nonempty = counts > 0
    ybin = np.bincount(idx, weights=y)[nonempty] / counts[nonempty]
    xbin = np.bincount(idx, weights=np.log(t))[nonempty] / counts[nonempty]

    beta, intercept = np.polyfit(xbin, ybin, 1)
    tau_r = np.exp(-intercept / beta)

    return beta, tau_r, stopidx


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orientation correlation of ABPs from a LAMMPS trajectory")
    inputgroup = parser.add_mutually_exclusive_group(required=True)
    inputgroup.add_argument("--run_id", help="Provide Run ID")
    inputgroup.add_argument("--filename", help="Provide filename")
    parser.add_argument("--dt", type=float, default=0.01, help="time per step")
    args = parser.parse_args()

    if args.filename:
        filename = args.filename
    else:
        filename = f"movies/movie_{args.run_id}.lammpstrj"

    tau, corr = oc_data(filename, dt=args.dt)
    beta, tau_r, stopidx = oc_fit(tau, corr)
    print(f"beta = {beta:.4f}, tau_r = {tau_r:.4g}  (fit range tau < {tau[stopidx - 1]:.4g})")

    # np.savetxt(f"orient_corr_{args.run_id}.dat", np.column_stack([tau, C]), header="tau C")
    plt.style.use(["science", "no-latex"])
    fig, axs = plt.subplots(2, 1, figsize=(6, 8))
    ax1: Axes = axs[0]
    ax2: Axes = axs[1]
    fig.suptitle(f"OC for {filename}")
    ax1.plot(tau[1:], corr[1:], label=f"{filename}")
    ax1.set_xlabel("Time"); ax1.set_ylabel("OC")

    # C = exp(-(tau/tau_r)^beta)
    t_fit = tau[1:stopidx]
    ax2.plot(t_fit, corr[1:stopidx], "--", label="OC data")
    ax2.plot(t_fit, np.exp(-(t_fit / tau_r) ** beta),
             label=rf"$\exp[-(\tau/\tau_r)^\beta]$, $\beta$={beta:.3f}, $\tau_r$={tau_r:.3g}")
    ax2.set_xlabel("Time"); ax2.set_ylabel("OC Fit")
    ax2.legend()
    ax1.minorticks_on()
    ax1.grid(True)
    ax2.minorticks_on()
    ax2.grid(True)
    fig.savefig("orient_corr.pdf", bbox_inches="tight")
    print("saved orient_corr.pdf")
    
