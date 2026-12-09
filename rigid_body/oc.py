import argparse
import numpy as np
import matplotlib.pyplot as plt
from ovito.io import import_file
import scienceplots


def oc_data(filename, dt = 0.02):
    pipeline = import_file(filename)

    steps, U = [], []

    NFRAMES = pipeline.num_frames

    for frame in range(NFRAMES):
        data = pipeline.compute(frame)
        P = data.particles
        order = np.argsort(P["Particle Identifier"][...])        # sort by id -> bead j of ABP i at row i*n_mono+j
        # one head (type 1) per ABP, so n_mono = n_atoms / n_heads
        n_heads = int(np.sum(P.particle_types[...] == 1))
        assert len(order) % n_heads == 0, "atom count not divisible by number of type-1 heads"
        n_mono = len(order) // n_heads
        pos = P.positions[...][order][:, :2].reshape(n_heads, n_mono, 2)   # (N, n_mono, 2)
        box = np.diag(data.cell[...])[:2]                        # orthogonal box (Lx, Ly)

        # bead displacements from the head, wrapped by minimum image (bond length << L/2)
        d = pos - pos[:, :1, :]
        d -= box * np.round(d / box)
        # head - COM = -(mean displacement of beads from head)
        v = -d.mean(axis=1)
        U.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        steps.append(data.attributes["Timestep"])
        
    u = np.array(U)                                              # (T, N, 2)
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

    # C(m) = < u(t0) . u(t0+m) >, averaged over all t0 and all particles
    C = np.array([(u[m:] * u[:T - m]).sum(axis=-1).mean() for m in range(T)])

    return tau, C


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

    # np.savetxt(f"orient_corr_{args.run_id}.dat", np.column_stack([tau, C]), header="tau C")
    plt.style.use(["science", "no-latex"])
    plt.plot(tau, corr)
    plt.xlabel(r"$\log\tau$")
    plt.ylabel(r"$\log\langle \mathbf{u}(0)\cdot\mathbf{u}(\tau)\rangle$")
    plt.grid(True)
    plt.title(f"Orientation Corr for Run ID {filename}")
    plt.savefig("orient_corr.pdf")
    print("success")
    
