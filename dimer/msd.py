from ovito.io import import_file
from ovito.modifiers import UnwrapTrajectoriesModifier
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse

import scienceplots

# def msd_data(filename, dt = 0.02):
#     pipeline = import_file(filename)

#     unwrap_mod = UnwrapTrajectoriesModifier()
#     pipeline.modifiers.append(unwrap_mod)

#     steps, U = [], []

#     NFRAMES = pipeline.num_frames

#     for frame in range(NFRAMES):
#         data = pipeline.compute(frame)
#         p = data.particles
#         # order = np.argsort(p["Particle Identifier"][...])
#         # n_heads = int(np.sum(p.particle_types[...] == 1))
#         # assert len(order) % n_heads == 0, "atom count not divisible by number of type-1 heads"
#         # n_mono = len(order) // n_heads
#         # pos = p.positions[...][order][:, :2].reshape(n_heads, n_mono, 2)
        
#         # # calculation of the mean position
#         # m = pos.mean(axis=1)
#         U.append(p.positions[...][np.argsort(p.identifiers[...])])
#         steps.append(data.attributes["Timestep"])
        
#     u = np.array(U)                                              # (T, N, 2)
#     steps = np.array(steps)
#     T, N = u.shape[:2]

#     dstep = np.diff(steps)
#     good = np.where(dstep != dstep[-1])[0]
#     start = good[-1] + 1 if len(good) else 0
#     u, steps = u[start:], steps[start:]
#     T = len(steps)
#     dstep = np.diff(steps)

#     assert np.all(dstep == dstep[0]), f"non-uniform output spacing: {np.unique(dstep)}"
#     tau = np.arange(T) * dstep[0] * dt

#     msd = np.empty(len(tau))

#     for m in range(T):
#         d = u[m:] -  u[:T - m]
#         msd[m] = np.mean(np.sum(d**2, axis=-1)) 

#     return tau, msd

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
        n_mono = len(order) // n_heads
        pos = p.positions[...][order][:, :2].reshape(n_heads, n_mono, 2)
        
        # calculation of the mean position
        m = pos.mean(axis=1)
        U.append(m)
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

    msd = np.empty(len(tau))

    for m in range(T):
        d = u[m:] -  u[:T - m]
        msd[m] = np.mean(np.sum(d**2, axis=-1)) 

    return tau, msd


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

    plt.style.use(["science", "no-latex"])
    # skip lag 0 (MSD = 0 there, which can't go on a log axis)
    plt.loglog(lags[1:], msd[1:])
    plt.xlabel("Time"); plt.ylabel("MSD")
    plt.minorticks_on()
    plt.grid(True)
    plt.title(f"MSD for Run ID {filename}")
    plt.savefig("msd_plots.pdf")
    print("success")
