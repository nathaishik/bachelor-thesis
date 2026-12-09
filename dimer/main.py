import argparse
import subprocess
from telert import send
from msd import msd_data
from oc import oc_data

import matplotlib.pyplot as plt
import traceback
import scienceplots

import time

parser = argparse.ArgumentParser(description="Graph Plotter")
parser.add_argument("--betas", nargs="*", default=[], help="Provide Betas to compare.")
parser.add_argument("--runids", nargs="*", default=[], help="Provide RunIDs to compare.")
parser.add_argument("--pe", type=float, default=20, help="Peclet Number")
parser.add_argument("--niter", type=int, default=1000000, help="NITER")
parser.add_argument("--nskip", type=int, default=10000, help="NSKIP")
parser.add_argument("--seed", type=int, default=69, help="SEED")
parser.add_argument("--compile", action="store_true", help="Whether to recompile the code")

    

plt.style.use(["science", "no-latex"])
fig, axs = plt.subplots(1, 2, figsize=(16, 9))

ax1 = axs[0]
ax2 = axs[1]
ax1.set_ylabel("MSD")
ax1.set_xlabel("Time Lag")
ax2.set_ylabel("Correlation")
ax2.set_xlabel("Time Lag")

fig.suptitle("MSD and Correlation Plots")

run_id_list = []
args = parser.parse_args()

# * ========== COMPILING ================

if args.compile == True:
    try:
        send("Recompiling...")
        print("Recompiling...")
        recomp = subprocess.run(["nvcc", "-O2", "-g", "-DNDEBUG", "-std=c++17", "abc_mpc.cu", "-o", "abc_mpc.out"], capture_output=True, text=True, check=True)
        if recomp.stderr:
            send("ERROR", recomp.stderr)
            print("ERROR", recomp.stderr)
        send("Compiled")
        print("Compiled")
    except Exception:
        trace = traceback.print_exc()
        with open("error.log", "a") as f:
            f.write(f"{trace}\n")
        send(f"ERROR: {trace}")
        print(f"ERROR: {trace}")
        exit(1)

if len(args.betas) != 0:
    beta_range = [float(m) for m in args.betas]
else:
    beta_range = [-4, -2, 0, 2, 4]

t = time.localtime()
if len(args.runids) == 0:
    for beta in beta_range:
        try:
            send(f"Simulation started for beta {beta}")
            print(f"Simulation started for beta {beta}")
            simulation = subprocess.run(["./abc_mpc.out", str(args.pe), str(beta), str(args.niter), str(args.nskip), str(args.seed)], capture_output=True, text=True, check=True)
            run_id = simulation.stdout.split()[0]
            if simulation.stderr:
                send("ERROR", simulation.stderr)
                print("ERROR", simulation.stderr)
            if run_id == "":
                send(f"Run ID not received for {beta}. Aborting.")
                print(f"Run ID not received for {beta}. Aborting.")
                exit(-1)
            run_id_list.append(run_id)
            send(f"Simulation complete for beta {beta}.")
            print(f"Simulation complete for beta {beta}.")
        except Exception:
            trace = traceback.print_exc()
            with open("error.log", "a") as f:
                f.write(f"{trace}\n")
            send(f"ERROR: {trace}")
            print(f"ERROR: {trace}")
            exit(2)
else:
    run_id_list = args.runids


# * ========== ANALYSING ================

send("Analysis Started")
print("Analysis Started")
for i, run_id in enumerate(run_id_list):
    filename = f"movies/movie_{run_id}.lammpstrj"
    try:
        send(f"Analysing beta {beta_range[i]}")
        print(f"Analysing beta {beta_range[i]}")
        msdTime, msdData = msd_data(filename, dt=0.01)
        ax1.plot(msdTime, msdData, label=f"{beta_range[i]}")

        corrTime, corrData = oc_data(filename, dt=0.01)
        ax2.plot(corrTime, corrData, label=f"{beta_range[i]}")
        send(f"Analysed beta {beta_range[i]}")
        print(f"Analysed beta {beta_range[i]}")
    except Exception:
        trace = traceback.print_exc()
        with open("error.log", "a") as f:
            f.write(f"{trace}\n")
        send(f"ERROR: {trace}")
        print(f"ERROR: {trace}")
        break
ax1.legend(loc="best")
ax2.legend(loc="best")
format_time = time.strftime("%Y_%m_%d_%H:%M:%S", t)
plt.savefig(f"graphs/{format_time}.pdf", bbox_inches="tight")
