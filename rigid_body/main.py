import argparse
import subprocess
from telert import send
from msd import msd_data
from oc import oc_data
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import traceback
import scienceplots

from pathlib import Path

import time

SOURCEFILE = "md_mpc"
ERRORFILE = "analysiserror.log"

def notify(*args):
    msg = " ".join(str(arg) for arg in args)
    try:
        send(msg)
        print(msg)
    except Exception:
        trace = traceback.format_exc()
        with open(ERRORFILE, "a") as f:
            f.write(f"\nCOULD NOT NOTIFY. ERROR: {trace}")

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
        with open("error.log", "a") as f:
            f.write(f"{trace}\n")
        notify(f"ERROR: {trace}")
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
            with open("error.log", "a") as f:
                f.write(f"{trace}\n")
            notify(f"ERROR: {trace}")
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

plt.style.use(["science", "no-latex"])
msdplot: Axes | None = None
ocplot: Axes | None = None
if args.msd and args.oc:
    fig, axs = plt.subplots(1, 2, figsize=(16, 9))
    msdplot = axs[0]
    ocplot = axs[1]
    fig.suptitle("MSD and Correlation Log-Log Plots")
elif args.msd:
    fig, msdplot = plt.subplots(figsize=(16, 9))
    fig.suptitle("MSD Log-Log Plot")
else:
    fig, ocplot = plt.subplots(figsize=(16, 9))
    fig.suptitle("Orientation Correlation Log-Log Plot")

if msdplot is not None:
    msdplot.set_ylabel("Log MSD")
    msdplot.set_xlabel("Log Time Lag")
if ocplot is not None:
    ocplot.set_ylabel("Log Orientation Correlation")
    ocplot.set_xlabel("Log Time Lag")

notify("Analysis Started")
if DATA_MODE == 1:
    for run_id in run_id_list:
        files.append(f"movies/movie_{run_id}.lammpstrj")

for i, filename in enumerate(files):
    # filename = f"movies/movie_{run_id}.lammpstrj"
    try:
        notify(f"Analysing beta {beta_range[i]}")
        if msdplot is not None:
            msdTime, msdData = msd_data(filename, dt=0.01)
            msdplot.loglog(msdTime, msdData, label=f"{beta_range[i]}")
        if ocplot is not None:
            corrTime, corrData = oc_data(filename, dt=0.01)
            ocplot.plot(corrTime, corrData, label=f"{beta_range[i]}")

        notify(f"Analysed beta {beta_range[i]}")
    except Exception:
        trace = traceback.format_exc()
        with open("error.log", "a") as f:
            f.write(f"{trace}\n")
        notify(f"ERROR: {trace}")
        break
if msdplot is not None:
    msdplot.grid(True)
    msdplot.legend(loc="best")
if ocplot is not None:
    ocplot.grid(True)
    ocplot.legend(loc="best")
format_time = time.strftime("%Y_%m_%d_%H:%M:%S", t)

# Creates 'my_folder/sub_folder' if it doesn't exist
Path("graphs").mkdir(parents=True, exist_ok=True)
plt.savefig(f"graphs/{format_time}.pdf", bbox_inches="tight")
