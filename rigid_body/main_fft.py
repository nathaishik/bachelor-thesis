"""FFT version of main.py: same arguments, runs the simulations the same way, then hands the
analysis to check_traj.py (reads each trajectory once, FFT MSD / OC) instead of msd.py / oc.py.

Usage: python main_fft.py [--betas B...] [--runids ID... | --files F...] [--passive PULLER_ID PUSHER_ID]
                          [--pe PE] [--niter N] [--nskip N] [--seed S] [--compile] [--no-msd] [--no-oc]
Output: graphs/<start time>_fft.pdf (written by check_traj.py)
"""
import argparse
import re
import subprocess
import sys
import traceback

from telert import send

SOURCEFILE = "md_mpc"
ERRORFILE = "analysiserror.log"
ANALYSISSCRIPT = "check_traj.py"
MOVIE_RE = re.compile(r"(?:^|/)movie_([^/]+)\.lammpstrj$")


def notify(*args):
    msg = " ".join(str(arg) for arg in args)
    print(msg, flush=True)
    try:
        send(msg)
    except Exception:
        trace = traceback.format_exc()
        with open(ERRORFILE, "a") as f:
            f.write(f"\nCOULD NOT NOTIFY. ERROR: {trace}")


def err(trace):
    with open(ERRORFILE, "a") as f:
        f.write(f"{trace}\n")
    notify(f"ERROR: {trace}")


parser = argparse.ArgumentParser(description="Graph Plotter (FFT)")
parser.add_argument("--betas", nargs="*", default=[], help="Provide Betas to compare.")
filegroup = parser.add_mutually_exclusive_group()
filegroup.add_argument("--runids", nargs="*", default=[], help="Provide RunIDs to compare.")
filegroup.add_argument("--files", nargs="*", default=[],
                       help="Provide files to compare (must be named .../movie_<RUNID>.lammpstrj).")
parser.add_argument("--passive", nargs=2, metavar=("PULLER_ID", "PUSHER_ID"), default=None,
                    help="Also plot two existing passive runs (puller, then pusher).")
parser.add_argument("--pe", type=float, default=20, help="Peclet Number")
parser.add_argument("--niter", type=int, default=1000000, help="NITER")
parser.add_argument("--nskip", type=int, default=10000, help="NSKIP")
parser.add_argument("--seed", type=int, default=69, help="SEED")
parser.add_argument("--compile", action="store_true", help="Whether to recompile the code")
parser.add_argument("--msd", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--oc", action=argparse.BooleanOptionalAction, default=True)

args = parser.parse_args()

prntstr = "".join(f"{arg}: {value}\n" for arg, value in vars(args).items())
notify(f"Analysis Params (FFT)```\n{prntstr}```")

# * ========== COMPILING ================

if args.compile:
    try:
        notify("Recompiling...")
        recomp = subprocess.run(["nvcc", "-O2", "-g", "-DNDEBUG", "-std=c++17", f"{SOURCEFILE}.cu",
                                 "-o", f"{SOURCEFILE}.out"], capture_output=True, text=True, check=True)
        if recomp.stderr:
            notify("ERROR", recomp.stderr)
        notify("Compiled")
    except Exception:
        err(traceback.format_exc())
        exit(1)

if len(args.betas) != 0:
    beta_range = [float(m) for m in args.betas]
else:
    beta_range = [-4, -2, 0, 2, 4]

# * ========== SIMULATING ================

run_id_list = []
if len(args.runids) == 0 and len(args.files) == 0:
    for beta in beta_range:
        try:
            notify(f"Simulation started for beta {beta}")
            simulation = subprocess.run([f"./{SOURCEFILE}.out", str(args.pe), str(beta), str(args.niter),
                                         str(args.nskip), str(args.seed)],
                                        capture_output=True, text=True, check=True)
            out = simulation.stdout.split()
            if simulation.stderr:
                notify("ERROR", simulation.stderr)
            if not out:
                notify(f"Run ID not received for {beta}. Aborting.")
                exit(2)
            run_id_list.append(out[0])
            notify(f"Simulation complete for beta {beta}.")
        except Exception:
            err(traceback.format_exc())
            exit(3)
elif len(args.runids) == len(beta_range):
    run_id_list = list(args.runids)
elif len(args.files) == len(beta_range):
    # check_traj.py reads movies/movie_<RUNID>.lammpstrj, so recover the run IDs from the names
    for f in args.files:
        m = MOVIE_RE.search(f)
        if m is None:
            notify(f"Cannot get a run ID from {f}: check_traj.py needs movies/movie_<RUNID>.lammpstrj")
            exit(4)
        run_id_list.append(m.group(1))
else:
    notify("Beta value count does not match file/runid count")
    exit(4)

# * ========== ANALYSING ================

if not (args.msd or args.oc):
    notify("Both --no-msd and --no-oc passed. Skipping analysis.")
    exit(0)

cmd = [sys.executable, ANALYSISSCRIPT]
cmd += ["--msd" if args.msd else "--no-msd", "--oc" if args.oc else "--no-oc", "--"]
cmd += [f"{b:g}" for b in beta_range] + run_id_list
if args.passive:
    cmd += list(args.passive) + ["passive"]

notify(f"Analysis Started: {' '.join(cmd[1:])}")
try:
    # output streams straight to the terminal; check_traj.py logs its own errors to ERRORFILE
    analysis = subprocess.run(cmd)
except Exception:
    err(traceback.format_exc())
    exit(5)
if analysis.returncode != 0:
    notify(f"{ANALYSISSCRIPT} exited with code {analysis.returncode}")
    exit(5)
notify("Analysis complete")
