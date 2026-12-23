"""Run the simulations, then hand the analysis to plotting.py
(reads each trajectory once: FFT MSD / OC page, g(r) page, flow field page).
Every run gives one curve per plot over all swimmers; with --pp_frac, plotting.py also adds pages
per species (type 1 = beta1, type 2 = beta2): MSD / OC, g(r), cross g12(r) and D vs pp_frac.

Usage: python analysis/main.py --dir SIMDIR [--source md_mpc] [--betas B...] [--pp_frac F...]
                          [--runids ID... | --files F...] [--passive PULLER_ID PUSHER_ID]
                          [--pe PE] [--niter N] [--nskip N] [--seed S] [--compile] [--no-msd] [--no-oc] [--no-flow] [--no-rdf] [--rdf-dr DR]
Without --pp_frac (single species, e.g. rigid_body): one run per beta (any count), and the
binary is called as <source>.out PE BETA NITER NSKIP SEED.
With --pp_frac (two species, e.g. multi): --betas is read in pairs (beta1 beta2, so an even count)
and every pair runs once per --pp_frac value, i.e. (len(betas)/2) * len(pp_frac) runs, ordered
pair by pair, pp_frac fastest; the binary is called as <source>.out PE BETA1 BETA2 NITER NSKIP SEED PP_FRAC.
SIMDIR is the simulation folder (e.g. rigid_body or multi). The binary is SIMDIR/<source>.out and
writes its outputs into SIMDIR; the graph goes to SIMDIR/graphs/<start time>_fft.pdf (via plotting.py).
"""
import argparse
import re
import subprocess
import sys
import traceback
from pathlib import Path

from telert import send

ERRORFILE = "analysiserror.log"   # moved into SIMDIR once --dir is parsed
ANALYSISSCRIPT = str(Path(__file__).resolve().parent / "plotting.py")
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
parser.add_argument("--dir", required=True, help="Simulation folder holding the .cu file (e.g. rigid_body, multi)")
parser.add_argument("--source", default="md_mpc", help="Source name without .cu (default: md_mpc)")
parser.add_argument("--betas", nargs="*", type=float, default=None,
                    help="Betas to compare; with --pp_frac, beta1 beta2 pairs (even count). "
                         "Default: -4 -2 0 2 4, or -2 2 with --pp_frac.")
parser.add_argument("--pp_frac", nargs="+", type=float, default=None,
                    help="Two-species runs: fractions of beta1 swimmers, in [0, 1]; each beta pair runs once per value.")
filegroup = parser.add_mutually_exclusive_group()
filegroup.add_argument("--runids", nargs="*", default=[], help="Provide RunIDs to compare.")
filegroup.add_argument("--files", nargs="*", default=[],
                       help="Provide files to compare (must be named .../movie_<RUNID>.lammpstrj).")
parser.add_argument("--passive", nargs=2, metavar=("PULLER_ID", "PUSHER_ID"), default=None,
                    help="Also plot two existing passive runs (puller, then pusher).")
parser.add_argument("--pe", type=float, default=20, help="Peclet Number")
parser.add_argument("--niter", type=int, default=100000, help="NITER")
parser.add_argument("--nskip", type=int, default=0, help="NSKIP")
parser.add_argument("--seed", type=int, default=69, help="SEED")
parser.add_argument("--compile", action="store_true", help="Whether to recompile the code")
parser.add_argument("--msd", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--oc", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--flow", action=argparse.BooleanOptionalAction, default=True,
                    help="add a page with the flow fields of the runs that have flow files")
parser.add_argument("--rdf", action=argparse.BooleanOptionalAction, default=True,
                    help="add a page (after flow) with the radial distribution function g(r)")
parser.add_argument("--rdf-dr", type=float, default=0.5, help="g(r) bin width (default 0.5)")

args = parser.parse_args()

SIM_DIR = Path(args.dir).resolve()
SOURCE = SIM_DIR / args.source
ERRORFILE = str(SIM_DIR / "analysiserror.log")
if not SOURCE.with_suffix(".cu").is_file():
    print(f"{SOURCE.with_suffix('.cu')} not found", flush=True)
    exit(1)

prntstr = "".join(f"{arg}: {value}\n" for arg, value in vars(args).items())
notify(f"Analysis Params (FFT)```\n{prntstr}```")

# * ========== COMPILING ================

if args.compile:
    try:
        notify("Recompiling...")
        recomp = subprocess.run(["nvcc", "-O2", "-g", "-DNDEBUG", "-std=c++17", f"{SOURCE}.cu",
                                 "-o", f"{SOURCE}.out"], capture_output=True, text=True, check=True)
        if recomp.stderr:
            notify("ERROR", recomp.stderr)
        notify("Compiled")
    except Exception:
        err(traceback.format_exc())
        exit(1)

two_species = args.pp_frac is not None
if two_species:
    betas = args.betas if args.betas else [-2, 2]
    if len(betas) % 2 != 0:
        notify(f"With --pp_frac, --betas needs beta1 beta2 pairs (an even count), got {len(betas)}: {betas}")
        exit(4)
    if any(not 0 <= f <= 1 for f in args.pp_frac):
        notify(f"--pp_frac values must be in [0, 1], got {args.pp_frac}")
        exit(4)
    beta_pairs = list(zip(betas[0::2], betas[1::2]))
    # one run per (beta pair, pp_frac): pair by pair, pp_frac fastest
    # each entry: (binary args between PE and NITER, args after SEED, log tag, plotting.py label)
    sim_list = [([f"{b1:g}", f"{b2:g}"], [f"{f:g}"],
                 f"beta1 {b1:g}, beta2 {b2:g}, pp_frac {f:g}", f"{b1:g},{b2:g},{f:g}")
                for b1, b2 in beta_pairs for f in args.pp_frac]
    notify(f"{len(beta_pairs)} beta pairs x {len(args.pp_frac)} pp_frac = {len(sim_list)} simulations")
else:
    betas = args.betas if args.betas else [-4, -2, 0, 2, 4]
    sim_list = [([f"{b:g}"], [], f"beta {b:g}", f"{b:g}") for b in betas]
labels = [label for *_, label in sim_list]

# * ========== SIMULATING ================

run_id_list = []
if len(args.runids) == 0 and len(args.files) == 0:
    for beta_args, extra_args, tag, _ in sim_list:
        try:
            notify(f"Simulation started for {tag}")
            simulation = subprocess.run([f"{SOURCE}.out", str(args.pe), *beta_args, str(args.niter),
                                         str(args.nskip), str(args.seed), *extra_args],
                                        capture_output=True, text=True, check=True)
            out = simulation.stdout.split()
            if simulation.stderr:
                notify("ERROR", simulation.stderr)
            if not out:
                notify(f"Run ID not received for {tag}. Aborting.")
                exit(2)
            run_id_list.append(out[0])
            notify(f"Simulation complete for {tag}.")
        except Exception:
            err(traceback.format_exc())
            exit(3)
elif len(args.runids) == len(sim_list):
    run_id_list = list(args.runids)
elif len(args.files) == len(sim_list):
    # plotting.py reads movies/movie_<RUNID>.lammpstrj, so recover the run IDs from the names
    for f in args.files:
        m = MOVIE_RE.search(f)
        if m is None:
            notify(f"Cannot get a run ID from {f}: plotting.py needs movies/movie_<RUNID>.lammpstrj")
            exit(4)
        run_id_list.append(m.group(1))
else:
    notify(f"Need one run ID / file per {'(beta pair, pp_frac)' if two_species else 'beta'} = {len(sim_list)}, "
           f"got {len(args.runids) or len(args.files)}")
    exit(4)

# * ========== ANALYSING ================

if not (args.msd or args.oc or args.flow or args.rdf):
    notify("--no-msd, --no-oc, --no-flow and --no-rdf all passed. Skipping analysis.")
    exit(0)

cmd = [sys.executable, ANALYSISSCRIPT, "--dir", str(SIM_DIR)]
cmd += ["--msd" if args.msd else "--no-msd", "--oc" if args.oc else "--no-oc"]
cmd += ["--flow" if args.flow else "--no-flow"]
cmd += ["--rdf" if args.rdf else "--no-rdf", "--rdf-dr", f"{args.rdf_dr:g}", "--"]
cmd += labels + run_id_list
if args.passive:
    cmd += list(args.passive) + ["passive"]

notify(f"Analysis Started: {' '.join(cmd[1:])}")
try:
    # output streams straight to the terminal; plotting.py logs its own errors to ERRORFILE
    analysis = subprocess.run(cmd)
except Exception:
    err(traceback.format_exc())
    exit(5)
if analysis.returncode != 0:
    notify(f"{ANALYSISSCRIPT} exited with code {analysis.returncode}")
    exit(5)
notify("Analysis complete")
