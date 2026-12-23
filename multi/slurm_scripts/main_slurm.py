import argparse
import random
import string
import subprocess
from pathlib import Path

# Every job runs with its sim folder (the parent of slurm_scripts/, e.g. rigid_body/ or multi/) as its working directory, so the binary and the simulation
# outputs (movies/, thermo/, flow/, run.log, graphs/) land where the local scripts put them.
# Housekeeping files (job logs, per-run logs, error log) go to slurm_output/.
SCRIPT_DIR = Path(__file__).resolve().parent
SIM_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = SIM_DIR / "slurm_output"
JOBS_DIR = OUTPUT_DIR / "jobs"

COMPILEJOB = str(SCRIPT_DIR / "compile.sh")
SIMULJOB = str(SCRIPT_DIR / "simulation.sh")
ANALYSISJOB = str(SCRIPT_DIR / "analysis.sh")
CLEANUPJOB = str(SCRIPT_DIR / "cleanup.sh")
ERRORFILE = OUTPUT_DIR / "analysiserror.log"
SOURCEFILE = "md_mpc"

# Slurm does not create the --output directory itself
JOBS_DIR.mkdir(parents=True, exist_ok=True)


def sbatch(*args, **kwargs):
    """sbatch with the sim folder as the job's working directory."""
    return subprocess.run(["sbatch", f"--chdir={SIM_DIR}", *args],
                          capture_output=True, text=True, check=True, **kwargs)


def notify(*args):
    msg = " ".join(str(arg) for arg in args)
    print(msg, flush=True)

def err(trace):
    with open(ERRORFILE, "a") as f:
        f.write(f"{trace}\n")
    notify(f"ERROR: {trace}")

parser = argparse.ArgumentParser(prog="Simulate the system and Analyse them")
parser.add_argument("--betas", nargs="*", type=float, default=[],
                    help="Beta pairs: beta1 beta2 [beta1 beta2 ...] (must be an even count).")
parser.add_argument("--pp_frac", nargs="*", type=float, default=[0.5],
                    help="Fractions of beta1 swimmers, in [0, 1]; each beta pair runs once per value (default: 0.5).")
parser.add_argument("--pe", type=float, default=20, help="Peclet Number")
parser.add_argument("--niter", type=int, default=1000000, help="NITER")
parser.add_argument("--nskip", type=int, default=10000, help="NSKIP")
parser.add_argument("--seed", type=int, default=69, help="SEED")
parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="Whether to (re)compile the code")
parser.add_argument("--passive", action="store_true", help="Test against passive")

args = parser.parse_args()
prntstr = "".join(f"{arg}: {value}\n" for arg, value in vars(args).items())
notify(f"SLURM START. PARAMS\n{prntstr}")

CHARSET = string.digits + string.ascii_uppercase + string.ascii_lowercase

def short_id(template: str) -> str:
    return "".join(random.choice(CHARSET) if c == "X" else c for c in template)

if len(args.betas) % 2 != 0:
    notify(f"--betas needs beta1 beta2 pairs (an even count), got {len(args.betas)}: {args.betas}")
    exit(1)
if len(args.pp_frac) == 0 or any(not 0 <= f <= 1 for f in args.pp_frac):
    notify(f"--pp_frac needs at least one value, all in [0, 1], got {args.pp_frac}")
    exit(1)

beta_pairs = list(zip(args.betas[0::2], args.betas[1::2]))
# one simulation per (beta pair, pp_frac): pair by pair, pp_frac fastest
sim_list = [(b1, b2, f) for b1, b2 in beta_pairs for f in args.pp_frac]
if not sim_list and not args.passive:
    notify("No beta pairs given and --passive not set. Nothing to run.")
    exit(1)
notify(f"{len(beta_pairs)} beta pairs x {len(args.pp_frac)} pp_frac = {len(sim_list)} simulations")

NS = len(sim_list) + (2 if args.passive else 0)
run_id_list = [short_id("XXXXXX") for _ in range(NS)]
job_id_list = []


def submit(run_id, pe, b1, b2, f):
    """Submit one simulation: <binary> PE BETA1 BETA2 NITER NSKIP SEED PP_FRAC RUN_ID."""
    comp = sbatch(f"--output={JOBS_DIR}/job_{run_id}.out", "--parsable", f"--job-name=SIMULATIONJOB{run_id}",
                  SIMULJOB, f"./{SOURCEFILE}.out", f"{pe:g}", f"{b1:g}", f"{b2:g}", str(args.niter),
                  str(args.nskip), str(args.seed), f"{f:g}", run_id)
    job_id_list.append(comp.stdout.split()[0].split(";")[0])

if args.compile:
    sbatch("--wait", f"--output={JOBS_DIR}/job_compilation_%j.out", COMPILEJOB, SOURCEFILE)
    notify("Compiled")

for run_id, (b1, b2, f) in zip(run_id_list, sim_list):
    submit(run_id, args.pe, b1, b2, f)
    notify(f"Submitted {run_id}: beta1 {b1:g}, beta2 {b2:g}, pp_frac {f:g}")

notify("Submitted simulations for all beta pairs and pp_frac values")

if args.passive:
    # Pe = 0: all swimmers are one species (pp_frac 1), puller (beta 1) then pusher (beta -1)
    submit(run_id_list[-2], 0, 1, 1, 1)
    submit(run_id_list[-1], 0, -1, -1, 1)
    notify("Submitted simulations for passive")

AFTEROK = ":".join(job_id_list)
# labels BETA1,BETA2,PP_FRAC for plotting.py; "--" so labels starting with '-' are not read as options
ARGLIST = ["--", *(f"{b1:g},{b2:g},{f:g}" for b1, b2, f in sim_list), *run_id_list]
if args.passive:
    ARGLIST.append("passive")

sbatch(f"--dependency=afterok:{AFTEROK}", "--kill-on-invalid-dep=yes", f"--output={JOBS_DIR}/job_analysis_%j.out", ANALYSISJOB, *ARGLIST)
notify("Submitted analysis job")
sbatch(f"--dependency=afterok:{AFTEROK}", "--kill-on-invalid-dep=yes", f"--output={JOBS_DIR}/job_cleanup_%j.out", CLEANUPJOB, *run_id_list)
notify("Submitted cleanup job")
