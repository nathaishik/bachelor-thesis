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
parser.add_argument("--betas", nargs="*", default=[], help="Provide Betas to compare.")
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

run_id_list = []
job_id_list = []
betas = args.betas

NS = len(betas)

if args.passive:
    NS += 2

for i in range(NS):
    run_id_list.append(short_id("XXXXXX"))

if args.compile:
    sbatch("--wait", f"--output={JOBS_DIR}/job_compilation_%j.out", COMPILEJOB, SOURCEFILE)
    notify("Compiled")

for i in range(len(betas)):
    comp = sbatch(f"--output={JOBS_DIR}/job_{run_id_list[i]}.out", "--parsable", f"--job-name=SIMULATIONJOB{run_id_list[i]}", SIMULJOB, f"./{SOURCEFILE}.out", str(args.pe), str(betas[i]), str(args.niter), str(args.nskip), str(args.seed), run_id_list[i])
    job_id_list.append(str(comp.stdout.split()[0]))

notify("Submitted simulations for all betas")

if args.passive:
    comp_pull = sbatch(f"--output={JOBS_DIR}/job_{run_id_list[-2]}.out", "--parsable", f"--job-name=SIMULATIONJOB{run_id_list[-2]}", SIMULJOB, f"./{SOURCEFILE}.out", "0", "1", str(args.niter), str(args.nskip), str(args.seed), run_id_list[-2])
    comp_push = sbatch(f"--output={JOBS_DIR}/job_{run_id_list[-1]}.out", "--parsable", f"--job-name=SIMULATIONJOB{run_id_list[-1]}", SIMULJOB, f"./{SOURCEFILE}.out", "0", "-1", str(args.niter), str(args.nskip), str(args.seed), run_id_list[-1])
    job_id_list.append(str(comp_pull.stdout.split()[0]))
    job_id_list.append(str(comp_push.stdout.split()[0]))
    notify("Submitted simulations for passive")

AFTEROK = ":".join(id for id in job_id_list)
ARGLIST = [*map(str, betas), *run_id_list]
if args.passive:
    ARGLIST.append("passive")

sbatch(f"--dependency=afterok:{AFTEROK}", "--kill-on-invalid-dep=yes", f"--output={JOBS_DIR}/job_analysis_%j.out", ANALYSISJOB, *ARGLIST)
notify("Submitted analysis job")
sbatch(f"--dependency=afterok:{AFTEROK}", "--kill-on-invalid-dep=yes", f"--output={JOBS_DIR}/job_cleanup_%j.out", CLEANUPJOB, *run_id_list)
notify("Submitted cleanup job")
