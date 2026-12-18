import argparse
import random
import string
import subprocess
from pathlib import Path

COMPILEJOB = "compile.sh"
SIMULJOB = "simulation.sh"
ERRORFILE = "analysiserror.log"
SOURCEFILE = "md_mpc"
ANALYSISJOB = "analysis.sh"
CLEANUPJOB = "cleanup.sh"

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
    comp = subprocess.run(["sbatch", "--wait", COMPILEJOB, SOURCEFILE], capture_output=True, text=True, check=True)
    notify("Compiled")

# Slurm does not create the --output directory itself
Path("jobs").mkdir(exist_ok=True)

for i in range(len(betas)):
    comp = subprocess.run(["sbatch", f"--output=jobs/job_{run_id_list[i]}.out", "--parsable", f"--job-name=SIMULATIONJOB{run_id_list[i]}", SIMULJOB, f"./{SOURCEFILE}.out", str(args.pe), str(betas[i]), str(args.niter), str(args.nskip), str(args.seed), run_id_list[i]], capture_output=True, text=True, check=True)
    job_id_list.append(str(comp.stdout.split()[0]))

notify("Submitted simulations for all betas")

if args.passive:
    comp_pull = subprocess.run(["sbatch", f"--output=jobs/job_{run_id_list[-2]}.out", "--parsable", f"--job-name=SIMULATIONJOB{run_id_list[-2]}", SIMULJOB, f"./{SOURCEFILE}.out", "0", "1", str(args.niter), str(args.nskip), str(args.seed), run_id_list[-2]], capture_output=True, text=True, check=True)
    comp_push = subprocess.run(["sbatch", f"--output=jobs/job_{run_id_list[-1]}.out", "--parsable", f"--job-name=SIMULATIONJOB{run_id_list[-1]}", SIMULJOB, f"./{SOURCEFILE}.out", "0", "-1", str(args.niter), str(args.nskip), str(args.seed), run_id_list[-1]], capture_output=True, text=True, check=True)
    job_id_list.append(str(comp_pull.stdout.split()[0]))
    job_id_list.append(str(comp_push.stdout.split()[0]))
    notify("Submitted simulations for passive")

AFTEROK = ":".join(id for id in job_id_list)
ARGLIST = [*map(str, betas), *run_id_list]
if args.passive:
    ARGLIST.append("passive")

subprocess.run(["sbatch", f"--dependency=afterok:{AFTEROK}", "--kill-on-invalid-dep=yes", ANALYSISJOB, *ARGLIST])
notify("Submitted cleanup job")
subprocess.run(["sbatch", f"--dependency=afterok:{AFTEROK}", "--kill-on-invalid-dep=yes", CLEANUPJOB, *run_id_list])
notify("Submitted analysis job")
    
    
