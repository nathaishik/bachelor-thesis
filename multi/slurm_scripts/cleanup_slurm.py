"""Merge per-run logs into run.log and remove them.

Usage: python cleanup_slurm.py <run_id> [<run_id> ...]

For each run id, appends slurm_output/runlogs/run_<run_id>.log to <sim folder>/run.log.
Once every log has been appended, the processed files are deleted.
"""
import sys
from pathlib import Path

# Per-run logs are slurm housekeeping (slurm_output/runlogs); the merged run.log stays in the sim folder
BASE_DIR = Path(__file__).resolve().parent.parent
RUNLOG_DIR = BASE_DIR / "slurm_output" / "runlogs"
MAIN_LOG = BASE_DIR / "run.log"


def main(run_ids):
    if not run_ids:
        print(f"Usage: python {Path(__file__).name} <run_id> [<run_id> ...]")
        sys.exit(1)

    processed = []
    with open(MAIN_LOG, "a") as out:
        for run_id in run_ids:
            log_file = RUNLOG_DIR / f"run_{run_id}.log"
            if not log_file.is_file():
                print(f"Warning: {log_file} not found, skipping")
                continue
            content = log_file.read_text()
            out.write(content)
            if content and not content.endswith("\n"):
                out.write("\n")
            processed.append(log_file)

    for log_file in processed:
        log_file.unlink()

    print(f"Appended and removed {len(processed)} of {len(run_ids)} run logs")


if __name__ == "__main__":
    main(sys.argv[1:])
