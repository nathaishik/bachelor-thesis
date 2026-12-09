import os

# One thread per worker process. This stops the CPU from being oversubscribed.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import subprocess
import time
import traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  (registers the "science" style)

from telert import send
from msd import msd_data
from oc import corr_data


def notify(msg):
    print(msg, flush=True)
    try:
        send(msg)
    except Exception:
        pass  # A notification failure must not stop the run.


def log_error(msg):
    with open("error.log", "a") as f:
        f.write(f"{msg}\n")
    notify(f"ERROR: {msg}")


# ---- Worker functions (run in separate processes) ----------------------
def msd_task(run_id):
    return msd_data(run_id, dt=0.01)


def corr_task(run_id):
    return corr_data(run_id, dt=0.01)


# ---- GPU simulation (runs in the main process, as a subprocess) --------
def run_simulation(args, beta):
    sim = subprocess.run(
        ["./abc_mpc.out", str(args.pe), str(beta), str(args.niter),
         str(args.nskip), str(args.seed)],
        capture_output=True, text=True, check=True,
    )
    if sim.stderr:
        notify(f"Simulation stderr (beta {beta}): {sim.stderr}")
    out = sim.stdout.split()
    if not out:
        raise RuntimeError(f"Run ID not received for beta {beta}")
    return out[0]


def recompile():
    notify("Recompiling...")
    r = subprocess.run(
        ["nvcc", "-O2", "-g", "-DNDEBUG", "-std=c++17", "abc_mpc.cu", "-o", "abc_mpc.out"],
        capture_output=True, text=True, check=True,
    )
    if r.stderr:
        notify(f"Compiler messages: {r.stderr}")
    notify("Compiled")


def main():
    parser = argparse.ArgumentParser(description="Graph Plotter (parallel)")
    parser.add_argument("--betas", nargs="*", default=[], help="Provide Betas to compare.")
    parser.add_argument("--runids", nargs="*", default=[], help="Provide RunIDs to compare.")
    parser.add_argument("--pe", type=float, default=20, help="Peclet Number")
    parser.add_argument("--niter", type=int, default=1000000, help="NITER")
    parser.add_argument("--nskip", type=int, default=10000, help="NSKIP")
    parser.add_argument("--seed", type=int, default=69, help="SEED")
    parser.add_argument("--recompile", action="store_true", help="Whether to recompile the code")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="Number of analysis processes (default: all cores)")
    args = parser.parse_args()

    start_time = time.localtime()

    if args.recompile:
        try:
            recompile()
        except Exception:
            log_error(traceback.format_exc())
            raise SystemExit(1)

    beta_range = [float(b) for b in args.betas] if args.betas else [-4, -2, 0, 2, 4]

    # Labels for the plot, in the same order as the runs.
    if args.runids:
        run_ids = list(args.runids)
        labels = [str(b) for b in beta_range] if len(beta_range) == len(run_ids) else run_ids
    else:
        run_ids, labels = [], []

    # "spawn" is safe with CUDA programs and with matplotlib.
    ctx = mp.get_context("spawn")
    results = {}  # (index, "msd" | "corr") -> (time, data)
    futures = {}  # future -> (index, kind)

    def submit_analysis(pool, idx, run_id):
        # MSD and correlation are independent, so they run as two tasks.
        futures[pool.submit(msd_task, run_id)] = (idx, "msd")
        futures[pool.submit(corr_task, run_id)] = (idx, "corr")

    with ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=ctx) as pool:
        try:
            if args.runids:
                # No simulation needed: use all cores for analysis at once.
                notify("Analysis Started")
                for i, rid in enumerate(run_ids):
                    submit_analysis(pool, i, rid)
            else:
                # The GPU simulates one beta at a time.
                # The CPU analyses each finished run while the next one runs.
                for i, beta in enumerate(beta_range):
                    notify(f"Simulation started for beta {beta}")
                    rid = run_simulation(args, beta)
                    run_ids.append(rid)
                    labels.append(str(beta))
                    notify(f"Simulation complete for beta {beta}. Analysis queued.")
                    submit_analysis(pool, i, rid)

            # Collect the results as they finish.
            for fut in as_completed(futures):
                idx, kind = futures[fut]
                results[(idx, kind)] = fut.result()  # Raises if the worker failed.
                notify(f"Analysed {kind} for beta {labels[idx]}")

        except Exception:
            log_error(traceback.format_exc())
            pool.shutdown(wait=False, cancel_futures=True)
            raise SystemExit(2)

    # ---- Plot (main process only) --------------------------------------
    plt.style.use(["science", "no-latex"])
    fig, axs = plt.subplots(1, 2, figsize=(16, 9))
    ax1, ax2 = axs
    ax1.set_ylabel("MSD")
    ax1.set_xlabel("Time Lag")
    ax2.set_ylabel("Correlation")
    ax2.set_xlabel("Time Lag")
    fig.suptitle("MSD and Correlation Plots")

    for i, label in enumerate(labels):
        t_msd, d_msd = results[(i, "msd")]
        t_corr, d_corr = results[(i, "corr")]
        ax1.plot(t_msd, d_msd, label=label)
        ax2.plot(t_corr, d_corr, label=label)

    ax1.legend(loc="best")
    ax2.legend(loc="best")

    os.makedirs("graphs", exist_ok=True)
    stamp = time.strftime("%Y_%m_%d_%H:%M:%S", start_time)
    plt.savefig(f"graphs/{stamp}.pdf", bbox_inches="tight")
    notify(f"Saved graphs/{stamp}.pdf")


if __name__ == "__main__":
    main()
