#!/bin/bash
# Profile a simulation with Nsight Systems + Nsight Compute. Run from anywhere (usually the repo root):
#
#   ./profile.sh multi/md_mpc            # or rigid_body/md_mpc, rigid_body/md_mpc_r
#
# Everything is written inside the simulation folder <dir>:
#   <dir>/profile/          binary, INPUT.txt (profiling input), raw nsys/ncu reports, stats log,
#                           and the simulation's own outputs (movies/, thermo/, run.log, ...)
#   <dir>/profile_output/   exported text/CSV/JSON summaries
set -e

if [ $# -ne 1 ]; then
    echo "Usage: $0 <simdir>/<source>   (source without .cu, e.g. multi/md_mpc)"
    exit 1
fi

SRC=${1%.cu}
DIR=$(dirname "$SRC")
NAME=$(basename "$SRC")
if [ ! -f "$DIR/$NAME.cu" ]; then
    echo "$DIR/$NAME.cu not found"
    exit 1
fi

PROF=$DIR/profile
OUT=$DIR/profile_output
mkdir -p "$PROF" "$OUT"
if [ ! -f "$PROF/INPUT.txt" ]; then
    echo "$PROF/INPUT.txt not found (format: peclet beta niter nskip init_seed, one per line)"
    exit 1
fi

BIN=$PROF/profile_$NAME.out
LOG=$PROF/profilestats_$NAME.log

nvcc -g -arch=sm_75 -lineinfo -o "$BIN" "$DIR/$NAME.cu"
echo "-------------------------------------" >> "$LOG"
sudo env "PATH=$PATH" nsys profile --stats=true \
     --trace=cuda,nvtx,osrt \
     --cuda-um-cpu-page-faults=true --cuda-um-gpu-page-faults=true \
     --cuda-memory-usage=true \
     --sample=process-tree --cpuctxsw=process-tree --backtrace=dwarf \
     --cudabacktrace=all \
     --force-overwrite true \
     -o "$PROF/nsys_report_$NAME" "$BIN" "$PROF/INPUT.txt" >> "$LOG"
sudo env "PATH=$PATH" ncu --set full --import-source yes \
     -f -o "$PROF/ncu_report_$NAME" "$BIN" "$PROF/INPUT.txt" >> "$LOG"
# the runs above were done as root: give everything in the sim folder's profile dir back to the user
sudo chown -R "$USER:$USER" "$PROF"

nsys export --type=jsonlines --force-overwrite true -o "$OUT/nsys_report_$NAME.jsonl" "$PROF/nsys_report_$NAME.nsys-rep"
nsys stats --force-overwrite true --force-export=true --format csv -o "$OUT/nsys_report_$NAME" \
     --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_trace,cuda_gpu_trace,cuda_kern_exec_trace,um_cpu_page_faults_sum,osrt_sum \
     "$PROF/nsys_report_$NAME.nsys-rep"
nsys analyze --force-overwrite true --force-export=true "$PROF/nsys_report_$NAME.nsys-rep" > "$OUT/nsys_analyze_$NAME.txt"

R=$PROF/ncu_report_$NAME.ncu-rep

# 1. Details as text, with summary texts and more detail on each rule (easy to read)
ncu --import "$R" --page details --print-rule-details yes > "$OUT/ncu_details_$NAME.txt"

# 2. Details as CSV (section metrics, and the rule results as rows)
ncu --import "$R" --page details --csv --print-units base > "$OUT/ncu_details_$NAME.csv"

# 3. Raw metrics as CSV (all numbers, no texts)
ncu --import "$R" --page raw --csv --print-units base > "$OUT/ncu_raw_$NAME.csv"

# 4. One averaged block per kernel, with texts (short, good first look)
ncu --import "$R" --print-summary per-kernel --page details > "$OUT/ncu_summary_$NAME.txt"

echo "Profile written to $PROF and $OUT"
