nvcc -g -arch=sm_75 -lineinfo -o profile/profile_$1.out $1.cu
echo "-------------------------------------" >> profile/profilestats_$1.log
sudo env "PATH=$PATH" nsys profile --stats=true \
     --trace=cuda,nvtx,osrt \
     --cuda-um-cpu-page-faults=true --cuda-um-gpu-page-faults=true \
     --cuda-memory-usage=true \
     --sample=process-tree --cpuctxsw=process-tree --backtrace=dwarf \
     --cudabacktrace=all \
     --force-overwrite true \
     -o profile/nsys_report_$1 ./profile/profile_$1.out profile/INPUT.txt >> profile/profilestats_$1.log
sudo env "PATH=$PATH" ncu --set full --import-source yes \
     -f -o profile/ncu_report_$1 ./profile/profile_$1.out profile/INPUT.txt >> profile/profilestats_$1.log
sudo chown $USER:$USER ./profile/ncu_report_$1.ncu-rep

nsys export --type=jsonlines --force-overwrite true -o profile_output/nsys_report_$1.jsonl profile/nsys_report_$1.nsys-rep
nsys stats --force-overwrite true --force-export=true --format csv -o profile_output/nsys_report_$1 \
     --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_trace,cuda_gpu_trace,cuda_kern_exec_trace,um_cpu_page_faults_sum,osrt_sum \
     profile/nsys_report_$1.nsys-rep
nsys analyze --force-overwrite true --force-export=true profile/nsys_report_$1.nsys-rep > profile_output/nsys_analyze_$1.txt

R=profile/ncu_report_$1.ncu-rep

# 1. Details as text, with summary texts and more detail on each rule (easy to read)
ncu --import $R --page details --print-rule-details yes > profile_output/ncu_details_$1.txt

# 2. Details as CSV (section metrics, and the rule results as rows)
ncu --import $R --page details --csv --print-units base > profile_output/ncu_details_$1.csv

# 3. Raw metrics as CSV (all numbers, no texts)
ncu --import $R --page raw --csv --print-units base > profile_output/ncu_raw_$1.csv

# 4. One averaged block per kernel, with texts (short, good first look)
ncu --import $R --print-summary per-kernel --page details > profile_output/ncu_summary_$1.txt
