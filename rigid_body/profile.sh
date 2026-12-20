nvcc -O2 -g -arch=sm_75 -lineinfo -o profile_$1.out $1.cu
echo "\n\n\n-------------------------------------" >> profilestats_$1.log
sudo env "PATH=$PATH" nsys profile --stats=true \
     --trace=cuda,nvtx,osrt \
     --cuda-um-cpu-page-faults=true --cuda-um-gpu-page-faults=true \
     --cuda-memory-usage=true \
     --sample=process-tree --cpuctxsw=process-tree --backtrace=dwarf \
     --cudabacktrace=all \
     --force-overwrite true \
     ./profile_$1.out 40 -4 100 0 69 >> profilestats_$1.log
sudo env "PATH=$PATH" ncu --set full --import-source yes \
     -o ncu_small_$1 ./profile_$1.out 40 -4 3 0 69 >> profilestats_$1.log
sudo chown $USER:$USER ncu_small_$1.ncu-rep
