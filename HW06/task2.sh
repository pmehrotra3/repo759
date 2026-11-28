#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J task2
#SBATCH -o task2.out
#SBATCH -e task2.err
#SBATCH -t 0-00:10:00
#SBATCH -n 1
#SBATCH --gpus-per-task=1

module load nvidia/cuda
nvcc task2.cu stencil.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std c++17 -o task2

# each line: threads_per_block n time_ms   (R = 128)
for tpb in 1024 512; do
  for p in $(seq 10 29); do
    n=$((2**p))
    echo "$tpb $n $(./task2 $n 128 $tpb | tail -1)"
  done
done
