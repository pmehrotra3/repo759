#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J task1
#SBATCH -o task1.out
#SBATCH -e task1.err
#SBATCH -t 0-00:10:00
#SBATCH -n 1
#SBATCH --gpus-per-task=1

module load nvidia/cuda
nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std c++17 -o task1

# each line: threads_per_block n time_ms
for tpb in 1024 256; do
  for p in $(seq 5 14); do
    n=$((2**p))
    echo "$tpb $n $(./task1 $n $tpb | tail -1)"
  done
done
