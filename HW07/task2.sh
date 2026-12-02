#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J task2
#SBATCH -o task2.out
#SBATCH -e task2.err
#SBATCH -t 0-00:20:00
#SBATCH -n 1
#SBATCH --gpus-per-task=1
#SBATCH --mem=16G

module load nvidia/cuda
nvcc task2.cu reduce.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std c++17 -o task2

# each line: threads_per_block N time_ms
for tpb in 1024 256; do
  for p in $(seq 10 30); do
    N=$((2**p))
    echo "$tpb $N $(./task2 $N $tpb | tail -1)"
  done
done
