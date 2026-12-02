#!/usr/bin/env bash 
#SBATCH -p instruction 
#SBATCH -J task1
#SBATCH -o task1.out
#SBATCH -e task1.err
#SBATCH -t 0-00:30:00
#SBATCH -n 1 
#SBATCH --gpus-per-task=1 
#SBATCH --mem=16G

module load nvidia/cuda
nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std c++17 -o task1

# part (b): time vs n, block_dim 32
# each line: n  int_ms  float_ms  double_ms
for p in $(seq 5 14); do
    n=$((2**p))
    out=$(./task1 $n 32)
    echo "$n $(echo "$out" | sed -n '3p;6p;9p' | tr '\n' ' ')"
done

# part (c): block_dim sweep at n = 2^14
echo "block_dim sweep at n=16384"
for bd in 8 16 32; do
  out=$(./task1 16384 $bd)
  echo "$bd $(echo "$out" | sed -n '3p;6p;9p' | tr '\n' ' ')"
done