#!/bin/bash
# Core micro-benchmark and scalability sweeps for DT-MKA.
# Builds the dtmka harness, then writes one CSV per sweep under results/.
set -e
cd "$(dirname "$0")/.."
mkdir -p results bin
go build -o bin/dtmka ./cmd/dtmka
B=./bin/dtmka
REPS=${REPS:-3}

# ---- Sweep A: threshold setup + drop-robust decryption, full pipeline. ----
# tau = ceil(2N/3), an honest-majority committee. Measures the O of N squared
# distributed key generation and the tau-of-N threshold decryption.
{ $B -header; } > results/sweepA_threshold.csv
for N in 4 8 16 32 64 128; do
  tau=$(( (2*N+2)/3 ))
  for r in $(seq 1 $REPS); do
    $B -mode threshold -N $N -tau $tau -logN 13 >> results/sweepA_threshold.csv
  done
done
# single larger point for the trend
$B -mode threshold -N 256 -tau 171 -logN 13 >> results/sweepA_threshold.csv

# ---- Sweep B: per-round scaling in N, additive mode with cheap setup. ----
{ $B -header; } > results/sweepB_scaleN.csv
for N in 8 16 32 64 128 256 512 1024; do
  for r in $(seq 1 $REPS); do
    $B -mode additive -N $N -logN 13 >> results/sweepB_scaleN.csv
  done
done

# ---- Sweep C: ring dimension effect, fixed N=64, additive mode. ----
{ $B -header; } > results/sweepC_ring.csv
for ln in 12 13 14; do
  for r in $(seq 1 $REPS); do
    $B -mode additive -N 64 -logN $ln >> results/sweepC_ring.csv
  done
done

# ---- Sweep D: drop robustness vs decryptor count, fixed N=64 threshold. ----
{ $B -header; } > results/sweepD_tau.csv
for tau in 4 8 16 24 32 48 64; do
  for r in $(seq 1 $REPS); do
    $B -mode threshold -N 64 -tau $tau -logN 13 >> results/sweepD_tau.csv
  done
done

echo "ALL_SWEEPS_DONE"
