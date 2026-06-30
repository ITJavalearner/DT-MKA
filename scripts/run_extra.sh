#!/bin/bash
# Baseline comparison sweep, non-IID FedAvg, and the quantization ablation.
# Writes baselines.csv, fl_*_niid.csv, and fl_quant_ablation.csv under results/.
set -e
cd "$(dirname "$0")/.."
mkdir -p results bin
go build -o bin/baselines ./cmd/baselines
B=./bin/baselines
PY=${PY:-python3}

echo "=== baselines sweep ==="
{ $B -header; } > results/baselines.csv
for N in 8 16 32 64 128 256 512 1024; do
  $B -mode generic  -N $N          >> results/baselines.csv
  $B -mode bonawitz -N $N -drop 10 >> results/baselines.csv
done

echo "=== non-IID FedAvg with Dirichlet alpha=0.3 ==="
$PY fl/fl_experiment.py --model logreg --N 32 --rounds 20 --noniid --alpha 0.3 --out results/fl_logreg_niid.csv
$PY fl/fl_experiment.py --model cnn    --N 32 --rounds 20 --noniid --alpha 0.3 --out results/fl_cnn_niid.csv

echo "=== quantization ablation, CNN, IID, N=32 ==="
echo "scale,acc_float,acc_quant,max_gap" > results/fl_quant_ablation.csv
for sc in 12000 3000 750 190 48; do
  $PY fl/fl_experiment.py --model cnn --N 32 --rounds 15 --scale $sc --out /tmp/abl_$sc.csv 2> /tmp/abl_$sc.err
  awk -v s=$sc '/FINAL/{for(i=1;i<=NF;i++){split($i,a,"=");if(a[1]=="float")f=a[2];if(a[1]=="quant")q=a[2];if(a[1]=="max_gap")g=a[2]}print s","f","q","g}' /tmp/abl_$sc.err >> results/fl_quant_ablation.csv
done
echo "EXTRA_ALL_DONE"
