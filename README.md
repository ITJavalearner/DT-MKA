# DT-MKA

Reference implementation and reproducibility artifact for **DT-MKA: Drop-Robust Threshold Multi-Key Homomorphic Aggregation with Anti-Isolation Privacy for Federated Learning in IoT**.

DT-MKA is a lightweight secure-aggregation primitive for federated learning over intermittently connected IoT devices. Clients encrypt quantized gradient updates under a joint key, the server aggregates the ciphertexts homomorphically, and any threshold of online devices jointly decrypts only the aggregate. The design targets three properties that matter on real edge deployments:

- **Constant ciphertext expansion.** Federated averaging is a depth-zero linear operation, so DT-MKA needs no bootstrapping and no relinearization. The aggregated ciphertext stays the size of a single ciphertext regardless of the number of devices.
- **Drop-robust threshold decryption.** The joint secret is shared with a threshold tau-of-N Shamir scheme. Any tau online devices reconstruct the aggregate in a single asynchronous round, so stragglers and dropouts do not stall a training round.
- **Anti-isolation privacy against a malicious server.** Before any device releases a decryption share it verifies a signed, deduplicated contributor set and checks that the set is at least kappa large. A malicious server therefore cannot isolate or dilute a victim to deanonymize a single update.

The repository contains the measurement harnesses, the end-to-end federated-learning experiment, the baseline implementations used for head-to-head comparison, the raw result tables, and the scripts that turn those results into the tables and figure of the paper.

## Repository layout

```
DT-MKA
├── cmd
│   ├── dtmka       core DT-MKA harness: threshold key generation, joint-key
│   │               encryption, homomorphic aggregation, drop-robust threshold
│   │               decryption, and the signed anti-isolation guard
│   ├── baselines   measured baselines on identical ring parameters: generic
│   │               collect-all multi-key FHE and Bonawitz pairwise masking
│   └── attack      adversarial test of the anti-isolation guard against forged
│                   signatures, dilution padding, and below-threshold isolation
├── fl              end-to-end FedAvg on MNIST comparing plaintext averaging
│                   against the integer aggregation that the encrypted layer
│                   computes, for logistic regression and a small CNN
├── scripts         one-command sweeps and the table and figure generators
├── results         raw CSV measurements that back every number in the paper
├── go.mod          Go module definition pinned to Lattigo v6
└── go.sum          checksums for reproducible builds
```

Each top-level source file carries a header comment describing its role, and the key processing phases inside the harnesses are commented inline.

## Requirements

- Go 1.24 or newer for the encryption and aggregation harnesses.
- Python 3.10 or newer with `numpy`, `torch`, and `torchvision` for the federated-learning experiment.

The cryptography is built on the `multiparty` package of Lattigo v6, which provides collective public-key generation, threshold tau-of-N secret sharing, and key-switch-based collective decryption.

## Build

```bash
go build ./...
```

This downloads the pinned dependencies from `go.sum` and compiles the three harnesses under `cmd`.

## Reproducing the experiments

Run the cryptographic sweeps. This builds the harness and writes one CSV per sweep under `results`:

```bash
bash scripts/run_benchmarks.sh
```

Run the baseline comparison, the non-IID federated-learning runs, and the quantization ablation:

```bash
bash scripts/run_extra.sh
```

Run the IID federated-learning accuracy experiment directly, for either model:

```bash
python fl/fl_experiment.py --model logreg --N 32 --rounds 20 --out results/fl_logreg.csv
python fl/fl_experiment.py --model cnn    --N 32 --rounds 20 --out results/fl_cnn.csv
```

Regenerate the LaTeX tables and the accuracy figure from the CSVs:

```bash
python scripts/gen_tables.py results tables
python scripts/plot_fl.py
```

## How the results map to the paper

| Result file | What it reports |
| --- | --- |
| `sweepA_threshold.csv` | Threshold key generation cost and drop-robust threshold decryption across N |
| `sweepB_scaleN.csv` | Per-round encryption and aggregation cost as N grows |
| `sweepC_ring.csv` | Effect of the ring degree at fixed N |
| `sweepD_tau.csv` | Drop robustness as the online decryptor count tau varies |
| `baselines.csv` | Ciphertext expansion and per-round cost of DT-MKA versus generic multi-key FHE and Bonawitz masking |
| `attack.csv` | Detection rate of the anti-isolation guard against forged, diluted, and isolating contributor sets |
| `fl_logreg.csv`, `fl_cnn.csv` | IID FedAvg accuracy, plaintext averaging versus encrypted integer aggregation |
| `fl_logreg_niid.csv`, `fl_cnn_niid.csv` | Non-IID FedAvg accuracy under a Dirichlet split |
| `fl_quant_ablation.csv` | Accuracy gap as a function of the quantization scale |

## Notes on parameters

The harnesses use a BGV ring with degree 2 to the power 13 and a three-limb modulus of about 162 bits, which is at least 128-bit RLWE-secure at this degree. Threshold decryption applies a Gaussian smudging term with sigma of about 2 to the power 80 so that the released aggregate statistically hides the secret-dependent decryption noise. The plaintext modulus is the NTT prime 786433, and the federated-learning driver asserts that no per-coordinate integer sum wraps around this modulus, so the encrypted aggregate matches the quantized plaintext aggregate exactly.

## Reproducibility

Every reported number is the average of three runs, and the core harness recomputes the expected aggregate in the clear and reports a correctness flag, which is 1 for every benchmarked configuration in `results`.

## Citation

If you use this code, please cite the accompanying IEEE Internet of Things Journal paper. A BibTeX entry will be added once the article is assigned its final reference.
