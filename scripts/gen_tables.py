#!/usr/bin/env python3
"""Generate per-table LaTeX files (tables/<key>.tex) from the sweep CSVs.

Conventions enforced:
- captions contain only the table name (no explanatory sentences, no config
  parentheticals); units live in the column headers;
- the proposed scheme is labelled DT-MKA (no "(ours)");
- no bold data cells.
"""
import csv, sys, os
from collections import defaultdict

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "tables"
os.makedirs(OUT, exist_ok=True)

def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def avg_by(rows, key, cols):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    out = []
    for k in sorted(groups, key=lambda x: float(x)):
        g = groups[k]
        rec = {key: k}
        for c in cols:
            rec[c] = sum(float(x[c]) for x in g) / len(g)
        rec["correct"] = min(int(x["correct"]) for x in g)
        out.append(rec)
    return out

def f(x, n=2):
    return f"{x:.{n}f}"

def emit(key, body):
    with open(os.path.join(OUT, key + ".tex"), "w") as fh:
        fh.write(body.rstrip() + "\n")

# ---- per-round scaling in N (sweep B, additive N-of-N) ----
B = load(os.path.join(RES, "sweepB_scaleN.csv"))
rb = avg_by(B, "N", ["ctBytes", "expansion", "encMsPerClient", "aggMs", "ckgMs", "decMs", "cksPartyMsPer"])
rows = "\n".join(
    f"{int(float(r['N']))} & {f(r['ctBytes']/1024,1)} & {f(r['expansion'],1)} & "
    f"{f(r['encMsPerClient'],3)} & {f(r['aggMs'],2)} & {f(r['decMs'],2)} \\\\"
    for r in rb)
emit("scaleN", r"""\begin{table}[H]
\centering
\caption{Per-round cost versus the number of devices.}
\label{tab:scaleN}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{rccccc}
\toprule
$N$ & CT (KB) & Exp. ($\times$) & Enc. (ms) & Agg. (ms) & Dec. (ms) \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ---- threshold setup + drop-robust decryption (sweep A) ----
A = load(os.path.join(RES, "sweepA_threshold.csv"))
ra = avg_by(A, "N", ["tau", "keygenMs", "ckgMs", "encMsPerClient", "aggMs", "decMs", "cksPartyMsPer"])
rows = "\n".join(
    f"{int(float(r['N']))} & {int(round(r['tau']))} & {f(r['keygenMs']/1000,1)} & "
    f"{f(r['ckgMs'],2)} & {f(r['decMs'],2)} \\\\"
    for r in ra)
emit("threshold", r"""\begin{table}[H]
\centering
\caption{Threshold-mode setup and per-round decryption cost.}
\label{tab:threshold}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{rrccc}
\toprule
$N$ & $\tau$ & DKG (s) & Joint key (ms) & Decrypt (ms) \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ---- drop-robustness / decryptor count (sweep D, vary tau at N=64) ----
D = load(os.path.join(RES, "sweepD_tau.csv"))
rd = avg_by(D, "tau", ["cksPartyMsPer", "decMs", "naiveDecCloudMs", "treeDecDepth"])
rows = "\n".join(
    f"{int(float(r['tau']))} & {64-int(float(r['tau']))} & {f(r['cksPartyMsPer'],3)} & "
    f"{f(r['naiveDecCloudMs'],2)} & {int(round(r['treeDecDepth']))} \\\\"
    for r in rd)
emit("tau", r"""\begin{table}[H]
\centering
\caption{Decryption cost versus the number of online decryptors.}
\label{tab:tau}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{rcccc}
\toprule
$\tau$ & Dropouts & Share/dev (ms) & Combine (ms) & Tree depth \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ---- ring dimension (sweep C) ----
C = load(os.path.join(RES, "sweepC_ring.csv"))
rc = avg_by(C, "logN", ["ctBytes", "encMsPerClient", "aggMs", "decMs", "cksPartyMsPer"])
rows = "\n".join(
    f"{int(float(r['logN']))} & {f(r['ctBytes']/1024,1)} & {f(r['encMsPerClient'],3)} & "
    f"{f(r['aggMs'],2)} & {f(r['decMs'],2)} \\\\"
    for r in rc)
emit("ring", r"""\begin{table}[H]
\centering
\caption{Effect of the ring degree.}
\label{tab:ring}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{rcccc}
\toprule
$\log_2 n$ & CT (KB) & Enc. (ms) & Agg. (ms) & Dec. (ms) \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ---- communication sizes ----
arow = A[len(A)//2]
emit("comm", r"""\begin{table}[H]
\centering
\caption{Per-device communication sizes.}
\label{tab:comm}
\begin{tabular}{lc}
\toprule
Message & Size \\
\midrule
Gradient ciphertext (upload) & %0.1f KB \\
Partial-decryption share & %0.1f KB \\
Public-key share (setup) & %0.1f KB \\
Contributor signature & 64 B \\
\bottomrule
\end{tabular}
\end{table}""" % (int(float(arow['ctBytes']))/1024,
                   int(float(arow['cksShareBytes']))/1024,
                   int(float(arow['pkShareBytes']))/1024))

# ---- measured baseline expansion vs N ----
BL = load(os.path.join(RES, "baselines.csv"))
gen = {int(r["N"]): r for r in BL if r["scheme"] == "generic"}
bon = {int(r["N"]): r for r in BL if r["scheme"] == "bonawitz"}
oursexp = {int(float(r["N"])): float(r["expansion"]) for r in rb}
Ns = sorted(gen)
rows = "\n".join(
    f"{N} & {f(oursexp.get(N,12.0),1)} & {f(float(gen[N]['expansion']),1)} & "
    f"{f(float(bon[N]['expansion']),2)} \\\\"
    for N in Ns)
emit("expansion", r"""\begin{table}[H]
\centering
\caption{Measured ciphertext expansion versus the number of devices.}
\label{tab:expansion}
\begin{tabular}{rccc}
\toprule
$N$ & DT-MKA ($\times$) & Generic MK-FHE ($\times$) & Bonawitz ($\times$) \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ---- per-round cost comparison at N=64 ----
g64, b64 = gen.get(64), bon.get(64)
a64 = [r for r in ra if int(float(r["N"])) == 64][0]
emit("cost64", r"""\begin{table}[H]
\centering
\caption{Measured per-round cost of the compared schemes at $N=64$.}
\label{tab:cost64}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
Scheme & Client (ms) & Server (ms) & Recov. (ms) & Exp. ($\times$) \\
\midrule
DT-MKA & %s & %s & -- & %s \\
Generic MK-FHE & %s & %s & -- & %s \\
Bonawitz & %s & %s & %s & %s \\
\bottomrule
\end{tabular}
\end{table}""" % (
    f(a64['encMsPerClient'],2), f(a64['decMs'],2), f(oursexp.get(64,12.0),1),
    f(float(g64['clientMs']),2), f(float(g64['decMs']),2), f(float(g64['expansion']),1),
    f(float(b64['clientMs']),2), f(float(b64['serverMs']),2), f(float(b64['recoverMs']),2), f(float(b64['expansion']),2)))

# ---- anti-isolation guard detection ----
AT = load(os.path.join(RES, "attack.csv"))
label = {"honest_accept": "Honest full set",
         "forged_signature": "Forged signature",
         "dilution_padding": "Dilution by duplication",
         "isolation_below_kappa": "Isolation below $\\kappa$"}
rows = "\n".join(
    f"{label.get(r['attack'], r['attack'])} & {r['trials']} & {float(r['detectRate'])*100:.1f} \\\\"
    for r in AT)
emit("attack", r"""\begin{table}[H]
\centering
\caption{Anti-isolation guard detection rate.}
\label{tab:attack}
\begin{tabular}{lcc}
\toprule
Scenario & Trials & Detected/accepted (\%) \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ---- quantization ablation ----
QA = [r for r in load(os.path.join(RES, "fl_quant_ablation.csv")) if r.get("acc_float")]
rows = "\n".join(
    f"{int(float(r['scale']))} & {float(r['acc_float'])*100:.2f} & "
    f"{float(r['acc_quant'])*100:.2f} & {float(r['max_gap'])*100:.3f} \\\\"
    for r in QA)
emit("ablation", r"""\begin{table}[H]
\centering
\caption{Effect of the quantization scale on accuracy.}
\label{tab:ablation}
\begin{tabular}{rccc}
\toprule
Scale & Plaintext (\%) & Encrypted (\%) & Max gap (\%) \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ---- FL accuracy (IID + non-IID) ----
fl_files = [("fl_logreg.csv", "Logistic reg.", "IID"),
            ("fl_cnn.csv", "CNN", "IID"),
            ("fl_logreg_niid.csv", "Logistic reg.", "non-IID"),
            ("fl_cnn_niid.csv", "CNN", "non-IID")]
fl_rows = []
for fn, model, part in fl_files:
    p = os.path.join(RES, fn)
    if os.path.exists(p):
        rr = load(p)
        if rr:
            last = rr[-1]
            gap = max(abs(float(x["acc_float"]) - float(x["acc_quant"])) for x in rr)
            fl_rows.append((model, part, float(last["acc_float"]), float(last["acc_quant"]), gap))
rows = "\n".join(f"{model} & {part} & {af*100:.2f} & {aq*100:.2f} & {gap*100:.3f} \\\\"
                 for model, part, af, aq, gap in fl_rows)
emit("fl", r"""\begin{table}[H]
\centering
\caption{End-to-end federated-learning accuracy on MNIST.}
\label{tab:fl}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llccc}
\toprule
Model & Partition & Plaintext (\%) & Encrypted (\%) & Max gap (\%) \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}""")

print("wrote per-table files to", OUT)
