import csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(p):
    with open(p) as f:
        r = list(csv.DictReader(f))
    rnd = [int(x["round"]) for x in r]
    af = [float(x["acc_float"])*100 for x in r]
    aq = [float(x["acc_quant"])*100 for x in r]
    return rnd, af, aq

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
for ax, (path, title) in zip(axes, [("results/fl_logreg.csv", "Logistic regression"),
                                     ("results/fl_cnn.csv", "CNN")]):
    rnd, af, aq = load(path)
    ax.plot(rnd, af, "-o", ms=3, label="Plaintext FedAvg", color="#1f77b4")
    ax.plot(rnd, aq, "--s", ms=3, label="DT-MKA", color="#d62728")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Communication round", fontsize=8)
    ax.set_ylabel("Test accuracy (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=7, loc="lower right")
plt.tight_layout()
plt.savefig("fl_accuracy.pdf", bbox_inches="tight")
print("wrote fl_accuracy.pdf")
