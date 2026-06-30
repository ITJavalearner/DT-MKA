#!/usr/bin/env python3
"""
End-to-end federated learning with encrypted aggregation (IEEE IoT-J paper).

We compare two FedAvg trajectories that share identical data, initialization and
client-side training, differing ONLY in how the per-round client model-deltas are
aggregated:

  * float  : plaintext floating-point averaging (the usual FedAvg).
  * quant  : fixed-point quantize -> integer sum mod t -> average. This integer
             sum is EXACTLY what our threshold MK-HE layer computes on ciphertexts
             (the Go harness verifies bit-exact homomorphic aggregation, correct=1,
             for every benchmarked configuration). We assert that every per-coordinate
             integer sum stays < t (no modular wraparound), so encrypted-FedAvg
             accuracy is identical to the 'quant' curve by construction.

Outputs a CSV: round,acc_float,acc_quant,loss_float,loss_quant
"""
import argparse, csv, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torchvision import datasets, transforms

PTMOD = 786433  # plaintext modulus t = 3*2^18+1, matches the Go HE harness

def get_model(name):
    if name == "logreg":
        return nn.Sequential(nn.Flatten(), nn.Linear(28*28, 10))
    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(1, 16, 3, padding=1); self.c2 = nn.Conv2d(16, 32, 3, padding=1)
            self.fc1 = nn.Linear(32*7*7, 128); self.fc2 = nn.Linear(128, 10)
        def forward(self, x):
            x = F.max_pool2d(F.relu(self.c1(x)), 2)
            x = F.max_pool2d(F.relu(self.c2(x)), 2)
            x = x.flatten(1)
            return self.fc2(F.relu(self.fc1(x)))
    return CNN()

def flat(model):
    return torch.cat([p.data.reshape(-1) for p in model.parameters()])

def set_flat(model, vec):
    i = 0
    for p in model.parameters():
        n = p.numel(); p.data.copy_(vec[i:i+n].view_as(p)); i += n

def split_clients(labels, N, noniid, seed, alpha=0.5):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(labels))
    if not noniid:
        rng.shuffle(idx)
        return np.array_split(idx, N)
    # Dirichlet(alpha) non-IID split: smaller alpha => more skew
    parts = [[] for _ in range(N)]
    for c in range(10):
        c_idx = idx[labels == c]; rng.shuffle(c_idx)
        prop = rng.dirichlet(np.ones(N) * alpha)
        cuts = (np.cumsum(prop) * len(c_idx)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(c_idx, cuts)):
            parts[k].extend(chunk.tolist())
    return [np.array(p) for p in parts]

def local_train(model, x, y, epochs, lr, bs, device):
    model.train(); opt = torch.optim.SGD(model.parameters(), lr=lr)
    n = len(x)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for b in range(0, n, bs):
            bi = perm[b:b+bs]
            opt.zero_grad(); loss = F.cross_entropy(model(x[bi]), y[bi]); loss.backward(); opt.step()

@torch.no_grad()
def evaluate(model, x, y, device):
    model.eval(); out = model(x); loss = F.cross_entropy(out, y).item()
    acc = (out.argmax(1) == y).float().mean().item()
    return acc, loss

def quant_aggregate(deltas, N, clip, scale):
    """Simulate the HE layer: quantize each client delta, integer-sum, average.
    Asserts no modular wraparound so this equals encrypted aggregation exactly."""
    q = np.zeros(deltas[0].shape, dtype=np.int64)
    qmax = 0
    for d in deltas:
        dc = np.clip(d, -clip, clip)
        qi = np.round(dc * scale).astype(np.int64)  # signed quantized
        q += qi
        qmax = max(qmax, int(np.abs(q).max()))
    assert qmax < PTMOD // 2, f"wraparound: |sum|={qmax} >= t/2={PTMOD//2}"
    return (q.astype(np.float64) / scale / N)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn", choices=["logreg", "cnn"])
    ap.add_argument("--N", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--noniid", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.5, help="Dirichlet concentration for non-IID")
    ap.add_argument("--scale", type=int, default=0, help="quantization scale override (0=auto/max-safe)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="results/fl.csv")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tf = transforms.Compose([transforms.ToTensor()])
    train = datasets.MNIST(args.data, train=True, download=True, transform=tf)
    test = datasets.MNIST(args.data, train=False, download=True, transform=tf)
    Xtr = train.data.float().div(255.).unsqueeze(1).to(device); Ytr = train.targets.to(device)
    Xte = test.data.float().div(255.).unsqueeze(1).to(device); Yte = test.targets.to(device)

    parts = split_clients(Ytr.cpu().numpy(), args.N, args.noniid, args.seed, args.alpha)

    gf = get_model(args.model).to(device); gq = get_model(args.model).to(device)
    set_flat(gq, flat(gf).clone())  # identical init
    D = flat(gf).numel()
    # auto-scale so worst-case per-coord integer sum stays < t/2; --scale overrides
    scale = args.scale if args.scale > 0 else int((PTMOD // 2 - 1) / (args.N * args.clip))
    print(f"model={args.model} params={D} N={args.N} noniid={args.noniid} alpha={args.alpha} scale={scale}", file=sys.stderr)

    rows = []
    for rnd in range(1, args.rounds + 1):
        wf0 = flat(gf).clone(); wq0 = flat(gq).clone()
        deltas_f, deltas_q = [], []
        for ci in range(args.N):
            idx = torch.as_tensor(parts[ci], device=device)
            if len(idx) == 0:
                continue
            xc, yc = Xtr[idx], Ytr[idx]
            seed = 1000 * rnd + ci  # identical local-SGD randomness across both tracks
            # float client
            mf = get_model(args.model).to(device); set_flat(mf, wf0.clone())
            torch.manual_seed(seed)
            local_train(mf, xc, yc, args.local_epochs, args.lr, args.bs, device)
            deltas_f.append((flat(mf) - wf0).cpu().numpy())
            # quant client: only the aggregation operator differs from the float track
            mq = get_model(args.model).to(device); set_flat(mq, wq0.clone())
            torch.manual_seed(seed)
            local_train(mq, xc, yc, args.local_epochs, args.lr, args.bs, device)
            deltas_q.append((flat(mq) - wq0).cpu().numpy())
        # float aggregation
        set_flat(gf, wf0 + torch.tensor(np.mean(deltas_f, axis=0), device=device, dtype=wf0.dtype))
        # quantized (== encrypted) aggregation
        agg_q = quant_aggregate(deltas_q, len(deltas_q), args.clip, scale)
        set_flat(gq, wq0 + torch.tensor(agg_q, device=device, dtype=wq0.dtype))
        af, lf = evaluate(gf, Xte, Yte, device); aq, lq = evaluate(gq, Xte, Yte, device)
        rows.append([rnd, af, aq, lf, lq])
        print(f"round {rnd:2d}  acc_float={af:.4f}  acc_quant={aq:.4f}  gap={af-aq:+.4f}", file=sys.stderr)

    with open(args.out, "w", newline="") as fh:
        wcsv = csv.writer(fh); wcsv.writerow(["round", "acc_float", "acc_quant", "loss_float", "loss_quant"])
        wcsv.writerows(rows)
    print(f"FINAL  float={rows[-1][1]:.4f}  quant={rows[-1][2]:.4f}  max_gap={max(abs(r[1]-r[2]) for r in rows):.4f}", file=sys.stderr)

if __name__ == "__main__":
    main()
