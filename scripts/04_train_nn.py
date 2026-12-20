"""Step 4: feed-forward neural network (PyTorch) - activation and optimiser comparison.

Trains the same MLP on TF-IDF features for every combination of
  activation in {ReLU, LeakyReLU, GELU, Tanh}  x  optimiser in {SGD+momentum, Adam, RMSprop}
using a group-aware validation split to pick the best epoch, then reports test metrics.

Usage:
    python scripts/04_train_nn.py                 # 12 runs, 20 epochs each
    python scripts/04_train_nn.py --quick         # 4 epochs (fast check)
Outputs: reports/nn_comparison.csv/.md, reports/figures/nn_val_loss.png, models/nn_best.pt, models/nn_vectorizer.joblib
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

from scamshield import config as C  # noqa: E402
from scamshield import data as D  # noqa: E402
from scamshield import metrics as X  # noqa: E402
from scamshield.text_utils import TOKEN_PATTERN, normalize_text  # noqa: E402
from scamshield.utils import df_to_markdown  # noqa: E402

ACTIVATIONS = {"ReLU": nn.ReLU, "LeakyReLU": lambda: nn.LeakyReLU(0.01), "GELU": nn.GELU, "Tanh": nn.Tanh}
OPTIMIZERS = {
    "SGD+momentum": lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9),
    "Adam": lambda p: torch.optim.Adam(p, lr=1e-3),
    "RMSprop": lambda p: torch.optim.RMSprop(p, lr=1e-3),
}


class MLP(nn.Module):
    def __init__(self, d_in, activation="ReLU", hidden=(256, 64), dropout=0.3, n_out=len(C.CLASSES)):
        super().__init__()
        layers, prev = [], d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), ACTIVATIONS[activation](), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def to_tensor(X_sparse, device):
    return torch.tensor(X_sparse.toarray(), dtype=torch.float32, device=device)


def predict(model, Xt, bs=1024):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xt), bs):
            outs.append(torch.softmax(model(Xt[i:i + bs]), dim=1).cpu().numpy())
    return np.vstack(outs)


def train_one(act, opt_name, Xtr, ytr, Xva, yva, weights, epochs, device, seed=C.RANDOM_STATE, bs=64):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MLP(Xtr.shape[1], act).to(device)
    opt = OPTIMIZERS[opt_name](model.parameters())
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best = {"f1": -1, "state": None, "epoch": 0}
    hist = []
    n = len(Xtr)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            logits = model(Xva)
            vloss = loss_fn(logits, yva).item()
        vf1 = f1_score(yva.cpu().numpy(), logits.argmax(1).cpu().numpy(), average="macro", zero_division=0)
        hist.append({"epoch": ep, "train_loss": tot / n, "val_loss": vloss, "val_macro_f1": vf1})
        if vf1 > best["f1"]:
            best = {"f1": vf1, "state": copy.deepcopy(model.state_dict()), "epoch": ep}
    model.load_state_dict(best["state"])
    return model, best, pd.DataFrame(hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max-features", type=int, default=5000)
    args = ap.parse_args()
    epochs = 4 if args.quick else args.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    C.ensure_dirs()
    train, test = D.load_split()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=C.RANDOM_STATE)
    tr_idx, va_idx = next(gss.split(train, groups=train.group.values))
    tr, va = train.iloc[tr_idx], train.iloc[va_idx]

    vec = TfidfVectorizer(preprocessor=normalize_text, token_pattern=TOKEN_PATTERN, ngram_range=(1, 2),
                          sublinear_tf=True, min_df=2, max_features=args.max_features)
    Xtr_s = vec.fit_transform(tr.text)
    Xtr, Xva, Xte = to_tensor(Xtr_s, device), to_tensor(vec.transform(va.text), device), to_tensor(vec.transform(test.text), device)
    cls2i = {c: i for i, c in enumerate(C.CLASSES)}
    ytr = torch.tensor(tr.label.map(cls2i).values, device=device)
    yva = torch.tensor(va.label.map(cls2i).values, device=device)
    counts = np.bincount(ytr.cpu().numpy(), minlength=len(C.CLASSES)).astype(float)
    weights = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    print(f"Train {len(tr)}  Val {len(va)}  Test {len(test)}  features {Xtr.shape[1]}  class weights {weights.cpu().numpy().round(2)}")

    rows, histories, best_overall = [], {}, None
    for act in ACTIVATIONS:
        for opt_name in OPTIMIZERS:
            t0 = time.time()
            model, best, hist = train_one(act, opt_name, Xtr, ytr, Xva, yva, weights, epochs, device)
            probs = predict(model, Xte)
            pred = np.array(C.CLASSES)[probs.argmax(1)]
            by = X.evaluate_by_slice(test, pred, probs).set_index("slice")
            row = {"activation": act, "optimizer": opt_name, "best_epoch": best["epoch"], "val_macro_f1": best["f1"],
                   "test_macro_f1_all": by.loc["all", "macro_f1"],
                   "test_macro_f1_custom": by.loc["custom", "macro_f1"] if "custom" in by.index else np.nan,
                   "test_pr_auc_all": by.loc["all", "pr_auc"], "seconds": time.time() - t0}
            rows.append(row); histories[(act, opt_name)] = hist
            print(f"{act:10s} {opt_name:13s} best_epoch={best['epoch']:2d} val_f1={best['f1']:.3f} test_all={row['test_macro_f1_all']:.3f} "
                  f"custom={row['test_macro_f1_custom']:.3f} ({row['seconds']:.0f}s)")
            if best_overall is None or best["f1"] > best_overall["val_f1"]:
                best_overall = {"val_f1": best["f1"], "act": act, "opt": opt_name, "state": copy.deepcopy(model.state_dict())}

    res = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    res.to_csv(C.REPORTS_DIR / "nn_comparison.csv", index=False)
    (C.REPORTS_DIR / "nn_comparison.md").write_text(
        "# Neural network: activation x optimiser (selection by validation macro-F1)\n\n" + df_to_markdown(res), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
    for ax, opt_name in zip(axes, OPTIMIZERS):
        for act in ACTIVATIONS:
            h = histories[(act, opt_name)]
            ax.plot(h.epoch, h.val_loss, label=act)
        ax.set_title(opt_name); ax.set_xlabel("epoch")
    axes[0].set_ylabel("validation loss"); axes[0].legend()
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "nn_val_loss.png", dpi=150); plt.close(fig)

    torch.save({"state_dict": best_overall["state"], "activation": best_overall["act"], "optimizer": best_overall["opt"],
                "d_in": Xtr.shape[1], "classes": C.CLASSES}, C.MODELS_DIR / "nn_best.pt")
    joblib.dump(vec, C.MODELS_DIR / "nn_vectorizer.joblib")
    print(f"\nBest by validation macro-F1: {best_overall['act']} + {best_overall['opt']}  (saved to models/nn_best.pt)")


if __name__ == "__main__":
    main()
