"""Step 7: evasion test. Scammers disguise keywords; how much does the model degrade?

For every spam/scam message in the TEST set we apply each obfuscation attack (leetspeak, spaced
letters, dotted letters, look-alike unicode letters, repeated characters, a mix) and measure how
many are still flagged as unsafe (recall of unsafe). Safe messages are left untouched.

Also shows the value of the normalisation step by comparing a logistic-regression model with
full normalisation against one that only lower-cases.

Usage: python scripts/07_evasion_test.py [--seeds 3]
Outputs: reports/evasion.csv, reports/evasion.md, reports/figures/evasion.png
"""
import argparse
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import FeatureUnion, Pipeline  # noqa: E402

from scamshield import config as C  # noqa: E402
from scamshield import data as D  # noqa: E402
from scamshield import metrics as X  # noqa: E402
from scamshield.obfuscation import ATTACKS  # noqa: E402
from scamshield.text_utils import TOKEN_PATTERN, minimal_normalize  # noqa: E402
from scamshield.utils import df_to_markdown  # noqa: E402


def flagged_rate(model, texts):
    pred = model.predict(list(texts))
    return float(np.isin(pred, C.UNSAFE).mean())


def run_attacks(model, unsafe_texts, seeds):
    rows = [{"attack": "none (clean)", "unsafe_recall": flagged_rate(model, unsafe_texts)}]
    for name, fn in ATTACKS.items():
        vals = []
        for s in range(seeds):
            rng = random.Random(1000 + s)
            vals.append(flagged_rate(model, [fn(t, rng) for t in unsafe_texts]))
        rows.append({"attack": name, "unsafe_recall": float(np.mean(vals))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    C.ensure_dirs()
    train, test = D.load_split()
    unsafe = test[test.label.isin(C.UNSAFE)]
    print(f"Attacking {len(unsafe)} unsafe test messages ({(unsafe.label == 'scam').sum()} scam)")

    model_path = C.MODELS_DIR / "best_model.joblib"
    if not model_path.exists():
        raise SystemExit("Run scripts/03_tune_models.py first (models/best_model.joblib not found).")
    best = joblib.load(model_path)
    res = run_attacks(best, unsafe.text, args.seeds).rename(columns={"unsafe_recall": "best_model"})
    scam_only = run_attacks(best, unsafe[unsafe.label == "scam"].text, args.seeds).rename(columns={"unsafe_recall": "best_model (scam msgs only)"})
    res = res.merge(scam_only, on="attack")

    # normalisation ablation: same classifier, different preprocessing
    def lr(pre):
        feats = FeatureUnion([
            ("word", TfidfVectorizer(preprocessor=pre, token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(preprocessor=pre, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
        ])
        return Pipeline([("features", feats), ("clf", LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))])

    from scamshield.text_utils import normalize_text
    full, minimal = lr(normalize_text).fit(train.text, train.label), lr(minimal_normalize).fit(train.text, train.label)
    ab_full = run_attacks(full, unsafe.text, args.seeds).rename(columns={"unsafe_recall": "LR + full normalisation"})
    ab_min = run_attacks(minimal, unsafe.text, args.seeds).rename(columns={"unsafe_recall": "LR + lowercase only"})
    res = res.merge(ab_full, on="attack").merge(ab_min, on="attack")
    res.to_csv(C.REPORTS_DIR / "evasion.csv", index=False)
    (C.REPORTS_DIR / "evasion.md").write_text(
        "# Evasion test: share of spam/scam messages still flagged as unsafe\n\n" + df_to_markdown(res) +
        "\n\nA large drop under an attack means scammers can use it to slip past the model. Phase 2 retrains with "
        "adversarial examples to recover it.", encoding="utf-8")
    print(res.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.27; x = np.arange(len(res))
    for i, col in enumerate(["best_model (scam msgs only)", "LR + full normalisation", "LR + lowercase only"]):
        ax.bar(x + (i - 1) * w, res[col], w, label=col)
    ax.set_xticks(x); ax.set_xticklabels(res.attack, rotation=20, ha="right"); ax.set_ylabel("unsafe recall"); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "evasion.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
