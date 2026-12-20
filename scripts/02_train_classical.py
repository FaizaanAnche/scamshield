"""Step 2: classical ML benchmark.

Part A - loss functions: multiple linear regression (MSE) vs logistic regression (cross-entropy)
         on the same hand-crafted features (safe vs spam/scam).
Part B - benchmark of every model family (logistic regression, decision tree, Random Forest,
         SVM linear/RBF, Bagging, AdaBoost, Gradient Boosting, Stacking) with group-aware
         cross-validation on the training set and evaluation on the held-out test set.

Usage:
    python scripts/02_train_classical.py                # full run
    python scripts/02_train_classical.py --quick        # fewer folds/trees, for a fast check
    python scripts/02_train_classical.py --models logreg random_forest
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from scamshield import config as C  # noqa: E402
from scamshield import data as D  # noqa: E402
from scamshield import metrics as X  # noqa: E402
from scamshield import models as M  # noqa: E402
from scamshield.text_utils import FEATURE_NAMES, HandcraftedFeatures  # noqa: E402
from scamshield.utils import df_to_markdown, group_cv_splits  # noqa: E402


def part_a_loss_comparison(train, test):
    print("\n=== Part A: multiple linear regression (MSE) vs logistic regression (cross-entropy) ===")
    y_tr = train.label.isin(C.UNSAFE).astype(int).values
    y_te = test.label.isin(C.UNSAFE).astype(int).values
    feats = [("linear regression (MSE)", LinearRegression()),
             ("logistic regression (cross-entropy)", LogisticRegression(max_iter=2000, class_weight="balanced"))]
    rows, preds = [], {}
    for name, est in feats:
        pipe = make_pipeline(HandcraftedFeatures(), StandardScaler(), est)
        pipe.fit(train.text, y_tr)
        p = pipe.predict(test.text) if name.startswith("linear") else pipe.predict_proba(test.text)[:, 1]
        preds[name] = p
        outside = float(((p < 0) | (p > 1)).mean())
        pc = np.clip(p, 1e-3, 1 - 1e-3)
        rows.append({
            "model": name, "features": "12 hand-crafted",
            "roc_auc": roc_auc_score(y_te, p), "pr_auc": average_precision_score(y_te, p),
            "f1_at_0.5": f1_score(y_te, (p >= 0.5).astype(int)),
            "brier": brier_score_loss(y_te, pc), "log_loss": log_loss(y_te, pc),
            "pct_outside_[0,1]": outside,
        })
        if name.startswith("linear"):
            coefs = pd.Series(est.coef_, index=FEATURE_NAMES).sort_values(key=abs, ascending=False)
            print("Linear-regression coefficients (standardised features):\n" + coefs.round(3).to_string())
    tfidf = make_pipeline(M.tfidf_full(), LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))
    tfidf.fit(train.text, y_tr)
    p = tfidf.predict_proba(test.text)[:, 1]
    rows.append({"model": "logistic regression on TF-IDF (for reference)", "features": "TF-IDF word+char",
                 "roc_auc": roc_auc_score(y_te, p), "pr_auc": average_precision_score(y_te, p),
                 "f1_at_0.5": f1_score(y_te, (p >= 0.5).astype(int)),
                 "brier": brier_score_loss(y_te, p), "log_loss": log_loss(y_te, np.clip(p, 1e-3, 1 - 1e-3)),
                 "pct_outside_[0,1]": 0.0})
    res = pd.DataFrame(rows)
    print(res.round(3).to_string(index=False))
    res.to_csv(C.REPORTS_DIR / "linear_vs_logistic.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, (name, p) in zip(axes, preds.items()):
        ax.hist(p[y_te == 0], bins=30, alpha=0.7, label="safe")
        ax.hist(p[y_te == 1], bins=30, alpha=0.7, label="spam/scam")
        ax.axvline(0, color="k", lw=0.5); ax.axvline(1, color="k", lw=0.5)
        ax.set_title(name, fontsize=9); ax.set_xlabel("predicted value")
    axes[0].legend(); axes[0].set_ylabel("messages")
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "linear_vs_logistic.png", dpi=150); plt.close(fig)
    return res


def part_b_benchmark(train, test, names, quick):
    print("\n=== Part B: model benchmark (group-aware CV on train, then held-out test) ===")
    n_splits = 3 if quick else C.N_SPLITS
    splits = group_cv_splits(train, n_splits)
    rows = []
    for name in names:
        t0 = time.time()
        model = M.make_model(name, quick=quick)
        cv = cross_val_score(model, train.text, train.label, cv=splits, scoring="f1_macro")
        model = M.make_model(name, quick=quick)
        model.fit(train.text, train.label)
        pred = model.predict(test.text)
        scores = X.get_scores(model, test.text)
        by = X.evaluate_by_slice(test, pred, scores).set_index("slice")
        row = {
            "model": M.DISPLAY[name], "key": name,
            "cv_macro_f1": cv.mean(), "cv_std": cv.std(),
            "test_macro_f1_all": by.loc["all", "macro_f1"],
            "test_macro_f1_public": by.loc["public_english", "macro_f1"] if "public_english" in by.index else np.nan,
            "test_macro_f1_custom": by.loc["custom", "macro_f1"] if "custom" in by.index else np.nan,
            "test_macro_f1_hinglish": by.loc["hinglish", "macro_f1"] if "hinglish" in by.index else np.nan,
            "test_macro_f1_hf": by.loc["hf", "macro_f1"] if "hf" in by.index else np.nan,
            "test_macro_f1_collected": by.loc["collected", "macro_f1"] if "collected" in by.index else np.nan,
            "test_pr_auc_custom": by.loc["custom", "pr_auc"] if "custom" in by.index else np.nan,
            "seconds": time.time() - t0,
        }
        rows.append(row)
        print(f"{name:18s} cv={row['cv_macro_f1']:.3f}+-{row['cv_std']:.3f}  test_all={row['test_macro_f1_all']:.3f}  "
              f"public={row['test_macro_f1_public']:.3f}  custom={row['test_macro_f1_custom']:.3f}  hf={row['test_macro_f1_hf']:.3f}  "
              f"collected={row['test_macro_f1_collected']:.3f}  ({row['seconds']:.0f}s)")
    res = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False).reset_index(drop=True)
    res.to_csv(C.REPORTS_DIR / "benchmark.csv", index=False)
    md = ["# Classical model benchmark", "",
          f"Train n={len(train)}, test n={len(test)}. CV = {n_splits}-fold group-aware stratified. "
          "Models are ranked by CV macro-F1 (never by test score).", "",
          df_to_markdown(res.drop(columns=["key"]))]
    if not (test.source == "collected").any():
        md += ["", "> **Warning:** the test set contains none of your own collected messages. "
               "Do not quote these numbers as final project results."]
    (C.REPORTS_DIR / "benchmark.md").write_text("\n".join(md), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 folds and fewer trees (fast check)")
    ap.add_argument("--models", nargs="*", default=M.MODEL_NAMES, choices=M.MODEL_NAMES)
    ap.add_argument("--skip-part-a", action="store_true")
    args = ap.parse_args()
    C.ensure_dirs()
    train, test = D.load_split()
    if not args.skip_part_a:
        part_a_loss_comparison(train, test)
    part_b_benchmark(train, test, args.models, args.quick)
    print(f"\nSaved: {C.REPORTS_DIR / 'benchmark.csv'}, benchmark.md, linear_vs_logistic.csv/png")


if __name__ == "__main__":
    main()
