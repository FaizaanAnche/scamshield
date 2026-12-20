"""Step 8: final evaluation report for the selected model.

- metrics per slice (public English / custom / Hinglish), confusion matrices
- calibration (ECE, Brier) of the probability of "unsafe"
- cost-based decision threshold, chosen on out-of-fold predictions of the TRAIN set (never on test)
- bias audit: false-positive rate on genuine messages and unsafe recall, Hinglish vs English
- comparison table with the neural network and the transformer if they were trained

Usage: python scripts/08_evaluate.py [--fp-cost 5 --fn-cost 1]
Outputs: reports/final_report.md, reports/figures/confusion_*.png, reports/figures/cost_curve.png, models/threshold.json
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, brier_score_loss, classification_report  # noqa: E402

from scamshield import config as C  # noqa: E402
from scamshield import data as D  # noqa: E402
from scamshield import metrics as X  # noqa: E402
from scamshield.utils import df_to_markdown, group_cv_splits, load_json, save_json  # noqa: E402


def p_unsafe(probs):
    return 1.0 - probs[:, C.CLASSES.index("safe")]


def expected_cost(y_true, pu, thr, fp_cost, fn_cost):
    m = X.unsafe_metrics(y_true, pu, thr)
    return (fp_cost * m["fp"] + fn_cost * m["fn"]) / len(y_true)


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def fresh_copy(best):
    """Unfitted copy of the selected model (re-creates the calibration wrapper without fixed splits)."""
    if isinstance(best, CalibratedClassifierCV):
        base = getattr(best, "estimator", None) or best.base_estimator
        return CalibratedClassifierCV(clone(base), method="sigmoid", cv=3, ensemble=False)
    return clone(best)


def oof_p_unsafe(best, train, n_splits=3):
    pu = np.zeros(len(train))
    for tr_idx, va_idx in group_cv_splits(train, n_splits):
        m = fresh_copy(best)
        m.fit(train.text.iloc[tr_idx], train.label.iloc[tr_idx])
        pu[va_idx] = p_unsafe(X.get_probs(m, train.text.iloc[va_idx]))
    return pu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp-cost", type=float, default=5.0, help="cost of flagging a genuine message")
    ap.add_argument("--fn-cost", type=float, default=1.0, help="cost of missing a spam/scam message")
    args = ap.parse_args()
    C.ensure_dirs()
    train, test = D.load_split()
    best = joblib.load(C.MODELS_DIR / "best_model.joblib")
    meta = load_json(C.MODELS_DIR / "best_model.json")

    probs = X.get_probs(best, test.text)
    pred = np.array(C.CLASSES)[probs.argmax(1)]
    by = X.evaluate_by_slice(test, pred, probs)
    pu = p_unsafe(probs)

    # --- threshold from out-of-fold train predictions
    pu_oof = oof_p_unsafe(best, train)
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    oof_cost = [expected_cost(train.label.values, pu_oof, t, args.fp_cost, args.fn_cost) for t in grid]
    thr = float(grid[int(np.argmin(oof_cost))])
    test_cost = [expected_cost(test.label.values, pu, t, args.fp_cost, args.fn_cost) for t in grid]
    save_json({"threshold": thr, "fp_cost": args.fp_cost, "fn_cost": args.fn_cost,
               "selected_on": "out-of-fold predictions of the training set"}, C.MODELS_DIR / "threshold.json")
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(grid, oof_cost, label="train (out-of-fold)"); ax.plot(grid, test_cost, label="test", ls="--")
    ax.axvline(thr, color="k", lw=0.8); ax.set_xlabel("threshold on P(unsafe)"); ax.set_ylabel("expected cost per message")
    ax.set_title(f"Cost curve (FP cost {args.fp_cost:g}, FN cost {args.fn_cost:g})"); ax.legend()
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "cost_curve.png", dpi=150); plt.close(fig)

    # --- confusion matrices
    for name, mask in D.slice_masks(test).items():
        if name not in ("all", "hf_train", "hf_test", "collected") or mask.sum() == 0:
            continue
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ConfusionMatrixDisplay.from_predictions(test.label[mask], pred[mask], labels=C.CLASSES, ax=ax, colorbar=False)
        ax.set_title(f"Confusion matrix: {name}"); fig.tight_layout()
        fig.savefig(C.FIGURES_DIR / f"confusion_{name}.png", dpi=150); plt.close(fig)

    # --- calibration
    y_unsafe = test.label.isin(C.UNSAFE).astype(int).values
    conf = probs.max(1); correct = (pred == test.label.values).astype(float)
    calib = {"ECE (top-class confidence)": ece(conf, correct), "Brier score (P(unsafe))": brier_score_loss(y_unsafe, pu)}

    # --- bias audit at the chosen threshold
    rows = []
    for key, sub in test.groupby("lang"):
        i = test.index.get_indexer(sub.index)
        m = X.unsafe_metrics(sub.label.values, pu[i], thr)
        rows.append({"group": f"lang={key}", "n": len(sub), "n_safe": int((sub.label == "safe").sum()),
                     "false_positive_rate": m["false_positive_rate"], "unsafe_recall": m["recall_unsafe"]})
    audit = pd.DataFrame(rows)

    overall = X.unsafe_metrics(test.label.values, pu, thr)
    lines = ["# ScamShield: final evaluation report", ""]
    if meta.get("uses_synthetic_data"):
        lines += ["> **WARNING: the SYNTHETIC starter set was used in training/testing. Its scores only prove the pipeline works.**", ""]
    if meta.get("uses_hf_data"):
        lines += ["> Trained partly on the third-party Hugging Face dataset `Indian_Cyber_Scam_PhoneCall_Hinglish_Dataset` "
                  "(Apache-2.0, original author ysangam). Its provenance is unverified, so even the held-out `hf_test` slice may be optimistic.", ""]
    if not meta.get("n_collected_test") and not meta.get("n_hf_test"):
        lines += ["> **No held-out real test data.** Re-run step 1 with `--hf-holdout-frac 0.2` (or add collected data) before quoting results.", ""]
    elif meta.get("n_hf_test") and not meta.get("n_collected_test"):
        lines += [f"> Honest test set = **{meta['n_hf_test']} held-out HF messages** (`hf_test` slice), kept out of training. "
                  "Judge the model on that slice. Note it is the same source as the training data, so it is still an optimistic estimate of real-world performance.", ""]
    lines += [f"Selected model: **{meta['display']}** (CV macro-F1 {meta['cv_macro_f1']:.3f}, calibrated={meta['calibrated']}).  ",
              f"Train n={len(train)}, test n={len(test)}.", "",
              "## Metrics per slice (3-class verdict)", "", df_to_markdown(by), "",
              "Judge the model on the `hf_test` (held-out real data) and `hinglish` slices; the public English set is easy.", "",
              "## Per-class report (all test data)", "", "```", classification_report(test.label, pred, labels=C.CLASSES, zero_division=0), "```", "",
              "## Calibration", "", "\n".join(f"- {k}: {v:.3f}" for k, v in calib.items()), "",
              f"## Decision threshold (safe vs spam/scam)", "",
              f"Cost-based threshold on P(unsafe): **{thr:.2f}** (false positive cost {args.fp_cost:g}, missed spam/scam cost {args.fn_cost:g}), "
              f"chosen on out-of-fold train predictions. At this threshold on the test set: unsafe recall {overall['recall_unsafe']:.3f}, "
              f"false-positive rate on genuine messages {overall['false_positive_rate']:.3f}, test cost per message "
              f"{expected_cost(test.label.values, pu, thr, args.fp_cost, args.fn_cost):.3f}.", "",
              "![cost curve](figures/cost_curve.png)", "",
              "## Bias audit: Hinglish vs English", "", df_to_markdown(audit), "",
              "A higher false-positive rate for one language means genuine messages in that language are blocked more often.", ""]

    # --- comparison with NN / transformer
    comp = [{"model": f"Best classical: {meta['display']}", "macro_F1_all": by.set_index('slice').loc['all', 'macro_f1'],
             "macro_F1_custom": by.set_index('slice').loc['custom', 'macro_f1'] if (by.slice == 'custom').any() else np.nan}]
    comp[0]["macro_F1_collected"] = by.set_index('slice').loc['collected', 'macro_f1'] if (by.slice == 'collected').any() else np.nan
    nn_path = C.REPORTS_DIR / "nn_comparison.csv"
    if nn_path.exists():
        r = pd.read_csv(nn_path).iloc[0]
        comp.append({"model": f"Neural net ({r.activation} + {r.optimizer})", "macro_F1_all": r.test_macro_f1_all, "macro_F1_custom": r.test_macro_f1_custom})
    tr_path = C.REPORTS_DIR / "transformer_results.csv"
    if tr_path.exists():
        t = pd.read_csv(tr_path).set_index("slice")
        comp.append({"model": f"Transformer: {pd.read_csv(tr_path).model.iloc[0]}", "macro_F1_all": t.loc["all", "macro_f1"],
                     "macro_F1_custom": t.loc["custom", "macro_f1"] if "custom" in t.index else np.nan})
    lines += ["## Model families compared on the same test set", "", df_to_markdown(pd.DataFrame(comp)), ""]
    st = C.REPORTS_DIR / "scam_type_report.txt"
    if st.exists():
        lines += ["## Scam-type classifier (held-out scam messages)", "", "```", st.read_text(encoding="utf-8"), "```", ""]
    (C.REPORTS_DIR / "final_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved reports/final_report.md and models/threshold.json (threshold={thr:.2f})")


if __name__ == "__main__":
    main()
