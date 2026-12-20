"""Step 3: hyper-parameter tuning with Grid Search and Random Search (group-aware CV),
then pick the best classical model by CV macro-F1, calibrate it if needed, and save it.

Also trains the small "scam type" classifier (KYC, lottery, job, ...) used by the demo.

Usage:
    python scripts/03_tune_models.py                 # logreg, svm_linear, random_forest, gradient_boosting
    python scripts/03_tune_models.py --quick         # tiny grids (fast check)
    python scripts/03_tune_models.py --models logreg svm_rbf
Outputs: models/best_model.joblib (+ .json), models/scam_type.joblib, reports/tuning.csv,
         reports/tuning_cv_results_<model>.csv, reports/test_predictions_best.csv
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import classification_report, f1_score  # noqa: E402
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from scamshield import config as C  # noqa: E402
from scamshield import data as D  # noqa: E402
from scamshield import metrics as X  # noqa: E402
from scamshield import models as M  # noqa: E402
from scamshield.utils import df_to_markdown, group_cv_splits, save_json  # noqa: E402

SEARCHES = {
    "logreg": ("grid", {"clf__C": [0.1, 1, 10, 100], "clf__class_weight": [None, "balanced"],
                        "features__char__ngram_range": [(2, 4), (2, 5)]}),
    "svm_linear": ("grid", {"clf__C": [0.05, 0.1, 0.5, 1, 5, 10]}),
    "svm_rbf": ("grid", {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.1, 0.01]}),
    "random_forest": ("random", {"clf__n_estimators": [100, 200, 400], "clf__max_depth": [None, 20, 50],
                                 "clf__min_samples_leaf": [1, 2, 4], "clf__max_features": ["sqrt", "log2", 0.1]}),
    "gradient_boosting": ("random", {"clf__learning_rate": [0.03, 0.05, 0.1, 0.2], "clf__max_iter": [100, 200, 300],
                                     "clf__max_leaf_nodes": [15, 31, 63], "clf__l2_regularization": [0.0, 0.1, 1.0]}),
}
DEFAULT_MODELS = ["logreg", "svm_linear", "random_forest", "gradient_boosting"]


def quick_grid(kind, grid):
    """Shrink a search space for --quick runs."""
    return {k: v[:2] for k, v in grid.items()}


def train_scam_type_model(train, test):
    tr = train[(train.label == "scam") & (train.scam_type != "none")]
    te = test[(test.label == "scam") & (test.scam_type != "none")]
    if tr.scam_type.nunique() < 2 or len(tr) < 20:
        print("\nScam-type model skipped: not enough labeled scam messages with a scam_type.")
        return None
    model = Pipeline([("features", M.tfidf_full(10000, 15000)),
                      ("clf", LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))])
    model.fit(tr.text, tr.scam_type)
    joblib.dump(model, C.MODELS_DIR / "scam_type.joblib")
    if len(te):
        pred = model.predict(te.text)
        f1 = f1_score(te.scam_type, pred, average="macro", zero_division=0)
        print(f"\nScam-type model: macro-F1 on {len(te)} held-out scam messages = {f1:.3f}")
        (C.REPORTS_DIR / "scam_type_report.txt").write_text(
            classification_report(te.scam_type, pred, zero_division=0), encoding="utf-8")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS, choices=list(SEARCHES))
    ap.add_argument("--n-iter", type=int, default=10, help="candidates tried by Random Search")
    args = ap.parse_args()

    C.ensure_dirs()
    train, test = D.load_split()
    splits = group_cv_splits(train, 3 if args.quick else C.N_SPLITS)
    results, fitted = [], {}

    for name in args.models:
        kind, grid = SEARCHES[name]
        if args.quick:
            grid = quick_grid(kind, grid)
        base = M.make_model(name, quick=args.quick)
        t0 = time.time()
        if kind == "grid":
            search = GridSearchCV(base, grid, scoring="f1_macro", cv=splits, n_jobs=1, refit=True)
        else:
            search = RandomizedSearchCV(base, grid, n_iter=3 if args.quick else args.n_iter, scoring="f1_macro",
                                        cv=splits, n_jobs=1, refit=True, random_state=C.RANDOM_STATE)
        search.fit(train.text, train.label)
        pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(
            C.REPORTS_DIR / f"tuning_cv_results_{name}.csv", index=False)
        pred = search.predict(test.text)
        by = X.evaluate_by_slice(test, pred, X.get_scores(search.best_estimator_, test.text)).set_index("slice")
        results.append({
            "search": f"{kind} search", "model": M.DISPLAY[name], "key": name,
            "best_cv_macro_f1": search.best_score_, "test_macro_f1_all": by.loc["all", "macro_f1"],
            "test_macro_f1_custom": by.loc["custom", "macro_f1"] if "custom" in by.index else np.nan,
            "best_params": str(search.best_params_), "seconds": time.time() - t0,
        })
        fitted[name] = search.best_estimator_
        print(f"{name:18s} {kind:6s} best CV macro-F1={search.best_score_:.3f}  test_all={results[-1]['test_macro_f1_all']:.3f}  "
              f"params={search.best_params_}  ({results[-1]['seconds']:.0f}s)")

    res = pd.DataFrame(results).sort_values("best_cv_macro_f1", ascending=False).reset_index(drop=True)
    res.drop(columns=["key"]).to_csv(C.REPORTS_DIR / "tuning.csv", index=False)
    (C.REPORTS_DIR / "tuning.md").write_text(
        "# Hyper-parameter tuning (group-aware CV, selection by CV macro-F1)\n\n" + df_to_markdown(res.drop(columns=["key"])),
        encoding="utf-8")

    best_key = res.loc[0, "key"]
    best = fitted[best_key]
    calibrated = False
    if not hasattr(best, "predict_proba"):
        # LinearSVC/SVC have no probabilities: calibrate so the demo and the cost analysis get real probabilities.
        best = CalibratedClassifierCV(clone(best), method="sigmoid", cv=group_cv_splits(train, 3), ensemble=False)
        best.fit(train.text, train.label)
        calibrated = True
    scores = X.get_scores(best, test.text)
    pred = best.predict(test.text)
    by = X.evaluate_by_slice(test, pred, scores)
    print(f"\nBest model by CV: {M.DISPLAY[best_key]} (calibrated={calibrated})")
    print(by.round(3).to_string(index=False))

    joblib.dump(best, C.MODELS_DIR / "best_model.joblib")
    meta = {"name": best_key, "display": M.DISPLAY[best_key], "calibrated": calibrated,
            "best_params": res.loc[0, "best_params"], "cv_macro_f1": float(res.loc[0, "best_cv_macro_f1"]),
            "test_metrics": by.to_dict(orient="records"), "n_train": len(train), "n_test": len(test),
            "uses_synthetic_data": bool((train.source == "synthetic").any()), "uses_collected_data": bool((train.source == "collected").any() or (test.source == "collected").any()),
            "uses_hf_data": bool((train.source == "hf").any()), "n_collected_test": int((test.source == "collected").sum()),
            "n_hf_test": int((test.source == "hf_test").sum())}
    save_json(meta, C.MODELS_DIR / "best_model.json")

    probs = X.get_probs(best, test.text)
    out = test[["id", "text", "label", "scam_type", "lang", "source"]].copy()
    out["pred"] = pred
    for i, c in enumerate(C.CLASSES):
        out[f"p_{c}"] = probs[:, i]
    out.to_csv(C.REPORTS_DIR / "test_predictions_best.csv", index=False)

    train_scam_type_model(train, test)
    print(f"\nSaved model to {C.MODELS_DIR / 'best_model.joblib'}")


if __name__ == "__main__":
    main()
