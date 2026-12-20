"""Model factories: feature pipelines and every classifier family used in the benchmark."""
import numpy as np
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .text_utils import TOKEN_PATTERN, normalize_text


def tfidf_full(max_word=20000, max_char=30000) -> FeatureUnion:
    """Word (1-2 gram) + character (2-5 gram) TF-IDF. Character n-grams resist obfuscation."""
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize_text, token_pattern=TOKEN_PATTERN, ngram_range=(1, 2),
                                 sublinear_tf=True, min_df=1, max_features=max_word)),
        ("char", TfidfVectorizer(preprocessor=normalize_text, analyzer="char_wb", ngram_range=(2, 5),
                                 sublinear_tf=True, min_df=2, max_features=max_char)),
    ])


def tfidf_small(max_features=1500) -> TfidfVectorizer:
    """Compact word TF-IDF for tree-based models (keeps them fast)."""
    return TfidfVectorizer(preprocessor=normalize_text, token_pattern=TOKEN_PATTERN, ngram_range=(1, 2),
                           sublinear_tf=True, min_df=2, max_features=max_features)


def _to_dense(X):
    return X.toarray() if sparse.issparse(X) else np.asarray(X)


def make_model(name: str, quick: bool = False, seed: int = C.RANDOM_STATE) -> Pipeline:
    """Return an (unfitted) text -> label pipeline for the given model name."""
    est = 60 if quick else 300
    if name == "logreg":
        return Pipeline([("features", tfidf_full()), ("clf", LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))])
    if name == "svm_linear":
        return Pipeline([("features", tfidf_full()), ("clf", LinearSVC(C=1.0, class_weight="balanced"))])
    if name == "svm_rbf":
        return Pipeline([("features", tfidf_full()), ("clf", SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced"))])
    if name == "decision_tree":
        return Pipeline([("features", tfidf_small()), ("clf", DecisionTreeClassifier(min_samples_leaf=2, class_weight="balanced", random_state=seed))])
    if name == "random_forest":
        return Pipeline([("features", tfidf_small()), ("clf", RandomForestClassifier(n_estimators=est, class_weight="balanced_subsample", n_jobs=-1, random_state=seed))])
    if name == "bagging":
        return Pipeline([("features", tfidf_small()), ("clf", BaggingClassifier(DecisionTreeClassifier(), n_estimators=30 if quick else 100, n_jobs=-1, random_state=seed))])
    if name == "adaboost":
        return Pipeline([("features", tfidf_small()), ("clf", AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=60 if quick else 200, learning_rate=0.5, random_state=seed))])
    if name == "gradient_boosting":
        return Pipeline([("features", tfidf_small()), ("dense", FunctionTransformer(_to_dense, accept_sparse=True)),
                         ("clf", HistGradientBoostingClassifier(max_iter=60 if quick else 200, learning_rate=0.1, max_depth=None, class_weight="balanced", random_state=seed))])
    if name == "stacking":
        base = [
            ("lr", Pipeline([("f", tfidf_full()), ("c", LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))])),
            ("svm", Pipeline([("f", tfidf_full()), ("c", CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3))])),
            ("rf", Pipeline([("f", tfidf_small()), ("c", RandomForestClassifier(n_estimators=est // 2, class_weight="balanced_subsample", n_jobs=-1, random_state=seed))])),
        ]
        # Stacking's internal CV is plain stratified k-fold (it cannot receive groups), see README "Known limitations".
        return Pipeline([("clf", StackingClassifier(estimators=base, final_estimator=LogisticRegression(max_iter=1000), cv=3, n_jobs=1))])
    raise ValueError(f"unknown model: {name}")


MODEL_NAMES = ["logreg", "svm_linear", "svm_rbf", "decision_tree", "random_forest",
               "bagging", "adaboost", "gradient_boosting", "stacking"]

DISPLAY = {
    "logreg": "Logistic regression (TF-IDF, cross-entropy)",
    "svm_linear": "SVM linear kernel",
    "svm_rbf": "SVM RBF kernel",
    "decision_tree": "Decision tree",
    "random_forest": "Random Forest",
    "bagging": "Bagging (trees)",
    "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient Boosting (histogram GBM)",
    "stacking": "Stacking (LR + SVM + RF -> LR)",
}
