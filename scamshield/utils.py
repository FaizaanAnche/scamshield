"""Small shared helpers."""
import json
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C


def df_to_markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("" if pd.isna(v) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def group_cv_splits(df: pd.DataFrame, n_splits: int = C.N_SPLITS, seed: int = C.RANDOM_STATE):
    """Group-aware, stratified CV splits as an explicit list of (train_idx, val_idx)."""
    strat = (df.label + "|" + df.source).values
    return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(df, strat, df.group.values))


@contextmanager
def timer():
    t = {"s": 0.0}
    start = time.time()
    yield t
    t["s"] = time.time() - start


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
