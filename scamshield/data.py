"""Dataset loading, cleaning, near-duplicate grouping and the group-aware train/test split."""
import csv
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C
from .text_utils import TOKEN_PATTERN, normalize_text

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
MIRROR_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
COLUMNS = ["text", "label", "scam_type", "lang", "source"]


# ------------------------------------------------------------------ public data (UCI)
def _find_uci_file():
    for name in ("SMSSpamCollection", "SMSSpamCollection.txt", "sms.tsv", "SMSSpamCollection.tsv"):
        p = C.RAW_DIR / name
        if p.exists():
            return p
    return None


def download_uci() -> None:
    """Download the UCI SMS Spam Collection into data/raw (skipped if already there)."""
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if _find_uci_file():
        return
    errors = []
    try:
        print(f"Downloading UCI SMS Spam Collection from {UCI_ZIP_URL}")
        with urllib.request.urlopen(UCI_ZIP_URL, timeout=60) as r:
            data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            member = next(n for n in z.namelist() if n.lower().endswith("smsspamcollection"))
            (C.RAW_DIR / "SMSSpamCollection").write_bytes(z.read(member))
        return
    except Exception as e:  # noqa: BLE001
        errors.append(f"UCI: {e}")
    try:
        print(f"UCI download failed, trying GitHub mirror {MIRROR_URL}")
        with urllib.request.urlopen(MIRROR_URL, timeout=60) as r:
            (C.RAW_DIR / "sms.tsv").write_bytes(r.read())
        return
    except Exception as e:  # noqa: BLE001
        errors.append(f"mirror: {e}")
    raise RuntimeError(
        "Could not download the SMS Spam Collection (" + "; ".join(errors) + ").\n"
        "Download it manually from https://archive.ics.uci.edu/dataset/228/sms+spam+collection, "
        f"unzip it, and place the file named 'SMSSpamCollection' in {C.RAW_DIR}"
    )


def load_uci() -> pd.DataFrame:
    path = _find_uci_file()
    if path is None:
        raise FileNotFoundError(f"UCI file not found in {C.RAW_DIR}. Run download first.")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    df = pd.read_csv(io.StringIO(text), sep="\t", header=None, names=["raw_label", "text"],
                     quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
    df = df[df.raw_label.isin(["ham", "spam"])].copy()
    df["label"] = df.raw_label.map({"ham": "safe", "spam": "spam"})
    df["scam_type"], df["lang"], df["source"] = "none", "english", "uci"
    return df[COLUMNS]


# ------------------------------------------------------------------ custom data
def load_custom(include_synthetic: bool = True, allow_empty: bool = False) -> pd.DataFrame:
    """Synthetic seed set (optional) plus (if present) your own collected messages."""
    frames = []
    sources = [(C.SEED_FILE, "synthetic")] if include_synthetic else []
    sources.append((C.COLLECTED_FILE, "collected"))
    for path, default_source in sources:
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = {"text", "label"} - set(df.columns)
        if missing:
            raise ValueError(f"{path.name} is missing required columns: {sorted(missing)}")
        for col, default in (("scam_type", "none"), ("lang", "hinglish"), ("source", default_source)):
            if col not in df.columns:
                df[col] = default
            df[col] = df[col].replace("", default)
        bad = sorted(set(df.label) - set(C.CLASSES))
        if bad:
            raise ValueError(f"{path.name}: unknown labels {bad}; allowed labels are {C.CLASSES}")
        frames.append(df[COLUMNS])
    if not frames:
        if allow_empty:
            return pd.DataFrame(columns=COLUMNS)
        raise FileNotFoundError("No Hinglish data found. Expected data/hinglish_seed.csv and/or data/collected_hinglish.csv")
    return pd.concat(frames, ignore_index=True)


def load_hf(channels=None) -> pd.DataFrame:
    """Hugging Face Indian scam dataset converted by scripts/01b_import_hf_dataset.py."""
    if not C.HF_CLEAN_FILE.exists():
        raise FileNotFoundError(f"{C.HF_CLEAN_FILE} not found. Run scripts/01b_import_hf_dataset.py first.")
    df = pd.read_csv(C.HF_CLEAN_FILE, dtype=str, keep_default_na=False)
    if channels:
        wanted = {c.lower() for c in channels}
        df = df[df["channel"].str.lower().isin(wanted)]
    df["source"] = "hf"
    return df[COLUMNS]


# ------------------------------------------------------------------ cleaning + groups
def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df.text.str.len() > 0]
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    return df


def assign_groups(texts, threshold: float = C.NEAR_DUP_THRESHOLD, chunk: int = 500) -> np.ndarray:
    """Cluster near-duplicate messages (same template, different numbers/links) into groups.

    Messages are normalised (URLs, phones, money, numbers masked) and compared with TF-IDF
    cosine similarity; pairs above `threshold` are connected, and each connected component
    becomes one group. Keeping a whole group on one side of a split prevents leakage.
    """
    norm = [normalize_text(t) for t in texts]
    X = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), sublinear_tf=True).fit_transform(norm)
    n = X.shape[0]
    rows, cols = [], []
    for start in range(0, n, chunk):
        sim = (X[start:start + chunk] @ X.T).toarray()
        ii, jj = np.where(sim >= threshold)
        ii = ii + start
        keep = ii < jj
        rows.append(ii[keep])
        cols.append(jj[keep])
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels


def build_dataset(use_hf: bool = False, include_synthetic: bool = True, hf_channels=None) -> pd.DataFrame:
    frames = [load_uci(), load_custom(include_synthetic, allow_empty=use_hf)]
    if use_hf:
        frames.append(load_hf(hf_channels))
    df = clean(pd.concat(frames, ignore_index=True))
    df.insert(0, "id", [f"m{i:05d}" for i in range(len(df))])
    df["group"] = assign_groups(df.text.tolist())
    return df


def carve_holdout_fraction(df, source, frac, seed=C.RANDOM_STATE):
    """Move a fraction of GROUPS of `source` into a held-out pool (renames their source to `<source>_test`).

    Used when there is no separately-collected test set: it reserves part of the HF data as an honest
    held-out test set, keeping whole near-duplicate groups together so nothing leaks between train and test.
    """
    import numpy as np
    sub = df[df.source == source]
    if not len(sub) or frac <= 0:
        return df
    rng = np.random.default_rng(seed)
    groups = sub.group.unique()
    n_hold = max(1, int(round(len(groups) * frac)))
    held = set(rng.choice(groups, size=min(n_hold, len(groups)), replace=False))
    df = df.copy()
    df.loc[(df.source == source) & df.group.isin(held), "source"] = f"{source}_test"
    return df


def split_train_test(df: pd.DataFrame, holdout_sources=()):
    """Group-aware, stratified 80/20 split (one fold of StratifiedGroupKFold).

    Rows whose `source` is in `holdout_sources` (e.g. "collected" = your own real messages) go ONLY to the
    test set, and any training message that is a near-duplicate of them is removed from train.
    """
    hold = df.source.isin(list(holdout_sources)).values
    rest = df[~hold].reset_index(drop=True)
    strat = (rest.label + "|" + rest.source).values
    sgkf = StratifiedGroupKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.RANDOM_STATE)
    train_idx, test_idx = list(sgkf.split(rest, strat, rest.group.values))[C.TEST_FOLD]
    train, test = rest.iloc[train_idx], rest.iloc[test_idx]
    if hold.any():
        held = df[hold]
        train = train[~train.group.isin(set(held.group))]
        test = pd.concat([test, held])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def load_split():
    train = pd.read_csv(C.PROCESSED_DIR / "train.csv", dtype={"text": str}, keep_default_na=False)
    test = pd.read_csv(C.PROCESSED_DIR / "test.csv", dtype={"text": str}, keep_default_na=False)
    return train, test


def slice_masks(df: pd.DataFrame) -> dict:
    """Evaluation slices: always report the hard (custom / Hinglish) sets separately."""
    return {
        "all": np.ones(len(df), dtype=bool),
        "public_english": (df.source == "uci").values,
        "hf_train": (df.source == "hf").values,                             # HF rows used in training
        "hf_test": (df.source == "hf_test").values,                         # held-out HF rows: the honest test
        "custom": df.source.isin(["synthetic", "collected"]).values,        # synthetic + your own
        "collected": (df.source == "collected").values,                     # YOUR real messages (if any)
        "hinglish": (df.lang == "hinglish").values,
    }
