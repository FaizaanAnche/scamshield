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
def load_custom() -> pd.DataFrame:
    """Synthetic seed set plus (if present) your own collected messages."""
    frames = []
    for path, default_source in ((C.SEED_FILE, "synthetic"), (C.COLLECTED_FILE, "collected")):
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
        raise FileNotFoundError("No Hinglish data found. Expected data/hinglish_seed.csv and/or data/collected_hinglish.csv")
    return pd.concat(frames, ignore_index=True)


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


def build_dataset() -> pd.DataFrame:
    df = clean(pd.concat([load_uci(), load_custom()], ignore_index=True))
    df.insert(0, "id", [f"m{i:05d}" for i in range(len(df))])
    df["group"] = assign_groups(df.text.tolist())
    return df


def split_train_test(df: pd.DataFrame):
    """Group-aware, stratified 80/20 split (one fold of StratifiedGroupKFold)."""
    strat = (df.label + "|" + df.source).values
    sgkf = StratifiedGroupKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.RANDOM_STATE)
    train_idx, test_idx = list(sgkf.split(df, strat, df.group.values))[C.TEST_FOLD]
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def load_split():
    train = pd.read_csv(C.PROCESSED_DIR / "train.csv", dtype={"text": str}, keep_default_na=False)
    test = pd.read_csv(C.PROCESSED_DIR / "test.csv", dtype={"text": str}, keep_default_na=False)
    return train, test


def slice_masks(df: pd.DataFrame) -> dict:
    """Evaluation slices: always report the hard (custom / Hinglish) sets separately."""
    return {
        "all": np.ones(len(df), dtype=bool),
        "public_english": (df.source == "uci").values,
        "custom": (df.source != "uci").values,
        "hinglish": (df.lang == "hinglish").values,
    }
