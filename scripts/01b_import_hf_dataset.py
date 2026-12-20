"""Step 1b (optional): import the Hugging Face "Indian Cyber Scam Hinglish" dataset.

Dataset card: columns text, label (Scam / Non-Scam), source (SMS, Call, WhatsApp, Telegram, Email),
language (English, Hindi, Hinglish); about 10,000 rows; license Apache-2.0. The repo
chinna887/... is a duplicate of ysangam/Indian_Cyber_Scam_PhoneCall_Hinglish_Dataset: credit the original author.

This script downloads it, PROFILES it (so you can judge its quality before training on it), converts it to
this project's format and writes data/raw/hf_scam_clean.csv. Then run
    python scripts/01_prepare_data.py --use-hf ...

Usage:
    python scripts/01b_import_hf_dataset.py                       # download with the `datasets` library
    python scripts/01b_import_hf_dataset.py --csv path\\to\\file.csv   # use a CSV you downloaded manually
    python scripts/01b_import_hf_dataset.py --label-map "Fraud=scam,Legit=safe"   # if label names differ
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scamshield import config as C  # noqa: E402

REPO = "chinna887/Indian_Cyber_Scam_PhoneCall_Hinglish_Dataset"
SCAM_NAMES = {"scam", "fraud", "spam_scam", "1", "true", "yes"}
SAFE_NAMES = {"non-scam", "non scam", "nonscam", "not scam", "not_scam", "non_scam", "legit", "legitimate",
              "safe", "ham", "normal", "benign", "0", "false", "no"}


def pick(cols, wanted, override):
    if override:
        return override
    low = {c.lower(): c for c in cols}
    for w in wanted:
        if w in low:
            return low[w]
    raise SystemExit(f"Could not find a column like {wanted} in {list(cols)}. Pass it explicitly with the matching --*-col option.")


def load_raw(args) -> pd.DataFrame:
    if args.csv:
        return pd.read_csv(args.csv, dtype=str, keep_default_na=False)
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Install the Hugging Face datasets library:  pip install datasets\n"
                         "or download the CSV from the dataset's 'Files and versions' tab and pass it with --csv")
    ds = load_dataset(args.repo)
    return pd.concat([ds[k].to_pandas() for k in ds], ignore_index=True).astype(str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--csv", help="local CSV instead of downloading")
    ap.add_argument("--text-col"); ap.add_argument("--label-col")
    ap.add_argument("--channel-col"); ap.add_argument("--lang-col")
    ap.add_argument("--label-map", default="", help='extra label names, e.g. "Fraud=scam,Legit=safe"')
    ap.add_argument("--max-chars", type=int, default=2000, help="truncate very long call transcripts")
    ap.add_argument("--sample", type=int, default=0, help="keep at most this many rows (balanced per label); 0 = keep all")
    ap.add_argument("--channels", nargs="*", default=["SMS", "WhatsApp", "Telegram"], help="channels to keep before sampling")
    args = ap.parse_args()
    C.ensure_dirs()

    raw = load_raw(args)
    print(f"Loaded {len(raw)} rows. Columns: {list(raw.columns)}")
    tcol = pick(raw.columns, ["text", "message", "content", "transcript"], args.text_col)
    lcol = pick(raw.columns, ["label", "class", "category", "target"], args.label_col)
    ccol = next((c for c in raw.columns if c.lower() in ("source", "channel", "medium")), None) if not args.channel_col else args.channel_col
    gcol = next((c for c in raw.columns if c.lower() in ("language", "lang", "language_style")), None) if not args.lang_col else args.lang_col
    scol = next((c for c in raw.columns if c.lower() in ("scam_category", "scam_type", "category", "scam_class")), None)

    df = pd.DataFrame({"text": raw[tcol].astype(str).str.strip(), "raw_label": raw[lcol].astype(str).str.strip()})
    df["channel"] = raw[ccol].astype(str).str.strip() if ccol else "unknown"
    df["raw_lang"] = raw[gcol].astype(str).str.strip().str.lower() if gcol else "hinglish"
    df["raw_scamcat"] = raw[scol].astype(str).str.strip().str.lower() if scol else ""

    extra = dict(kv.split("=") for kv in args.label_map.split(",") if "=" in kv)
    mapping = {**{n: "scam" for n in SCAM_NAMES}, **{n: "safe" for n in SAFE_NAMES}, **{k.lower(): v for k, v in extra.items()}}
    df["label"] = df.raw_label.str.lower().map(mapping)
    unknown = sorted(df[df.label.isna()].raw_label.unique())
    if unknown:
        raise SystemExit(f"Unknown label values {unknown}. Re-run with --label-map \"{unknown[0]}=scam\" (or =safe) for each.")
    df["lang"] = df.raw_lang.map(lambda s: "english" if "english" in s and "hing" not in s else ("hindi" if s == "hindi" else "hinglish"))
    df["text"] = df.text.str.slice(0, args.max_chars)
    df = df[df.text.str.len() > 0].drop_duplicates("text").reset_index(drop=True)

    if args.channels and df.channel.nunique() > 1:
        keep = {c.lower() for c in args.channels}
        sel = df[df.channel.str.lower().isin(keep)]
        if len(sel):
            df = sel.reset_index(drop=True)
            print(f"\nKept channels {args.channels}: {len(df)} rows remain.")

    if args.sample and len(df) > args.sample:
        per = args.sample // df.label.nunique()
        parts = [g.sample(min(len(g), per), random_state=C.RANDOM_STATE) for _, g in df.groupby("label")]
        df = pd.concat(parts).sample(frac=1, random_state=C.RANDOM_STATE).reset_index(drop=True)
        print(f"\nSampled {len(df)} rows ({per} per label).")

    # ------------------------------------------------------------ profile (read this before training!)
    print("\n=== PROFILE ===")
    print("Label counts:\n" + df.label.value_counts().to_string())
    print("\nChannel x label:\n" + pd.crosstab(df.channel, df.label).to_string())
    print("\nLanguage x label:\n" + pd.crosstab(df.lang, df.label).to_string())
    n_dup = df.duplicated("text").sum()
    print(f"\nExact duplicate texts: {n_dup} ({n_dup / len(df):.1%})")
    lens = df.text.str.len()
    print("Text length (chars) by channel:\n" + df.assign(n=lens).groupby("channel").n.describe()[["count", "mean", "50%", "max"]].round(0).to_string())
    for lab in ("scam", "safe"):
        print(f"\n5 random '{lab}' examples (eyeball them: are they realistic, and do the two classes differ only in style?):")
        for t in df[df.label == lab].sample(min(5, (df.label == lab).sum()), random_state=1).text:
            print("  -", t[:160].replace("\n", " "))
    if n_dup / len(df) > 0.3:
        print("\nWARNING: more than 30% exact duplicates. The data is heavily repeated/templated; scores will look inflated.")
    print("\nIf the examples look machine-generated or highly templated, say so in your report and rely on YOUR collected "
          "messages as the final test set.")

    # map the dataset's scam category to this project's scam_type vocabulary (best-effort keyword match)
    def map_scam_type(row):
        if row["label"] != "scam":
            return "none"
        cat = row["raw_scamcat"]
        for key, words in {
            "kyc": ["kyc", "account verif", "bank verif"],
            "otp_phishing": ["otp", "card", "cvv", "upi", "pin"],
            "lottery": ["lottery", "prize", "lucky", "kbc", "won"],
            "job": ["job", "task", "work from home", "part time"],
            "loan": ["loan", "credit"],
            "delivery": ["parcel", "courier", "delivery", "fedex", "customs"],
            "investment": ["invest", "crypto", "trading", "stock", "bitcoin"],
            "utility": ["electric", "bijli", "gas", "bill", "utility"],
            "impersonation": ["police", "cbi", "arrest", "digital arrest", "cyber", "trai", "customs officer", "officer", "blackmail", "legal"],
        }.items():
            if any(w in cat for w in words):
                return key
        return "none"
    df["scam_type"] = df.apply(map_scam_type, axis=1)
    if scol:
        print("\nScam category -> scam_type mapping (counts):")
        print(df[df.label == "scam"].groupby(["raw_scamcat", "scam_type"]).size().to_string())
    df["source"] = "hf"
    out = df[["text", "label", "scam_type", "lang", "source", "channel"]]
    out.to_csv(C.HF_CLEAN_FILE, index=False)
    print(f"\nSaved {len(out)} rows to {C.HF_CLEAN_FILE}")


if __name__ == "__main__":
    main()
