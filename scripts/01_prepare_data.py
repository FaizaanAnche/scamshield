"""Step 1: download the public data, merge it with the Hinglish data, group near-duplicates
and write the group-aware train/test split to data/processed/.

Usage:
    python scripts/01_prepare_data.py                      # UCI + synthetic starter set (+ your collected data)
    python scripts/01_prepare_data.py --use-hf --no-synthetic --holdout-sources collected
        --use-hf             also use data/raw/hf_scam_clean.csv (run scripts/01b_import_hf_dataset.py first)
        --hf-channels ...    which channels of the HF dataset to keep (default: SMS WhatsApp Telegram)
        --no-synthetic       drop the synthetic starter set
        --holdout-sources    sources used ONLY for testing, e.g. `collected` = your own real messages
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scamshield import config as C  # noqa: E402
from scamshield import data as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-hf", action="store_true")
    ap.add_argument("--hf-channels", nargs="*", default=["SMS", "WhatsApp", "Telegram"])
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--holdout-sources", nargs="*", default=[])
    args = ap.parse_args()
    C.ensure_dirs()
    D.download_uci()
    df = D.build_dataset(use_hf=args.use_hf, include_synthetic=not args.no_synthetic, hf_channels=args.hf_channels)
    n_all = len(df)
    train, test = D.split_train_test(df, args.holdout_sources)
    if args.holdout_sources:
        print(f"Hold-out sources {args.holdout_sources}: {int(df.source.isin(args.holdout_sources).sum())} messages go only to the test set; "
              f"{n_all - len(train) - len(test)} near-duplicate training messages were dropped.")

    df.to_csv(C.PROCESSED_DIR / "all.csv", index=False)
    train.to_csv(C.PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(C.PROCESSED_DIR / "test.csv", index=False)

    print(f"\nTotal messages after cleaning: {len(df)}  (train {len(train)}, test {len(test)})")
    print(f"Near-duplicate groups: {df.group.nunique()}  (largest group: {df.group.value_counts().max()} messages)")
    print("\nClass x source (all data):")
    print(df.groupby(["source", "label"]).size().unstack(fill_value=0).to_string())
    print("\nClass x source (TEST set):")
    print(test.groupby(["source", "label"]).size().unstack(fill_value=0).to_string())
    shared = set(train.group) & set(test.group)
    print(f"\nGroups shared between train and test (must be 0): {len(shared)}")
    n_col = int((df.source == "collected").sum())
    if n_col:
        print(f"\nYour collected messages in use: {n_col}  (test set contains {int((test.source == 'collected').sum())})")
    else:
        print("\nNOTE: data/collected_hinglish.csv not found/empty. There is no real, self-collected test data yet. "
              "Results are NOT valid project results until you add some (docs/labeling_guide.md).")
    if "hf" in set(df.source):
        print("NOTE: the Hugging Face dataset is third-party data of unverified provenance. Report it as such and "
              "validate the model on your own collected messages.")
    if "synthetic" in set(df.source):
        print("NOTE: the synthetic starter set is in use (generated from templates). Do not quote its scores.")
    print(f"\nSaved to {C.PROCESSED_DIR}")


if __name__ == "__main__":
    main()
