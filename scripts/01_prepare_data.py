"""Step 1: download the public data, merge it with the Hinglish data, group near-duplicates
and write the group-aware train/test split to data/processed/.

Usage:  python scripts/01_prepare_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scamshield import config as C  # noqa: E402
from scamshield import data as D  # noqa: E402


def main():
    C.ensure_dirs()
    D.download_uci()
    df = D.build_dataset()
    train, test = D.split_train_test(df)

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
    if not C.COLLECTED_FILE.exists():
        print("\nNOTE: data/collected_hinglish.csv not found. Only the SYNTHETIC starter set is used for the "
              "Hinglish side, so results are NOT valid project results yet. See docs/labeling_guide.md.")
    else:
        n = (df.source == "collected").sum()
        print(f"\nCollected Hinglish/English messages in use: {n}")
    print(f"\nSaved to {C.PROCESSED_DIR}")


if __name__ == "__main__":
    main()
