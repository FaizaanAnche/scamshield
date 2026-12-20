"""Central configuration: paths, labels and constants shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SEED_FILE = DATA_DIR / "hinglish_seed.csv"            # synthetic starter set (shipped)
COLLECTED_FILE = DATA_DIR / "collected_hinglish.csv"  # YOUR real, labeled messages
HF_CLEAN_FILE = RAW_DIR / "hf_scam_clean.csv"         # converted Hugging Face scam dataset (scripts/01b)

# Verdict classes (order matters: column order of every probability array)
CLASSES = ["safe", "spam", "scam"]
UNSAFE = ["spam", "scam"]
SCAM_TYPES = ["kyc", "lottery", "job", "loan", "delivery", "otp_phishing",
              "investment", "utility", "impersonation"]

RANDOM_STATE = 42
N_SPLITS = 5            # StratifiedGroupKFold folds (used for CV and the train/test split)
TEST_FOLD = 0           # which fold becomes the held-out test set (about 20 percent)
NEAR_DUP_THRESHOLD = 0.7  # cosine similarity above which two messages share a group


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
