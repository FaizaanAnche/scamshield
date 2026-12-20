"""Hinglish-aware text normalisation and hand-crafted features.

normalize_text() is the preprocessing step used by every classical model. It undoes the
tricks scammers use to dodge keyword filters (leetspeak, spaced letters, look-alike
unicode letters, repeated characters) and masks URLs, phone numbers, money and numbers.
"""
import re
import unicodedata

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# --- look-alike letters (Cyrillic / Greek) mapped back to Latin -----------------------
_HOMO = {
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0445": "x", "\u0443": "y", "\u0456": "i", "\u0458": "j", "\u0455": "s",
    "\u04bb": "h", "\u0501": "d", "\u051b": "q", "\u051d": "w", "\u043a": "k",
    "\u043c": "m", "\u043d": "h", "\u0442": "t", "\u0432": "b",
    "\u03bf": "o", "\u03b1": "a", "\u03bd": "v", "\u03b9": "i",
}
HOMOGLYPH_TABLE = str.maketrans(_HOMO)

URL_RE = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|\b[\w\-]+(?:\.[\w\-]+)*\.(?:com|in|co|net|org|me|ly|xyz|top|info|link|site|online|app|io|club|live|cc|gl)\b(?:/\S*)?",
    re.I,
)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s\-]?)?[6-9]\d{4}[\s\-]?\d{5}(?!\d)|\b1800[\s\-]?\d{3}[\s\-]?\d{3,4}\b")
MONEY_RE = re.compile(
    r"(?:\u20b9|rs\.?|inr|rupees?|rupay[ea]?)\s*\d[\d,]*(?:\.\d+)?"
    r"|\d[\d,]*(?:\.\d+)?\s*(?:rs|inr|rupees?|rupay[ea]?|lakh|lakhs|crore|k)\b",
    re.I,
)
SPACED_RE = re.compile(r"\b(?:[a-z][ .\-_*]){2,}[a-z]\b")
_TOKEN_RE = re.compile(r"[a-z0-9@$]+")
_UNIT_RE = re.compile(r"^\d+[a-z]{1,3}$")          # 10am, 5pm, 2nd, 50k ...
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

TOKEN_PATTERN = r"<\w+>|\b\w\w+\b"   # keeps <url>, <phone>, <money>, <num> as tokens

# --- small lexicons (English + Hinglish) used by the hand-crafted features -------------
URGENCY_WORDS = {
    "urgent", "turant", "abhi", "jaldi", "immediately", "today", "aaj", "expire", "expired",
    "expires", "block", "blocked", "band", "suspend", "suspended", "freeze", "frozen", "final",
    "warning", "alert", "hurry", "limited", "ghante", "hours", "disconnected", "disconnect",
    "kat", "deadline", "pending", "now", "asap",
}
MONEY_WORDS = {
    "prize", "winner", "won", "jeeta", "jeete", "jita", "inam", "lottery", "lucky", "cash",
    "reward", "refund", "loan", "credit", "bonus", "free", "lakh", "lakhs", "crore",
    "guaranteed", "profit", "returns", "double", "earn", "kamao", "kamaye", "salary",
    "jeetne", "paisa", "paise",
}
ASK_WORDS = {
    "otp", "pin", "cvv", "password", "aadhaar", "aadhar", "pan", "verify", "details", "share",
    "bhejein", "bhejiye", "bataiye", "batayein", "send", "click", "login", "update", "register",
    "fee", "deposit", "payment", "pay", "claim", "kyc", "link",
}
KEYWORDS = URGENCY_WORDS | MONEY_WORDS | ASK_WORDS


def _fix_token(match: re.Match) -> str:
    tok = match.group(0)
    digits = sum(c.isdigit() for c in tok)
    letters = sum(c.isalpha() for c in tok)
    syms = sum(c in "@$" for c in tok)
    if letters == 0:
        return "<num>" if digits else tok
    if digits >= 4:
        return "<num>"
    if _UNIT_RE.match(tok):
        return tok
    if letters >= 2 and (digits + syms) > 0 and letters >= digits + syms:
        return tok.translate(_LEET)
    return tok


def light_clean(text: str) -> str:
    """Minimal clean-up for transformers (keeps case and word order)."""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.translate(HOMOGLYPH_TABLE).translate(str.maketrans({k.upper(): v.upper() for k, v in _HOMO.items() if k.upper() != k}))
    s = URL_RE.sub(" <url> ", s)
    s = PHONE_RE.sub(" <phone> ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_text(text: str) -> str:
    """Full normalisation used by TF-IDF models."""
    s = unicodedata.normalize("NFKC", str(text)).lower().translate(HOMOGLYPH_TABLE)
    s = URL_RE.sub(" <url> ", s)
    s = PHONE_RE.sub(" <phone> ", s)
    s = MONEY_RE.sub(" <money> ", s)
    s = SPACED_RE.sub(lambda m: re.sub(r"[ .\-_*]", "", m.group(0)), s)
    s = _TOKEN_RE.sub(_fix_token, s)
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
    return re.sub(r"\s+", " ", s).strip()


def minimal_normalize(text: str) -> str:
    """Lower-casing only (used to measure how much normalize_text helps)."""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def _tokens(s: str):
    return re.findall(r"[a-z0-9<>@$]+", s)


def obfuscation_count(raw: str) -> int:
    """How many obfuscation tricks (look-alike letters, leetspeak, spaced letters) a message uses."""
    s0 = unicodedata.normalize("NFKC", str(raw))
    homo = sum(1 for tok in s0.split() if any(ch in _HOMO or ch.lower() in _HOMO for ch in tok))
    s = s0.lower().translate(HOMOGLYPH_TABLE)
    for rx in (URL_RE, PHONE_RE, MONEY_RE):
        s = rx.sub(" ", s)
    spaced = len(SPACED_RE.findall(s))
    leet = 0
    for m in _TOKEN_RE.finditer(s):
        tok = m.group(0)
        fixed = _fix_token(m)
        if fixed != tok and fixed != "<num>" and not tok.isdigit():
            leet += 1
    return homo + spaced + leet


FEATURE_NAMES = [
    "log_chars", "log_words", "digit_ratio", "upper_ratio", "exclaim_count", "url_count",
    "phone_count", "money_mentions", "urgency_count", "money_word_count", "ask_count",
    "obfuscation_score",
]


def handcrafted_features(raw: str) -> list:
    raw = str(raw)
    n_chars = max(len(raw), 1)
    letters = [c for c in raw if c.isalpha()]
    words = raw.split()
    norm_tokens = _tokens(normalize_text(raw))
    n_words = max(len(words), 1)
    return [
        np.log1p(len(raw)),
        np.log1p(len(words)),
        sum(c.isdigit() for c in raw) / n_chars,
        (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0,
        raw.count("!"),
        len(URL_RE.findall(raw)),
        len(PHONE_RE.findall(raw)),
        len(MONEY_RE.findall(raw.lower())),
        sum(t in URGENCY_WORDS for t in norm_tokens),
        sum(t in MONEY_WORDS for t in norm_tokens),
        sum(t in ASK_WORDS for t in norm_tokens),
        obfuscation_count(raw) / n_words,
    ]


class HandcraftedFeatures(BaseEstimator, TransformerMixin):
    """sklearn transformer: list of raw messages -> (n, 12) numeric matrix."""

    feature_names_ = FEATURE_NAMES

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([handcrafted_features(t) for t in X], dtype=float)
