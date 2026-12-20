import random

import numpy as np
import pandas as pd

from scamshield import config as C
from scamshield import data as D
from scamshield.obfuscation import ATTACKS
from scamshield.text_utils import normalize_text


def test_near_duplicates_share_a_group():
    texts = ["Your SBI account is blocked, call 9876543210 now", "Your SBI account is blocked, call 9123456780 now",
             "Aaj 5 baje milte hain canteen me", "Order delivered, thank you for shopping"]
    g = D.assign_groups(texts, threshold=0.7)
    assert g[0] == g[1] and g[0] != g[2] and g[2] != g[3]


def test_split_keeps_groups_apart():
    rng = np.random.default_rng(0)
    rows = []
    for gid in range(120):
        lab = ["safe", "spam", "scam"][gid % 3]
        for _ in range(rng.integers(1, 4)):
            rows.append({"text": f"t{gid}", "label": lab, "source": "synthetic", "group": gid})
    df = pd.DataFrame(rows)
    tr, te = D.split_train_test(df)
    assert not set(tr.group) & set(te.group)
    assert set(te.label) == set(C.CLASSES)


def test_attacks_change_text_but_normalisation_recovers_keywords():
    text = "Your account will be blocked, click the link to verify your KYC and claim the refund"
    for name, fn in ATTACKS.items():
        out = fn(text, random.Random(3))
        assert out != text, name
    for name in ("leetspeak", "homoglyphs", "dotted_letters", "spaced_letters"):
        out = ATTACKS[name](text, random.Random(3))
        assert "account" in normalize_text(out) or "blocked" in normalize_text(out) or "verify" in normalize_text(out), name
