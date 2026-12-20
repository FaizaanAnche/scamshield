import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scamshield import config as C
from scamshield import inference as inf
from scamshield import metrics as X
from scamshield import models as M


def _seed_df():
    return pd.read_csv(C.SEED_FILE, keep_default_na=False)


def test_seed_dataset_is_valid():
    df = _seed_df()
    assert set(df.label) == set(C.CLASSES)
    assert len(df) >= 500 and df.text.is_unique
    assert set(df[df.label == "scam"].scam_type) <= set(C.SCAM_TYPES)


@pytest.mark.parametrize("name", ["logreg", "random_forest", "gradient_boosting"])
def test_models_fit_and_score(name):
    df = _seed_df().sample(frac=1, random_state=0)
    tr, te = df.iloc[:450], df.iloc[450:]
    model = M.make_model(name, quick=True).fit(tr.text, tr.label)
    probs = X.get_probs(model, te.text)
    assert probs.shape == (len(te), 3)
    assert np.allclose(probs.sum(axis=1), 1, atol=1e-6)
    assert (model.predict(te.text) == te.label).mean() > 0.6


def test_verdict_logic():
    v = inf.make_verdict([0.1, 0.2, 0.7], 0.5)
    assert v["label"] == "scam" and v["p_unsafe"] == pytest.approx(0.9)
    assert inf.make_verdict([0.9, 0.05, 0.05], 0.5)["label"] == "safe"
    assert inf.make_verdict([0.4, 0.5, 0.1], 0.5)["label"] == "spam"


def test_backprop_matches_autograd():
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("bp", Path(__file__).resolve().parents[1] / "scripts" / "04b_backprop_check.py")
    bp = importlib.util.module_from_spec(spec); spec.loader.exec_module(bp)
    rng = np.random.default_rng(1)
    X_, y = rng.normal(size=(6, 4)), rng.integers(0, 3, size=6)
    params = [rng.normal(size=(4, 5)) * .5, np.zeros(5), rng.normal(size=(5, 3)) * .5, np.zeros(3)]
    assert bp.rel_err(bp.manual_backprop(params, X_, y, "tanh"), bp.torch_grad(params, X_, y, "tanh")) < 1e-6


def test_transformer_predictor_on_tiny_model(tmp_path):
    pytest.importorskip("transformers")
    from make_tiny_bert import make_tiny_bert
    path = make_tiny_bert(tmp_path / "tiny")
    p = inf.TransformerPredictor(path, max_len=32)
    probs = p.predict_proba(["Your account is blocked, click here", "kal milte hain"])
    assert probs.shape == (2, 3) and np.allclose(probs.sum(1), 1, atol=1e-5)
    scores, _ = inf.occlusion_importance(p, "Your account is blocked click here")
    assert len(scores) == 6
