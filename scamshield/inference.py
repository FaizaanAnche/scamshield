"""Prediction helpers shared by the Streamlit demo and the scripts."""
import html
import json
from pathlib import Path

import joblib
import numpy as np

from . import config as C
from . import metrics as X
from .text_utils import (ASK_WORDS, PHONE_RE, URGENCY_WORDS, URL_RE, light_clean, normalize_text,
                         obfuscation_count)

EXAMPLES = {
    "Hinglish KYC scam": "Dear SBI customer, aapka KYC expire ho gaya hai. Account aaj raat band ho jayega. Abhi update karein: bit.ly/kyc-upd8",
    "Obfuscated lottery scam": "C0ngratulati0ns! Aapne Rs 25,00,000 ka in4am j33ta hai. Cl1ck h3re: http://claim-prize.top/x9Qa to cl@im.",
    "Genuine bank OTP": "482913 is your OTP for transaction of Rs 1,200 at Amazon. Do not share this OTP with anyone. -HDFC Bank",
    "Hinglish chat": "Kal 5 baje canteen me milte hain, late mat hona. Notes bhi le aana.",
    "Promotional spam": "Diwali sale shuru! Sabhi products par 50% tak ki chhoot. Shop at StyleHub. T&C apply.",
    "Fake job offer": "Ghar baithe kamao Rs 3,500 har din! Part time job, registration fee Rs 300. WhatsApp 98765 43210",
}


class ClassicalPredictor:
    """TF-IDF + classifier pipeline saved by scripts/03_tune_models.py."""
    name = "classical"

    def __init__(self, path=None):
        self.model = joblib.load(path or C.MODELS_DIR / "best_model.joblib")

    def predict_proba(self, texts):
        return X.get_probs(self.model, list(texts))


class TransformerPredictor:
    """Fine-tuned Hugging Face model saved by scripts/05_finetune_transformer.py."""
    name = "transformer"

    def __init__(self, path=None, max_len=128):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        path = str(path or C.MODELS_DIR / "transformer")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        if self.device.type == "cuda":
            self.model.half()      # fp16 keeps it small and fast on the GTX 1650
        self.max_len = max_len
        names = [str(v) for _, v in sorted(self.model.config.id2label.items())]
        # models saved by scripts/05 carry the class names; otherwise assume the config.CLASSES order
        self.order = [names.index(c) for c in C.CLASSES] if set(C.CLASSES) <= set(names) else list(range(len(C.CLASSES)))

    def predict_proba(self, texts, batch=32):
        torch = self.torch
        texts = [light_clean(t) for t in texts]
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = self.tok(texts[i:i + batch], truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out.append(torch.softmax(self.model(**enc).logits.float(), dim=1).cpu().numpy())
        return np.vstack(out)[:, self.order]


def available_models():
    found = {}
    if (C.MODELS_DIR / "best_model.joblib").exists():
        found["Classical (TF-IDF + tuned classifier)"] = "classical"
    if (C.MODELS_DIR / "transformer" / "config.json").exists():
        found["Transformer (fine-tuned)"] = "transformer"
    return found


def load_predictor(kind):
    return ClassicalPredictor() if kind == "classical" else TransformerPredictor()


def load_scam_type_model():
    p = C.MODELS_DIR / "scam_type.joblib"
    return joblib.load(p) if p.exists() else None


def load_threshold(default=0.5):
    p = C.MODELS_DIR / "threshold.json"
    if p.exists():
        try:
            return float(json.loads(p.read_text())["threshold"])
        except Exception:  # noqa: BLE001
            pass
    return default


def make_verdict(probs_row, threshold):
    """probs_row: probabilities in config.CLASSES order. Flags unsafe when P(unsafe) >= threshold."""
    p = dict(zip(C.CLASSES, map(float, probs_row)))
    p_unsafe = 1.0 - p["safe"]
    if p_unsafe >= threshold:
        label = "scam" if p["scam"] >= p["spam"] else "spam"
    else:
        label = "safe"
    return {"label": label, "p_unsafe": p_unsafe, "probs": p,
            "unsure": abs(p_unsafe - threshold) < 0.15}


def occlusion_importance(predictor, text, max_words=60):
    """Model-agnostic explanation: how much does P(unsafe) drop when each word is removed?"""
    words = text.split()[:max_words]
    if not words:
        return [], 0.0
    variants = [text] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    probs = predictor.predict_proba(variants)
    pu = 1.0 - probs[:, C.CLASSES.index("safe")]
    return list(zip(words, (pu[0] - pu[1:]).tolist())), float(pu[0])


def highlight_html(word_scores, min_drop=0.03):
    spans = []
    for w, d in word_scores:
        w = html.escape(w)
        if d >= min_drop:
            alpha = min(0.15 + d * 1.5, 0.85)
            spans.append(f"<span style='background: rgba(214,69,80,{alpha:.2f}); padding:1px 3px; border-radius:3px'>{w}</span>")
        else:
            spans.append(w)
    return " ".join(spans)


def red_flags(text):
    """Simple, explainable warning signs found in the message."""
    flags = []
    if URL_RE.search(text):
        flags.append("Contains a link. Never open links in unexpected messages about money or accounts.")
    if PHONE_RE.search(text):
        flags.append("Asks you to call or message a phone number.")
    toks = set(normalize_text(text).replace("<", " ").replace(">", " ").split())
    urgent = sorted(toks & URGENCY_WORDS)
    if urgent:
        flags.append("Creates urgency: " + ", ".join(urgent[:5]))
    ask = sorted(toks & {"otp", "pin", "cvv", "password", "aadhaar", "aadhar", "pan", "kyc", "verify", "fee", "deposit"} & ASK_WORDS)
    if ask:
        flags.append("Mentions sensitive items or payments: " + ", ".join(ask[:5]))
    if obfuscation_count(text) > 0:
        flags.append("Uses disguised spellings (numbers or look-alike letters inside words), a common trick to avoid filters.")
    return flags
