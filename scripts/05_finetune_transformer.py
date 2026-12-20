"""Step 5: fine-tune a multilingual transformer for the 3-class verdict (safe / spam / scam).

Default model: distilbert-base-multilingual-cased (about 135M parameters, handles Roman-script
Hinglish far better than English-only DistilBERT). Phase 2 idea: --model-name google/muril-base-cased.

Run this on the RTX 4060 PC. The saved model is small enough to run on the GTX 1650 laptop.

Usage:
    python scripts/05_finetune_transformer.py
    python scripts/05_finetune_transformer.py --epochs 4 --batch-size 32
    python scripts/05_finetune_transformer.py --model-name google/muril-base-cased --out models/transformer_muril
Outputs: models/transformer/ (model + tokenizer), reports/transformer_results.csv,
         reports/test_predictions_transformer.csv
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

from scamshield import config as C  # noqa: E402
from scamshield import data as D  # noqa: E402
from scamshield import metrics as X  # noqa: E402
from scamshield.text_utils import light_clean  # noqa: E402


def batches(texts, labels, tok, bs, max_len, shuffle, device):
    idx = np.random.permutation(len(texts)) if shuffle else np.arange(len(texts))
    for i in range(0, len(idx), bs):
        sel = idx[i:i + bs]
        enc = tok([texts[j] for j in sel], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        yield enc, (None if labels is None else torch.tensor(labels[sel], device=device))


@torch.no_grad()
def predict_probs(model, texts, tok, bs, max_len, device):
    model.eval()
    out = []
    for enc, _ in batches(texts, None, tok, bs, max_len, False, device):
        out.append(torch.softmax(model(**enc).logits.float(), dim=1).cpu().numpy())
    return np.vstack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", default="distilbert-base-multilingual-cased")
    ap.add_argument("--out", default=str(C.MODELS_DIR / "transformer"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--quick", action="store_true", help="use only 300 training messages (smoke test)")
    args = ap.parse_args()

    torch.manual_seed(C.RANDOM_STATE); np.random.seed(C.RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_fp16
    print(f"Device: {device}  fp16: {use_amp}  model: {args.model_name}")

    C.ensure_dirs()
    train, test = D.load_split()
    if args.quick:
        train = train.sample(n=min(300, len(train)), random_state=C.RANDOM_STATE).reset_index(drop=True)
    tr_idx, va_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=C.RANDOM_STATE).split(train, groups=train.group.values))
    tr, va = train.iloc[tr_idx], train.iloc[va_idx]
    cls2i = {c: i for i, c in enumerate(C.CLASSES)}
    tx_tr, tx_va, tx_te = ([light_clean(t) for t in d.text] for d in (tr, va, test))
    y_tr, y_va = tr.label.map(cls2i).values, va.label.map(cls2i).values

    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(C.CLASSES), id2label=dict(enumerate(C.CLASSES)), label2id=cls2i).to(device)

    counts = np.bincount(y_tr, minlength=len(C.CLASSES)).astype(float)
    w = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(tx_tr) / args.batch_size))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = {"f1": -1, "state": None, "epoch": 0}
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for enc, yb in batches(tx_tr, y_tr, tok, args.batch_size, args.max_len, True, device):
            opt.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(yb); n += len(yb)
        pv = predict_probs(model, tx_va, tok, 64, args.max_len, device)
        vf1 = f1_score(y_va, pv.argmax(1), average="macro", zero_division=0)
        print(f"epoch {ep}/{args.epochs}  train_loss={total / n:.4f}  val_macro_f1={vf1:.4f}  ({time.time() - t0:.0f}s)")
        if vf1 > best["f1"]:
            best = {"f1": vf1, "epoch": ep, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out); tok.save_pretrained(out)

    probs = predict_probs(model, tx_te, tok, 64, args.max_len, device)
    pred = np.array(C.CLASSES)[probs.argmax(1)]
    by = X.evaluate_by_slice(test, pred, probs)
    print(f"\nBest epoch {best['epoch']} (val macro-F1 {best['f1']:.3f}). Test results:")
    print(by.round(3).to_string(index=False))
    by.insert(0, "model", args.model_name)
    by.to_csv(C.REPORTS_DIR / "transformer_results.csv", index=False)
    pr = test[["id", "text", "label", "scam_type", "lang", "source"]].copy()
    pr["pred"] = pred
    for i, c in enumerate(C.CLASSES):
        pr[f"p_{c}"] = probs[:, i]
    pr.to_csv(C.REPORTS_DIR / "test_predictions_transformer.csv", index=False)
    print(f"\nSaved model to {out}")


if __name__ == "__main__":
    main()
