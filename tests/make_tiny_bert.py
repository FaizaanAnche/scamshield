"""Build a tiny, randomly initialised BERT (character-level vocabulary) for smoke-testing the
fine-tuning script without downloading anything:

    python tests/make_tiny_bert.py models/tiny_bert
    python scripts/05_finetune_transformer.py --model-name models/tiny_bert --epochs 1 --quick

It is NOT a useful model, only a way to check that the training code runs end to end.
"""
import string
import sys
from pathlib import Path


def make_tiny_bert(out_dir):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chars = list(string.ascii_letters + string.digits + string.punctuation)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars]
    (out / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(out / "vocab.txt"), do_lower_case=False)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=256, num_labels=3)
    BertForSequenceClassification(cfg).save_pretrained(out)
    tok.save_pretrained(out)
    return out


if __name__ == "__main__":
    print("Created", make_tiny_bert(sys.argv[1] if len(sys.argv) > 1 else "models/tiny_bert"))
