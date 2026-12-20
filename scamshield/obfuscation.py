"""Obfuscation attacks that mimic how scammers dodge keyword filters.

Used (1) to add realistic noise to the synthetic starter dataset and (2) by
scripts/07_evasion_test.py to measure how much a trained model degrades.
Every attack takes (text, rng) where rng is a random.Random instance.
"""
import random
import re

from .text_utils import KEYWORDS

_LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
_HOMO = {"a": "\u0430", "e": "\u0435", "o": "\u043e", "p": "\u0440", "c": "\u0441", "x": "\u0445", "y": "\u0443", "i": "\u0456"}
_WORD = re.compile(r"[A-Za-z]{3,}")


def _target_spans(text: str, rng: random.Random, p: float = 0.7):
    """Pick the words to disguise: scam-style keywords first, otherwise a couple of long words."""
    words = list(_WORD.finditer(text))
    keys = [m for m in words if m.group(0).lower() in KEYWORDS]
    if keys:
        return [m for m in keys if rng.random() < p] or [rng.choice(keys)]
    longer = [m for m in words if len(m.group(0)) >= 4]
    return rng.sample(longer, k=min(2, len(longer))) if longer else []


def _apply(text: str, spans, fn) -> str:
    out, last = [], 0
    for m in sorted(spans, key=lambda m: m.start()):
        out.append(text[last:m.start()])
        out.append(fn(m.group(0)))
        last = m.end()
    out.append(text[last:])
    return "".join(out)


def leetspeak(text: str, rng: random.Random) -> str:
    def f(w):
        chars = [(_LEET[c.lower()] if c.lower() in _LEET and rng.random() < 0.7 else c) for c in w]
        return "".join(chars)
    return _apply(text, _target_spans(text, rng), f)


def spaced_letters(text: str, rng: random.Random) -> str:
    return _apply(text, _target_spans(text, rng), lambda w: " ".join(w))


def dotted_letters(text: str, rng: random.Random) -> str:
    sep = rng.choice([".", "-", "_"])
    return _apply(text, _target_spans(text, rng), lambda w: sep.join(w))


def homoglyphs(text: str, rng: random.Random) -> str:
    def f(w):
        return "".join(_HOMO[c.lower()] if c.lower() in _HOMO and rng.random() < 0.8 else c for c in w)
    return _apply(text, _target_spans(text, rng), f)


def repeated_chars(text: str, rng: random.Random) -> str:
    def f(w):
        i = rng.randrange(len(w))
        return w[:i] + w[i] * rng.randint(2, 4) + w[i + 1:]
    return _apply(text, _target_spans(text, rng), f)


def mixed(text: str, rng: random.Random) -> str:
    for fn in rng.sample([leetspeak, homoglyphs, repeated_chars, dotted_letters], k=2):
        text = fn(text, rng)
    return text


ATTACKS = {
    "leetspeak": leetspeak,
    "spaced_letters": spaced_letters,
    "dotted_letters": dotted_letters,
    "homoglyphs": homoglyphs,
    "repeated_chars": repeated_chars,
    "mixed": mixed,
}


def random_obfuscate(text: str, rng: random.Random) -> str:
    return rng.choice(list(ATTACKS.values()))(text, rng)
