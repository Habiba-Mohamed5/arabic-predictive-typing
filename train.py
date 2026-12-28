"""Fit one register, score it on held-out text, write the numbers.

    python train.py tweets      # chat: her tweet corpus
    python train.py prose       # formal: Tashkeela

Each run writes reports/<register>.json. The figures and the README read those
files; nothing in the write-up is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd

import evaluate
import model

ROOT = Path(__file__).parent
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
DATA = ROOT / "data"


def load(register: str) -> tuple[list[str], list[str], str]:
    """Train and test sentences, plus a one-line description of the corpus."""
    if register == "tweets":
        frame = pd.read_parquet(DATA / "tweets.parquet")
        train = frame[frame.split == "train"]["text"].tolist()
        test = frame[frame.split == "test"]["text"].tolist()
        note = "tweets, one sentence per tweet"
    elif register == "prose":
        lines = pd.read_parquet(DATA / "prose.parquet")["text"].tolist()
        train, test = lines[:20000], lines[20000:]
        note = "Tashkeela prose, one line per passage (~59 words)"
    else:
        raise SystemExit(f"unknown register: {register}")
    return train, test, note


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("register", choices=["tweets", "prose"])
    ap.add_argument("--test-lines", type=int, default=None, help="cap the held-out set")
    args = ap.parse_args()

    started = time.time()
    train, test, note = load(args.register)
    m = model.WordModel.fit(train)
    fitted = time.time() - started

    with_context = evaluate.score(m, test, limit=args.test_lines)
    m._cache.clear()
    without_context = evaluate.score(m, test, limit=args.test_lines, context_size=0)

    results = {
        "register": args.register,
        "corpus": note,
        "train_sentences": len(train),
        "test_sentences": args.test_lines or len(test),
        "vocabulary": m.vocabulary,
        "tokens": m.tokens,
        "trigram_contexts": len(m.tri),
        "fit_seconds": round(fitted, 1),
        "with_context": with_context,
        "unigram_only": {k: without_context[k] for k in ("top1", "top3", "keystrokes_saved", "completed")},
        "wrong_top1": 1 - with_context["top1"],
    }
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    (REPORTS / f"{args.register}.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    joblib.dump(m, MODELS / f"{args.register}.joblib", compress=3)
    print(json.dumps({k: v for k, v in results.items() if k not in ("with_context",)}, indent=2))
    print("with_context:", {k: round(v, 4) if isinstance(v, float) else v for k, v in with_context.items()})


if __name__ == "__main__":
    main()
