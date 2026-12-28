"""Prune each model down to something a browser can hold, as one JS file.

The page lives in docs/ because GitHub Pages can only serve the repository root
or a /docs folder.

The demo cannot carry 33,000 contexts and 43,000 words, and it does not need to:
the suggestion box shows three candidates, so the contexts that matter are the
ones a person actually reaches. Trigrams and bigrams are cut to the most
frequent, words to the most frequent, and the rest fall back to the unigram list
exactly as they do in the Python model.

    python export_demo.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import joblib

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
DEMO = ROOT / "docs"   # GitHub Pages serves /docs

TRIGRAMS = 30_000
BIGRAMS = 50_000
UNIGRAMS = 3_000
ROW = 6


def pack(m) -> dict:
    tri = []
    for (a, b), row in m.tri.items():
        best = sorted(row.items(), key=lambda kv: -kv[1])[:ROW]
        tri.append([a, b, best])
    tri.sort(key=lambda item: -sum(n for _, n in item[2]))
    bi = []
    for a, row in m.bi.items():
        best = sorted(row.items(), key=lambda kv: -kv[1])[:ROW]
        bi.append([a, best])
    bi.sort(key=lambda item: -sum(n for _, n in item[1]))
    uni = [[w, n] for w, n in m.uni.most_common(UNIGRAMS)]
    return {"tri": tri[:TRIGRAMS], "bi": bi[:BIGRAMS], "uni": uni, "tokens": m.tokens}


def samples() -> dict:
    """Held-out sentences the parity check types through the shipped model."""
    tweets = pd.read_parquet(ROOT / "data" / "tweets.parquet")
    prose = pd.read_parquet(ROOT / "data" / "prose.parquet")["text"].tolist()
    return {
        "tweets": tweets[tweets.split == "test"]["text"].head(200).tolist(),
        "prose": prose[20000:20200],
    }


def main() -> None:
    out = {}
    for register in ("tweets", "prose"):
        path = MODELS / f"{register}.joblib"
        if not path.exists():
            raise SystemExit(f"missing {path}; run train.py {register} first")
        out[register] = pack(joblib.load(path))
    DEMO.mkdir(exist_ok=True)
    payload = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    (DEMO / "model.js").write_text("window.MODELS=" + payload + ";\n", encoding="utf-8")
    (DEMO / "sample.json").write_text(
        json.dumps(samples(), ensure_ascii=False) + "\n", encoding="utf-8")
    for register, data in out.items():
        print(register, "trigrams", len(data["tri"]), "bigrams", len(data["bi"]),
              "unigrams", len(data["uni"]))
    print("model.js", round((DEMO / "model.js").stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
