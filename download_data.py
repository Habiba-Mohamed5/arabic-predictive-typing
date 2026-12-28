"""Fetch the two corpora and record what was fetched.

Neither corpus is redistributed in this repository: Tashkeela's card states no
license, and the tweet corpus is better used from its own source than from a copy
here. This script brings both down, splits them the way train.py expects, and
writes a sha256 for each file so a later run can be checked.

    python download_data.py
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"

TWEETS = ("https://huggingface.co/datasets/amgadhasan/arabic_tweets_dialects"
          "/resolve/main/data/train-00000-of-00001.parquet")
PROSE = ("https://huggingface.co/datasets/arbml/tashkeela"
         "/resolve/main/data/dev-00000-of-00001-17ed3ba16276561e.parquet")

FILES = {"tweets_raw.parquet": TWEETS, "prose_raw.parquet": PROSE}


def fetch(name: str, url: str) -> dict:
    target = DATA / name
    if not target.exists():
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(url, target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"{name}: {target.stat().st_size / 1e6:.1f} MB  sha256 {digest[:16]}...")
    return {"name": name, "url": url, "sha256": digest}


def main() -> None:
    DATA.mkdir(exist_ok=True)
    manifest = [fetch(name, url) for name, url in FILES.items()]

    tweets = pd.read_parquet(DATA / "tweets_raw.parquet")
    text_column = next(c for c in ("text", "tweet", "Tweet") if c in tweets.columns)
    tweets = tweets.rename(columns={text_column: "text"})[["text"]].dropna()
    tweets = tweets[tweets.text.str.contains(r"[\u0621-\u064A]")].reset_index(drop=True)
    # Same split as the dialect project: 70/15/15 by row order, seed 42.
    order = tweets.sample(frac=1.0, random_state=42).index
    tweets = tweets.loc[order].reset_index(drop=True)
    n = len(tweets)
    split = ["train"] * int(n * 0.70) + ["dev"] * int(n * 0.15)
    split += ["test"] * (n - len(split))
    tweets["split"] = split
    tweets.to_parquet(DATA / "tweets.parquet", index=False)

    prose = pd.read_parquet(DATA / "prose_raw.parquet")[["text"]]
    prose.to_parquet(DATA / "prose.parquet", index=False)

    print(f"tweets: {n} rows, {tweets.split.value_counts().to_dict()}")
    print(f"prose: {len(prose)} lines")
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
