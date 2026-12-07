"""
Download "zeroshot/twitter-financial-news-sentiment" from Hugging Face. This
is a real labelled financial-headline dataset with about
12k finance news tweets labelled Bearish / Bullish / Neutral. A cashtag
($AAPL) is detected using regex and used as the ticker column; tweets without
one get the placeholder ticker MKT (general market news).
The data is written in data/headlines.csv with columns ticker,sentiment,headline.
"""

import csv
import re
from pathlib import Path

from datasets import load_dataset

LABEL_MAP = {
    0: "negative",
    1: "positive",
    2: "neutral",
}  # 0=Bearish, 1=Bullish, 2=Neutral
NO_TICKER = "MKT"  # used when a tweet has no $cashtag
CASHTAG = re.compile(r"\$([A-Z]{1,5})\b")
URL = re.compile(r"https?://\S+")


def main(out="data/headlines.csv"):
    ds = load_dataset("zeroshot/twitter-financial-news-sentiment")
    kept = 0
    Path(out).parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "sentiment", "headline"])
        for split in ds.values():
            for ex in split:
                if ex["label"] not in LABEL_MAP:
                    continue
                m = CASHTAG.search(ex["text"])
                ticker = m.group(1) if m else NO_TICKER
                headline = URL.sub("", ex["text"]).strip()
                if not headline:
                    continue  # tweet was only a link
                w.writerow([ticker, LABEL_MAP[ex["label"]], headline])
                kept += 1
    print(f"wrote {kept} headlines to {out}")


if __name__ == "__main__":
    main()
