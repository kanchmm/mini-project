"""Stream 100,000 real e-commerce reviews randomly without artificial class quotas."""

import csv
import json
import random
from pathlib import Path
from typing import Dict, List

import requests

from config import Config
from ml.preprocessor import preprocess_text

HF_BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories"

CATEGORY_SOURCES = [
    ("Cell_Phones_and_Accessories.jsonl", "Electronics", 50000),
    ("Amazon_Fashion.jsonl", "Fashion", 50000),
    ("Appliances.jsonl", "Home & Appliances", 50000),
    ("All_Beauty.jsonl", "Beauty & Care", 50000),
]

TRIVIAL_TITLES = {
    "five stars", "four stars", "three stars", "two stars", "one star",
    "5 stars", "4 stars", "3 stars", "2 stars", "1 star",
}


def fetch_and_build_large_dataset(
    out_csv: Path = Config.DATASET_PATH,
    total_target: int = 100000,
) -> int:
    """
    Stream real verified product reviews across 4 e-commerce categories with NO
    artificial positive/negative quotas, randomly sample 100,000 reviews from the
    collected pool, shuffle randomly, preprocess text, and write to CSV.
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pool: List[Dict[str, object]] = []
    seen_texts = set()

    for filename, category, pool_limit in CATEGORY_SOURCES:
        collected_cat = 0
        url = f"{HF_BASE}/{filename}"
        print(f"Streaming natural pool from {filename} ({category}, up to {pool_limit} rows)...", flush=True)

        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                if collected_cat >= pool_limit:
                    break
                try:
                    item = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue

                rating = item.get("rating")
                if rating is None:
                    continue
                try:
                    rating_val = float(rating)
                except (TypeError, ValueError):
                    continue

                if rating_val >= 4.0:
                    sentiment = "Positive"
                    label = 1
                elif rating_val <= 2.0:
                    sentiment = "Negative"
                    label = 0
                else:
                    continue

                title = str(item.get("title") or "").strip()
                body = str(item.get("text") or "").strip()
                if not body:
                    continue

                if title and title.lower() not in TRIVIAL_TITLES:
                    full_text = f"{title}. {body}"
                else:
                    full_text = body

                full_text = " ".join(full_text.split())
                if len(full_text) < 20 or len(full_text) > 750:
                    continue
                if full_text in seen_texts:
                    continue

                cleaned = preprocess_text(full_text)
                if len(cleaned.split()) < 3:
                    continue

                seen_texts.add(full_text)
                asin = str(item.get("asin") or "").strip()
                product_label = f"{category} Item ({asin})" if asin else f"Amazon {category} Product"

                pool.append(
                    {
                        "id": 0,
                        "platform": "Amazon",
                        "category": category,
                        "product_name": product_label,
                        "rating": rating_val,
                        "original_text": full_text,
                        "cleaned_text": cleaned,
                        "sentiment": sentiment,
                        "label": label,
                        "source_type": "Amazon 2023 Benchmark",
                    }
                )
                collected_cat += 1

        print(f"  -> Streamed {collected_cat} natural reviews from {filename}", flush=True)

    sys_rng = random.SystemRandom()
    if len(pool) > total_target:
        selected = sys_rng.sample(pool, total_target)
    else:
        selected = pool
        sys_rng.shuffle(selected)

    sys_rng.shuffle(selected)
    for idx, row in enumerate(selected, start=1):
        row["id"] = idx

    pos_count = sum(1 for r in selected if r["label"] == 1)
    neg_count = len(selected) - pos_count

    fieldnames = [
        "id",
        "platform",
        "category",
        "product_name",
        "rating",
        "original_text",
        "cleaned_text",
        "sentiment",
        "label",
        "source_type",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)

    print(
        f"Saved {len(selected)} randomly sampled reviews "
        f"({pos_count} Pos [{pos_count*100/max(1,len(selected)):.1f}%] / "
        f"{neg_count} Neg [{neg_count*100/max(1,len(selected)):.1f}%]) to {out_csv}",
        flush=True,
    )
    return len(selected)


if __name__ == "__main__":
    fetch_and_build_large_dataset()
