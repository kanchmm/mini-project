"""Build an expanded ~220k+ real multi-platform review dataset (Amazon, Flipkart, Walmart, Women's Clothing)."""

import csv
import json
import random
import re
from pathlib import Path
from typing import Dict, List

from huggingface_hub import hf_hub_download
import pandas as pd
import requests

from config import Config
from ml.preprocessor import preprocess_text

ELECTRONICS_URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/"
    "raw/review_categories/Electronics.jsonl"
)

TRIVIAL_TITLES = {
    "five stars", "four stars", "three stars", "two stars", "one star",
    "5 stars", "4 stars", "3 stars", "2 stars", "1 star",
}


def _infer_flipkart_category(prod_name: str) -> str:
    low = prod_name.lower()
    if any(k in low for k in ("phone", "earbud", "earphone", "headphone", "watch", "laptop", "speaker", "usb", "cable", "power bank", "mouse", "keyboard", "tv", "camera")):
        return "Electronics"
    if any(k in low for k in ("cooler", "iron", "kettle", "mixer", "heater", "fan", "fridge", "washing", "vacuum", "bottle", "kitchen", "bedsheet")):
        return "Home & Appliances"
    if any(k in low for k in ("shirt", "kurta", "saree", "dress", "shoe", "jeans", "t-shirt", "sandal", "watch", "bag", "sunglass")):
        return "Fashion"
    return "General Merchandise"


def build_expanded_dataset(
    out_csv: Path = Config.DATASET_PATH,
    amazon_electronics_target: int = 40000,
    flipkart_target: int = 60000,
) -> int:
    rows: List[Dict[str, object]] = []
    seen_texts = set()

    # 1. Preserve existing 100k Amazon + 19.8k Women's Clothing Domain rows
    if out_csv.exists():
        print(f"Loading existing rows from {out_csv}...", flush=True)
        with out_csv.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                txt = str(r.get("original_text") or "").strip()
                if not txt or txt in seen_texts:
                    continue
                seen_texts.add(txt)
                plat = str(r.get("platform") or "Amazon").strip()
                # Normalize any smartwatch brand placed as platform earlier cleanly
                if plat.lower() not in ("amazon", "flipkart", "walmart", "csv store", "myntra", "ebay"):
                    plat = "CSV Store"
                rows.append(
                    {
                        "id": 0,
                        "platform": plat,
                        "category": r.get("category", "General"),
                        "product_name": r.get("product_name", "Product"),
                        "rating": r.get("rating", ""),
                        "original_text": txt,
                        "cleaned_text": r.get("cleaned_text") or preprocess_text(txt),
                        "sentiment": r.get("sentiment", "Positive"),
                        "label": int(r.get("label", 1)),
                        "source_type": r.get("source_type", "Amazon 2023 Benchmark"),
                    }
                )
    print(f"Base rows loaded: {len(rows)}", flush=True)

    # 2. Stream real Amazon Electronics (wearables/audio/gadgets/tech) from McAuley 2023
    elec_pool: List[Dict[str, object]] = []
    pool_limit = amazon_electronics_target * 2
    print(f"Streaming Amazon Electronics pool (up to {pool_limit} rows)...", flush=True)
    with requests.get(ELECTRONICS_URL, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            if len(elec_pool) >= pool_limit:
                break
            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError:
                continue

            try:
                rating_val = float(item.get("rating"))
            except (TypeError, ValueError):
                continue

            if rating_val >= 4.0:
                sentiment, label = "Positive", 1
            elif rating_val <= 2.0:
                sentiment, label = "Negative", 0
            else:
                continue

            title = str(item.get("title") or "").strip()
            body = str(item.get("text") or "").strip()
            if not body:
                continue
            full_text = f"{title}. {body}" if (title and title.lower() not in TRIVIAL_TITLES) else body
            full_text = " ".join(full_text.split())
            if len(full_text) < 20 or len(full_text) > 750 or full_text in seen_texts:
                continue

            cleaned = preprocess_text(full_text)
            if len(cleaned.split()) < 3:
                continue

            seen_texts.add(full_text)
            asin = str(item.get("asin") or "").strip()
            elec_pool.append(
                {
                    "id": 0,
                    "platform": "Amazon",
                    "category": "Electronics",
                    "product_name": f"Electronics Item ({asin})" if asin else "Amazon Electronics Product",
                    "rating": int(round(rating_val)),
                    "original_text": full_text,
                    "cleaned_text": cleaned,
                    "sentiment": sentiment,
                    "label": label,
                    "source_type": "Amazon 2023 Benchmark",
                }
            )

    rng = random.Random(42)
    rng.shuffle(elec_pool)
    elec_selected = elec_pool[:amazon_electronics_target]
    rows.extend(elec_selected)
    print(f"Added Amazon Electronics rows: {len(elec_selected)}", flush=True)

    # 3. Load real Indian Flipkart reviews (ml-hub/flipkart-reviews)
    print("Downloading ml-hub/flipkart-reviews...", flush=True)
    fk_csv = hf_hub_download("ml-hub/flipkart-reviews", "review_flipkart.csv", repo_type="dataset")
    df_fk = pd.read_csv(fk_csv, low_memory=False)
    fk_pool: List[Dict[str, object]] = []
    for rec in df_fk.to_dict(orient="records"):
        try:
            rate_val = float(str(rec.get("Rate", "")).strip())
        except (TypeError, ValueError):
            continue
        if rate_val >= 4.0:
            sentiment, label = "Positive", 1
        elif rate_val <= 2.0:
            sentiment, label = "Negative", 0
        else:
            continue

        rev_title = str(rec.get("Review") or "").strip()
        rev_body = str(rec.get("Summary") or "").strip()
        if rev_title.lower() in ("nan", "none"):
            rev_title = ""
        if rev_body.lower() in ("nan", "none"):
            rev_body = ""
        if not rev_body and not rev_title:
            continue
        if rev_title and rev_body and rev_title.lower() != rev_body.lower():
            full_text = f"{rev_title.rstrip('.!?')}. {rev_body}"
        else:
            full_text = rev_body or rev_title
        full_text = " ".join(full_text.split())
        if len(full_text) < 12 or len(full_text) > 750 or full_text in seen_texts:
            continue

        cleaned = preprocess_text(full_text)
        if len(cleaned.split()) < 2:
            continue

        seen_texts.add(full_text)
        prod_name = re.sub(r"\?{2,}", " ", str(rec.get("product_name") or "Flipkart Product"))
        prod_name = re.sub(r"\s+", " ", prod_name).strip()[:90] or "Flipkart Product"

        fk_pool.append(
            {
                "id": 0,
                "platform": "Flipkart",
                "category": _infer_flipkart_category(prod_name),
                "product_name": prod_name,
                "rating": int(round(rate_val)),
                "original_text": full_text,
                "cleaned_text": cleaned,
                "sentiment": sentiment,
                "label": label,
                "source_type": "Flipkart Benchmark",
            }
        )

    rng.shuffle(fk_pool)
    fk_selected = fk_pool[:flipkart_target]
    rows.extend(fk_selected)
    print(f"Added Flipkart rows: {len(fk_selected)} (from {len(fk_pool)} unique clean)", flush=True)

    # 4. Load real Walmart reviews (crawlfeeds/walmart-reviews-dataset)
    print("Downloading crawlfeeds/walmart-reviews-dataset...", flush=True)
    wm_json = hf_hub_download(
        "crawlfeeds/walmart-reviews-dataset",
        "walmart_reviews_data_in_json_format.json",
        repo_type="dataset",
    )
    with open(wm_json, "r", encoding="utf-8") as fh:
        wm_items = json.load(fh)
    wm_added = 0
    for item in wm_items:
        try:
            r_val = float(item.get("rating"))
        except (TypeError, ValueError):
            continue
        if r_val >= 4.0:
            sentiment, label = "Positive", 1
        elif r_val <= 2.0:
            sentiment, label = "Negative", 0
        else:
            continue
        t = str(item.get("review_title") or "").strip()
        d = str(item.get("description") or "").strip()
        if not t and not d:
            continue
        full_text = f"{t.rstrip('.!?')}. {d}" if (t and d and t.lower() != d.lower()) else (d or t)
        full_text = " ".join(full_text.split())
        if len(full_text) < 12 or len(full_text) > 750 or full_text in seen_texts:
            continue
        cleaned = preprocess_text(full_text)
        if len(cleaned.split()) < 2:
            continue
        seen_texts.add(full_text)
        prod_name = str(item.get("name") or "Walmart Product").strip()[:90]
        rows.append(
            {
                "id": 0,
                "platform": "Walmart",
                "category": "General Merchandise",
                "product_name": prod_name,
                "rating": int(round(r_val)),
                "original_text": full_text,
                "cleaned_text": cleaned,
                "sentiment": sentiment,
                "label": label,
                "source_type": "Walmart Benchmark",
            }
        )
        wm_added += 1
    print(f"Added Walmart rows: {wm_added}", flush=True)

    # Shuffle and assign sequential IDs
    random.SystemRandom().shuffle(rows)
    for idx, row in enumerate(rows, start=1):
        row["id"] = idx

    fieldnames = [
        "id", "platform", "category", "product_name", "rating",
        "original_text", "cleaned_text", "sentiment", "label", "source_type",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    pos = sum(1 for r in rows if int(r["label"]) == 1)
    neg = len(rows) - pos
    print(
        f"FINAL EXPANDED DATASET: {len(rows)} rows | {pos} Pos ({pos*100/len(rows):.1f}%) / "
        f"{neg} Neg ({neg*100/len(rows):.1f}%)",
        flush=True,
    )
    return len(rows)


if __name__ == "__main__":
    build_expanded_dataset()
