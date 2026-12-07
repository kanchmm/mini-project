"""Merge 100k random marketplace reviews with binary Women's Clothing domain reviews from SQLite."""

import csv
import random
import sqlite3
from pathlib import Path

from config import Config
from ml.preprocessor import preprocess_text


def merge_domain_dataset(
    csv_path: Path = Config.DATASET_PATH,
    db_path: Path = Config.DATABASE_PATH,
) -> int:
    """
    Combine the existing 100k natural CSV dataset with binary-rated (1,2,4,5)
    uploaded domain reviews in SQLite, deduplicate by original_text, and shuffle.
    """
    rows = []
    seen = set()

    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                txt = str(r.get("original_text") or "").strip()
                if not txt or txt in seen:
                    continue
                seen.add(txt)
                rows.append(
                    {
                        "id": 0,
                        "platform": r.get("platform", "Amazon"),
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

    added_domain = 0
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        csv_rows = conn.execute(
            """
            SELECT platform, category, product_name, rating, original_text, cleaned_text, source_type
            FROM reviews
            WHERE source_type = 'CSV Upload' AND rating IN (1.0, 2.0, 4.0, 5.0)
            """
        ).fetchall()
        conn.close()

        for r in csv_rows:
            txt = str(r["original_text"] or "").strip()
            if not txt or txt in seen:
                continue
            rating_val = float(r["rating"])
            label = 1 if rating_val >= 4.0 else 0
            sentiment = "Positive" if label == 1 else "Negative"
            cleaned = str(r["cleaned_text"] or "").strip() or preprocess_text(txt)
            if len(cleaned.split()) < 2:
                continue
            seen.add(txt)
            rows.append(
                {
                    "id": 0,
                    "platform": r["platform"] or "Fashion Store",
                    "category": r["category"] or "Women's Clothing",
                    "product_name": r["product_name"] or "Apparel Item",
                    "rating": rating_val,
                    "original_text": txt,
                    "cleaned_text": cleaned,
                    "sentiment": sentiment,
                    "label": label,
                    "source_type": "Women's Clothing Domain",
                }
            )
            added_domain += 1

    random.SystemRandom().shuffle(rows)
    for idx, row in enumerate(rows, start=1):
        row["id"] = idx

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
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    pos = sum(1 for r in rows if r["label"] == 1)
    neg = len(rows) - pos
    print(
        f"Merged dataset: {len(rows)} total rows (+{added_domain} domain rows) | "
        f"{pos} Pos ({pos*100/max(1,len(rows)):.1f}%) / {neg} Neg ({neg*100/max(1,len(rows)):.1f}%)"
    )
    return len(rows)


if __name__ == "__main__":
    merge_domain_dataset()
