"""SQLite persistence layer: schema initialization, fast chunked seeding, and SQL analytics."""

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import Config
from ml.dataset import ensure_dataset_csv
from ml.insights import analyze_aspect_sentiments, assess_review_quality, detect_rating_mismatch

ASPECT_COLUMNS = {
    "Battery": "asp_battery",
    "Quality": "asp_quality",
    "Delivery": "asp_delivery",
    "Price": "asp_price",
    "Durability": "asp_durability",
    "Support": "asp_support",
}


def _aspect_code(aspects: Dict[str, Any], name: str) -> int:
    info = aspects.get(name, {})
    if not info.get("mentioned"):
        return 0
    sent = info.get("sentiment")
    if sent == "Positive":
        return 1
    if sent == "Negative":
        return -1
    return 2


_INITIALIZED_DB_KEYS: set[tuple[str, int]] = set()
_ANALYTICS_LOCK = threading.Lock()
_ANALYTICS_CACHE: Dict[tuple[str, int], Dict[str, Any]] = {}


def _db_cache_key(db_path: Optional[Path] = None) -> Optional[tuple[str, int]]:
    target = Path(db_path or Config.DATABASE_PATH)
    try:
        if target.exists():
            return (str(target.resolve()), int(target.stat().st_ino))
    except OSError:
        pass
    return None


def invalidate_analytics_cache(db_path: Optional[Path] = None) -> None:
    target = Path(db_path or Config.DATABASE_PATH)
    resolved = str(target.resolve())
    with _ANALYTICS_LOCK:
        stale = [k for k in _ANALYTICS_CACHE if k[0] == resolved]
        for k in stale:
            _ANALYTICS_CACHE.pop(k, None)


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target = Path(db_path or Config.DATABASE_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=30.0)
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Create SQLite tables and indexes if they do not exist."""
    target = Path(db_path or Config.DATABASE_PATH)
    resolved = str(target.resolve())
    if target.exists():
        try:
            key = (resolved, int(target.stat().st_ino))
            if key in _INITIALIZED_DB_KEYS:
                return
        except OSError:
            pass

    with get_connection(target) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                platform TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'General',
                product_name TEXT NOT NULL,
                product_id TEXT NOT NULL DEFAULT '',
                product_url TEXT NOT NULL DEFAULT '',
                rating REAL DEFAULT NULL,
                original_text TEXT NOT NULL,
                cleaned_text TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                label INTEGER NOT NULL,
                confidence REAL NOT NULL,
                aspects_json TEXT NOT NULL,
                is_low_quality INTEGER NOT NULL DEFAULT 0,
                quality_badge TEXT NOT NULL DEFAULT 'Verified Text Quality',
                is_rating_mismatch INTEGER NOT NULL DEFAULT 0,
                mismatch_note TEXT NOT NULL DEFAULT '',
                source_type TEXT NOT NULL DEFAULT 'Multi-Platform Demo',
                asp_battery INTEGER NOT NULL DEFAULT 0,
                asp_quality INTEGER NOT NULL DEFAULT 0,
                asp_delivery INTEGER NOT NULL DEFAULT 0,
                asp_price INTEGER NOT NULL DEFAULT 0,
                asp_durability INTEGER NOT NULL DEFAULT 0,
                asp_support INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        # Ensure columns exist on legacy DB files
        existing_cols = {
            r["name"] for r in conn.execute("PRAGMA table_info(reviews)").fetchall()
        }
        for col_name in ASPECT_COLUMNS.values():
            if col_name not in existing_cols:
                conn.execute(
                    f"ALTER TABLE reviews ADD COLUMN {col_name} INTEGER NOT NULL DEFAULT 0"
                )
        added_mismatch_col = False
        if "is_rating_mismatch" not in existing_cols:
            conn.execute(
                "ALTER TABLE reviews ADD COLUMN is_rating_mismatch INTEGER NOT NULL DEFAULT 0"
            )
            added_mismatch_col = True
        if "mismatch_note" not in existing_cols:
            conn.execute(
                "ALTER TABLE reviews ADD COLUMN mismatch_note TEXT NOT NULL DEFAULT ''"
            )
        if added_mismatch_col:
            conn.execute(
                """
                UPDATE reviews
                SET is_rating_mismatch = 1,
                    mismatch_note = CASE
                        WHEN rating <= 2.0 AND asp_delivery = -1 AND asp_quality = 1
                            THEN 'Logistics Issue Only (Product Quality Positive)'
                        WHEN rating >= 4.0 AND sentiment = 'Negative'
                            THEN 'Rating-Text Mismatch (High Rating vs Negative Review Text)'
                        ELSE 'Rating-Text Mismatch (Low Rating vs Positive Review Text)'
                    END
                WHERE rating IS NOT NULL AND (
                    (rating <= 2.0 AND asp_delivery = -1 AND asp_quality = 1)
                    OR (rating >= 4.0 AND sentiment = 'Negative' AND confidence >= 65.0)
                    OR (rating <= 2.0 AND sentiment = 'Positive' AND confidence >= 65.0)
                )
                """
            )

        # Clean up legacy catalog uploads only if any still exist (avoids write lock on reads)
        legacy_brands = (
            "fire-boltt", "noise", "garmin", "pebble", "zebronics", "samsung",
            "boat", "apple", "fossil", "dizo", "gizmore", "fitbit", "huawei",
            "amazfit", "honor", "ambrane", "crossbeats", "hammer",
        )
        placeholders = ",".join("?" for _ in legacy_brands)
        has_legacy = conn.execute(
            f"SELECT 1 FROM reviews WHERE source_type = 'CSV Upload' AND LOWER(platform) IN ({placeholders}) LIMIT 1",
            legacy_brands,
        ).fetchone()
        if has_legacy:
            conn.execute(
                f"UPDATE reviews SET platform = 'CSV Store' WHERE source_type = 'CSV Upload' AND LOWER(platform) IN ({placeholders})",
                legacy_brands,
            )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS url_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                normalized_url TEXT UNIQUE NOT NULL,
                domain TEXT NOT NULL,
                platform TEXT NOT NULL,
                product_id TEXT NOT NULL,
                product_name TEXT NOT NULL,
                category TEXT NOT NULL,
                data_mode TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reviews_platform ON reviews(platform)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reviews_sentiment ON reviews(sentiment)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reviews_source ON reviews(source_type)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reviews_quality ON reviews(is_low_quality)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reviews_mismatch ON reviews(is_rating_mismatch)")
        conn.commit()
    try:
        if target.exists():
            _INITIALIZED_DB_KEYS.add((resolved, int(target.stat().st_ino)))
    except OSError:
        pass


def seed_database(
    db_path: Optional[Path] = None,
    dataset_path: Optional[Path] = None,
    force: bool = False,
) -> int:
    """Seed SQLite with the preloaded imbalanced multi-platform dataset in fast chunks."""
    init_db(db_path)
    csv_path = dataset_path or Config.DATASET_PATH

    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT COUNT(*) AS cnt FROM reviews").fetchone()["cnt"]
        if existing > 0 and not force:
            return int(existing)
        if force:
            conn.execute("DELETE FROM reviews")
            conn.commit()

        rows = ensure_dataset_csv(csv_path)
        now_iso = datetime.now(timezone.utc).isoformat()
        insert_sql = """
            INSERT INTO reviews (
                platform, category, product_name, product_id, product_url, rating,
                original_text, cleaned_text, sentiment, label, confidence,
                aspects_json, is_low_quality, quality_badge, is_rating_mismatch, mismatch_note, source_type,
                asp_battery, asp_quality, asp_delivery, asp_price, asp_durability, asp_support,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        chunk_size = 5000
        total_inserted = 0
        payload = []
        for row in rows:
            orig = str(row["original_text"])
            sentiment = str(row["sentiment"])
            aspects = analyze_aspect_sentiments(orig, overall_sentiment=sentiment)
            quality = assess_review_quality(orig)
            confidence = 92.5 if sentiment == "Positive" else 89.0
            rating_val = float(row["rating"]) if row.get("rating") is not None else None
            mismatch = detect_rating_mismatch(rating_val, sentiment, confidence, aspects)
            payload.append(
                (
                    str(row["platform"]),
                    str(row["category"]),
                    str(row["product_name"]),
                    "",
                    "",
                    rating_val,
                    orig,
                    str(row["cleaned_text"]),
                    sentiment,
                    int(row["label"]),
                    confidence,
                    json.dumps(aspects),
                    1 if quality["is_low_quality"] else 0,
                    str(quality["badge"]),
                    1 if mismatch["is_mismatch"] else 0,
                    str(mismatch["note"]),
                    str(row.get("source_type", "Multi-Platform Demo")),
                    _aspect_code(aspects, "Battery"),
                    _aspect_code(aspects, "Quality"),
                    _aspect_code(aspects, "Delivery"),
                    _aspect_code(aspects, "Price"),
                    _aspect_code(aspects, "Durability"),
                    _aspect_code(aspects, "Support"),
                    now_iso,
                )
            )
            if len(payload) >= chunk_size:
                conn.executemany(insert_sql, payload)
                total_inserted += len(payload)
                payload.clear()

        if payload:
            conn.executemany(insert_sql, payload)
            total_inserted += len(payload)

        conn.commit()
        invalidate_analytics_cache(db_path)
        return total_inserted


def _extract_mismatch_fields(record: Dict[str, Any]) -> tuple[int, str]:
    mismatch = record.get("rating_mismatch")
    if isinstance(mismatch, dict):
        return (1 if mismatch.get("is_mismatch") else 0, str(mismatch.get("note", "")))
    if "is_rating_mismatch" in record:
        return (1 if record.get("is_rating_mismatch") else 0, str(record.get("mismatch_note", "")))
    computed = detect_rating_mismatch(
        record.get("rating"),
        str(record.get("sentiment", "")),
        float(record.get("confidence", 0.0)),
        record.get("aspects"),
    )
    return (1 if computed["is_mismatch"] else 0, str(computed["note"]))


def insert_review_record(
    record: Dict[str, Any], db_path: Optional[Path] = None
) -> int:
    """Persist a single analyzed review into SQLite."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    aspects = record.get("aspects", {})
    mismatch_flag, mismatch_note = _extract_mismatch_fields(record)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO reviews (
                platform, category, product_name, product_id, product_url, rating,
                original_text, cleaned_text, sentiment, label, confidence,
                aspects_json, is_low_quality, quality_badge, is_rating_mismatch, mismatch_note, source_type,
                asp_battery, asp_quality, asp_delivery, asp_price, asp_durability, asp_support,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.get("platform", "Custom Store"),
                record.get("category", "General"),
                record.get("product_name", "Analyzed Product"),
                record.get("product_id", ""),
                record.get("product_url", ""),
                record.get("rating"),
                record["original_text"],
                record["cleaned_text"],
                record["sentiment"],
                int(record["label"]),
                float(record["confidence"]),
                json.dumps(aspects),
                1 if record.get("quality", {}).get("is_low_quality") else 0,
                record.get("quality", {}).get("badge", "Verified Text Quality"),
                mismatch_flag,
                mismatch_note,
                record.get("source_type", "Live Prediction"),
                _aspect_code(aspects, "Battery"),
                _aspect_code(aspects, "Quality"),
                _aspect_code(aspects, "Delivery"),
                _aspect_code(aspects, "Price"),
                _aspect_code(aspects, "Durability"),
                _aspect_code(aspects, "Support"),
                now_iso,
            ),
        )
        conn.commit()
        invalidate_analytics_cache(db_path)
        return int(cur.lastrowid)


def insert_reviews_bulk(
    records: List[Dict[str, Any]], db_path: Optional[Path] = None
) -> int:
    """Persist multiple analyzed reviews into SQLite in a single transaction."""
    if not records:
        return 0
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    payload = []
    for r in records:
        aspects = r.get("aspects", {})
        mismatch_flag, mismatch_note = _extract_mismatch_fields(r)
        payload.append(
            (
                r.get("platform", "CSV Store"),
                r.get("category", "General"),
                r.get("product_name", "Uploaded Product"),
                r.get("product_id", ""),
                r.get("product_url", ""),
                r.get("rating"),
                r["original_text"],
                r["cleaned_text"],
                r["sentiment"],
                int(r["label"]),
                float(r["confidence"]),
                json.dumps(aspects),
                1 if r.get("quality", {}).get("is_low_quality") else 0,
                r.get("quality", {}).get("badge", "Verified Text Quality"),
                mismatch_flag,
                mismatch_note,
                r.get("source_type", "CSV Upload"),
                _aspect_code(aspects, "Battery"),
                _aspect_code(aspects, "Quality"),
                _aspect_code(aspects, "Delivery"),
                _aspect_code(aspects, "Price"),
                _aspect_code(aspects, "Durability"),
                _aspect_code(aspects, "Support"),
                now_iso,
            )
        )
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO reviews (
                platform, category, product_name, product_id, product_url, rating,
                original_text, cleaned_text, sentiment, label, confidence,
                aspects_json, is_low_quality, quality_badge, is_rating_mismatch, mismatch_note, source_type,
                asp_battery, asp_quality, asp_delivery, asp_price, asp_durability, asp_support,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        conn.commit()
    invalidate_analytics_cache(db_path)
    return len(payload)


def insert_live_reviews_dedup(
    records: List[Dict[str, Any]], product_id: str, db_path: Optional[Path] = None
) -> int:
    """Persist live API reviews into SQLite, skipping duplicates for the same product_id."""
    if not records:
        return 0
    init_db(db_path)
    with get_connection(db_path) as conn:
        existing = {
            r["original_text"]
            for r in conn.execute(
                "SELECT original_text FROM reviews WHERE product_id = ?",
                (product_id,),
            ).fetchall()
        }
    fresh = [r for r in records if r["original_text"] not in existing]
    if not fresh:
        return 0
    return insert_reviews_bulk(fresh, db_path=db_path)


def insert_csv_reviews_dedup(
    records: List[Dict[str, Any]], db_path: Optional[Path] = None
) -> int:
    """Persist CSV Upload reviews into SQLite while skipping exact already-stored duplicates."""
    if not records:
        return 0
    init_db(db_path)
    with get_connection(db_path) as conn:
        existing = {
            (r["original_text"], r["product_url"])
            for r in conn.execute(
                "SELECT original_text, product_url FROM reviews WHERE source_type = 'CSV Upload'"
            ).fetchall()
        }
    fresh = []
    seen_in_batch = set()
    for r in records:
        key = (r["original_text"], r.get("product_url", ""))
        if key not in existing and key not in seen_in_batch:
            fresh.append(r)
            seen_in_batch.add(key)
    if not fresh:
        return 0
    return insert_reviews_bulk(fresh, db_path=db_path)


def record_url_analysis(
    parsed_url: Dict[str, Any], data_mode: str, db_path: Optional[Path] = None
) -> None:
    """Save or update analyzed URL metadata."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO url_analyses (
                normalized_url, domain, platform, product_id, product_name, category, data_mode, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(normalized_url) DO UPDATE SET
                data_mode = excluded.data_mode,
                created_at = excluded.created_at
            """,
            (
                parsed_url["normalized_url"],
                parsed_url["domain"],
                parsed_url["platform"],
                parsed_url["product_id"],
                parsed_url["product_name"],
                parsed_url["inferred_category"],
                data_mode,
                now_iso,
            ),
        )
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    try:
        d["aspects"] = json.loads(d.pop("aspects_json", None) or "{}")
    except (json.JSONDecodeError, TypeError):
        d["aspects"] = {}
    d["is_low_quality"] = bool(d.get("is_low_quality", 0))
    mismatch_flag = bool(d.get("is_rating_mismatch", 0))
    mismatch_note = str(d.get("mismatch_note") or "")
    d["is_rating_mismatch"] = mismatch_flag
    d["mismatch_note"] = mismatch_note
    d["rating_mismatch"] = {
        "has_rating": d.get("rating") is not None,
        "is_mismatch": mismatch_flag,
        "note": mismatch_note,
    }
    return d


def query_reviews(
    platform: Optional[str] = None,
    sentiment: Optional[str] = None,
    source_type: Optional[str] = None,
    search: Optional[str] = None,
    quality_only: Optional[bool] = None,
    mismatch_only: Optional[bool] = None,
    limit: int = 100,
    offset: int = 0,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Query filtered reviews from SQLite with pagination metadata."""
    init_db(db_path)
    clauses: List[str] = []
    params: List[Any] = []

    if platform and platform.lower() != "all":
        clauses.append("LOWER(platform) = LOWER(?)")
        params.append(platform)
    if sentiment and sentiment.lower() != "all":
        clauses.append("LOWER(sentiment) = LOWER(?)")
        params.append(sentiment)
    if source_type and source_type.lower() != "all":
        clauses.append("LOWER(source_type) = LOWER(?)")
        params.append(source_type)
    if quality_only is True:
        clauses.append("is_low_quality = 1")
    if mismatch_only is True:
        clauses.append("is_rating_mismatch = 1")
    if search:
        clauses.append("(LOWER(original_text) LIKE ? OR LOWER(product_name) LIKE ? OR LOWER(platform) LIKE ?)")
        pattern = f"%{search.lower()}%"
        params.extend([pattern, pattern, pattern])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with get_connection(db_path) as conn:
        if where_sql:
            total = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM reviews {where_sql}", params
            ).fetchone()["cnt"]
        else:
            total = None
        rows = conn.execute(
            f"""
            SELECT * FROM reviews {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            params + [limit, offset],
        ).fetchall()

    cached_analytics = get_dashboard_analytics(db_path=db_path)
    if total is None:
        total = cached_analytics["total_reviews"]
    platforms = sorted(
        p["platform"] for p in cached_analytics.get("platform_breakdown", [])
    )
    sources = sorted(cached_analytics.get("source_breakdown", {}).keys())

    return {
        "total": int(total),
        "reviews": [_row_to_dict(r) for r in rows],
        "platforms": platforms,
        "sources": sources,
    }


def find_reviews_for_url(
    parsed_url: Dict[str, Any], db_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Look up cached reviews for an exact product URL / ID first; if none exist,
    return verified Multi-Platform Demo reviews matching platform/category without
    fabricating live scraped reviews.
    """
    init_db(db_path)
    with get_connection(db_path) as conn:
        cached = conn.execute(
            """
            SELECT * FROM reviews
            WHERE (product_url != '' AND product_url = ?)
               OR (product_id != '' AND product_id = ? AND LOWER(platform) = LOWER(?))
            ORDER BY id DESC
            LIMIT 25
            """,
            (
                parsed_url["normalized_url"],
                parsed_url["product_id"],
                parsed_url["platform"],
            ),
        ).fetchall()

        if cached:
            return {
                "data_mode": "Cached",
                "mode_reason": (
                    f"Loaded {len(cached)} cached review(s) previously stored in SQLite for this "
                    f"{parsed_url['platform']} product ({parsed_url['product_id']})."
                ),
                "reviews": [_row_to_dict(r) for r in cached],
            }

        demo_rows = conn.execute(
            """
            SELECT * FROM reviews
            WHERE LOWER(platform) = LOWER(?) AND LOWER(category) = LOWER(?)
            ORDER BY id DESC LIMIT 12
            """,
            (parsed_url["platform"], parsed_url["inferred_category"]),
        ).fetchall()

        if len(demo_rows) < 6:
            demo_rows = conn.execute(
                """
                SELECT * FROM reviews
                WHERE LOWER(platform) = LOWER(?) OR LOWER(category) = LOWER(?)
                ORDER BY CASE WHEN LOWER(platform) = LOWER(?) THEN 0 ELSE 1 END, id DESC
                LIMIT 12
                """,
                (
                    parsed_url["platform"],
                    parsed_url["inferred_category"],
                    parsed_url["platform"],
                ),
            ).fetchall()

        if not demo_rows:
            demo_rows = conn.execute(
                "SELECT * FROM reviews ORDER BY id DESC LIMIT 12"
            ).fetchall()

        return {
            "data_mode": "Multi-Platform Demo",
            "mode_reason": (
                f"Live e-commerce scraping is not fabricated for external sites like {parsed_url['platform']}. "
                f"Showing {len(demo_rows)} verified Multi-Platform Demo dataset reviews matched to "
                f"{parsed_url['platform']} / {parsed_url['inferred_category']}. Upload a CSV or submit a review "
                "to cache real reviews for this URL."
            ),
            "reviews": [_row_to_dict(r) for r in demo_rows],
        }


def get_dashboard_analytics(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute aggregated KPIs, platform breakdown, aspect breakdown, and source counts (cached until DB writes)."""
    init_db(db_path)
    cache_key = _db_cache_key(db_path)
    if cache_key is not None:
        with _ANALYTICS_LOCK:
            cached = _ANALYTICS_CACHE.get(cache_key)
            if cached is not None:
                return dict(cached)

    with get_connection(db_path) as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_reviews,
                COALESCE(SUM(CASE WHEN sentiment = 'Positive' THEN 1 ELSE 0 END), 0) AS positive_count,
                COALESCE(SUM(CASE WHEN sentiment = 'Negative' THEN 1 ELSE 0 END), 0) AS negative_count,
                COALESCE(SUM(CASE WHEN is_low_quality = 1 THEN 1 ELSE 0 END), 0) AS low_quality_count,
                COALESCE(SUM(CASE WHEN is_rating_mismatch = 1 THEN 1 ELSE 0 END), 0) AS rating_mismatch_count,
                COALESCE(AVG(confidence), 0.0) AS avg_confidence,
                COALESCE(SUM(CASE WHEN asp_battery = 1 THEN 1 ELSE 0 END), 0) AS bat_pos,
                COALESCE(SUM(CASE WHEN asp_battery = -1 THEN 1 ELSE 0 END), 0) AS bat_neg,
                COALESCE(SUM(CASE WHEN asp_battery = 2 THEN 1 ELSE 0 END), 0) AS bat_neu,
                COALESCE(SUM(CASE WHEN asp_quality = 1 THEN 1 ELSE 0 END), 0) AS qual_pos,
                COALESCE(SUM(CASE WHEN asp_quality = -1 THEN 1 ELSE 0 END), 0) AS qual_neg,
                COALESCE(SUM(CASE WHEN asp_quality = 2 THEN 1 ELSE 0 END), 0) AS qual_neu,
                COALESCE(SUM(CASE WHEN asp_delivery = 1 THEN 1 ELSE 0 END), 0) AS del_pos,
                COALESCE(SUM(CASE WHEN asp_delivery = -1 THEN 1 ELSE 0 END), 0) AS del_neg,
                COALESCE(SUM(CASE WHEN asp_delivery = 2 THEN 1 ELSE 0 END), 0) AS del_neu,
                COALESCE(SUM(CASE WHEN asp_price = 1 THEN 1 ELSE 0 END), 0) AS pri_pos,
                COALESCE(SUM(CASE WHEN asp_price = -1 THEN 1 ELSE 0 END), 0) AS pri_neg,
                COALESCE(SUM(CASE WHEN asp_price = 2 THEN 1 ELSE 0 END), 0) AS pri_neu,
                COALESCE(SUM(CASE WHEN asp_durability = 1 THEN 1 ELSE 0 END), 0) AS dur_pos,
                COALESCE(SUM(CASE WHEN asp_durability = -1 THEN 1 ELSE 0 END), 0) AS dur_neg,
                COALESCE(SUM(CASE WHEN asp_durability = 2 THEN 1 ELSE 0 END), 0) AS dur_neu,
                COALESCE(SUM(CASE WHEN asp_support = 1 THEN 1 ELSE 0 END), 0) AS sup_pos,
                COALESCE(SUM(CASE WHEN asp_support = -1 THEN 1 ELSE 0 END), 0) AS sup_neg,
                COALESCE(SUM(CASE WHEN asp_support = 2 THEN 1 ELSE 0 END), 0) AS sup_neu
            FROM reviews
            """
        ).fetchone()

        plat_rows = conn.execute(
            """
            SELECT
                platform,
                SUM(CASE WHEN sentiment = 'Positive' THEN 1 ELSE 0 END) AS pos_cnt,
                SUM(CASE WHEN sentiment = 'Negative' THEN 1 ELSE 0 END) AS neg_cnt,
                COUNT(*) AS total_cnt
            FROM reviews
            GROUP BY platform
            ORDER BY total_cnt DESC
            """
        ).fetchall()

        src_rows = conn.execute(
            """
            SELECT source_type, COUNT(*) AS cnt
            FROM reviews
            GROUP BY source_type
            ORDER BY cnt DESC
            """
        ).fetchall()

    total = int(agg["total_reviews"])
    pos_count = int(agg["positive_count"])
    neg_count = int(agg["negative_count"])

    sorted_platforms = [
        {
            "platform": r["platform"],
            "Positive": int(r["pos_cnt"]),
            "Negative": int(r["neg_cnt"]),
            "Total": int(r["total_cnt"]),
        }
        for r in plat_rows
    ]

    source_stats = {r["source_type"]: int(r["cnt"]) for r in src_rows}

    aspect_stats = {
        "Battery": {"Positive": int(agg["bat_pos"]), "Negative": int(agg["bat_neg"]), "Neutral": int(agg["bat_neu"])},
        "Quality": {"Positive": int(agg["qual_pos"]), "Negative": int(agg["qual_neg"]), "Neutral": int(agg["qual_neu"])},
        "Delivery": {"Positive": int(agg["del_pos"]), "Negative": int(agg["del_neg"]), "Neutral": int(agg["del_neu"])},
        "Price": {"Positive": int(agg["pri_pos"]), "Negative": int(agg["pri_neg"]), "Neutral": int(agg["pri_neu"])},
        "Durability": {"Positive": int(agg["dur_pos"]), "Negative": int(agg["dur_neg"]), "Neutral": int(agg["dur_neu"])},
        "Support": {"Positive": int(agg["sup_pos"]), "Negative": int(agg["sup_neg"]), "Neutral": int(agg["sup_neu"])},
    }

    payload = {
        "total_reviews": total,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "positive_pct": round(pos_count * 100.0 / max(1, total), 1),
        "negative_pct": round(neg_count * 100.0 / max(1, total), 1),
        "low_quality_count": int(agg["low_quality_count"]),
        "rating_mismatch_count": int(agg["rating_mismatch_count"]),
        "avg_confidence": round(float(agg["avg_confidence"]), 1),
        "platform_breakdown": sorted_platforms,
        "aspect_breakdown": aspect_stats,
        "source_breakdown": source_stats,
    }
    cache_key = _db_cache_key(db_path)
    if cache_key is not None:
        with _ANALYTICS_LOCK:
            _ANALYTICS_CACHE[cache_key] = payload
    return dict(payload)
