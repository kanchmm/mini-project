"""Flask page routes and REST API endpoints for the 6-stage Sentiment Analysis System."""

import csv
import io
import json
import re
from typing import Any, Dict, List, Optional

from flask import Blueprint, Response, jsonify, render_template, request

from backend.live_api import fetch_live_amazon_reviews
from config import Config
from database.db import (
    find_reviews_for_url,
    get_dashboard_analytics,
    insert_csv_reviews_dedup,
    insert_live_reviews_dedup,
    insert_review_record,
    query_reviews,
    record_url_analysis,
)
from ml.insights import detect_rating_mismatch, parse_ecommerce_url
from ml.predictor import predictor
from ml.trainer import train_and_evaluate

main_bp = Blueprint("main", __name__)

CSV_TEXT_CANDIDATES = (
    "original_text",
    "review_text",
    "reviews_text",
    "reviewtext",
    "review_body",
    "review_content",
    "customer_review",
    "verified_reviews",
    "customer_feedback",
    "review",
    "reviews",
    "text",
    "comment",
    "comments",
    "feedback",
    "content",
    "body",
    "summary",
    "description",
    "product_description",
    "review_title",
    "headline",
    "remarks",
    "opinion",
    "message",
    "msg",
)

IGNORED_AUTO_TEXT_COLS = {
    "", "id", "index", "unnamed_0", "asin", "sku", "product_id", "clothing_id",
    "url", "link", "product_url", "image", "image_url", "date", "created_at",
    "brand", "model_name", "product_name", "product", "category", "platform",
    "color", "strap_color", "dial_shape", "strap_material", "department_name",
    "division_name", "class_name",
}


def _normalize_csv_header(col: str) -> str:
    """Normalize CSV column headers (e.g. 'Review Text' -> 'review_text')."""
    return re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")


def _first_csv_value(
    row: Dict[str, Any], lower_map: Dict[str, str], keys: tuple[str, ...]
) -> str:
    """Return the first non-empty cell matching any normalized column key."""
    for key in keys:
        col_name = lower_map.get(key)
        if col_name:
            val = str(row.get(col_name, "") or "").strip()
            if val:
                return val
    return ""


def _parse_numeric_value(raw: str) -> float | None:
    if not raw:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(raw).replace(",", ""))
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _detect_free_text_column(
    sample_rows: List[Dict[str, Any]], fieldnames: List[str], lower_map: Dict[str, str]
) -> str | None:
    """Heuristic fallback: pick the column with richest multi-word natural language text."""
    reverse_norm = {orig: _normalize_csv_header(orig) for orig in fieldnames if orig}
    best_col = None
    best_score = 0.0

    for orig in fieldnames:
        if not orig:
            continue
        norm = reverse_norm.get(orig, "")
        if norm in IGNORED_AUTO_TEXT_COLS:
            continue
        vals = [str(r.get(orig, "") or "").strip() for r in sample_rows[:50]]
        vals = [v for v in vals if v]
        if not vals:
            continue
        avg_words = sum(len(v.split()) for v in vals) / len(vals)
        alpha_ratios = [
            sum(c.isalpha() for c in v) / max(1, len(v)) for v in vals
        ]
        avg_alpha = sum(alpha_ratios) / len(alpha_ratios)
        if avg_words >= 3.0 and avg_alpha >= 0.50:
            score = avg_words * avg_alpha
            if score > best_score:
                best_score = score
                best_col = orig
    return best_col


def _synthesize_structured_row_text(
    row: Dict[str, Any], fieldnames: List[str], lower_map: Dict[str, str]
) -> str:
    """
    Convert structured product/spec/rating CSV rows (such as smartwatches.csv)
    into descriptive review-style sentences for Stage 2-6 ML + aspect evaluation.
    """
    brand = _first_csv_value(row, lower_map, ("brand", "manufacturer", "make"))
    model = _first_csv_value(
        row, lower_map, ("model_name", "product_name", "product", "title", "name", "class_name")
    )
    subject = " ".join(p for p in (brand, model) if p).strip() or "This product"

    rating_str = _first_csv_value(row, lower_map, ("rating", "stars", "star_rating", "score"))
    rating_val = _parse_numeric_value(rating_str)
    num_ratings = _first_csv_value(
        row, lower_map, ("number_of_ratings", "rating_count", "reviews_count", "positive_feedback_count")
    )
    curr_price = _first_csv_value(row, lower_map, ("current_price", "price", "selling_price", "discounted_price"))
    discount = _first_csv_value(row, lower_map, ("discount_percentage", "discount"))
    battery = _first_csv_value(row, lower_map, ("battery_life_days", "battery_life", "battery"))

    parts: List[str] = []
    if rating_val is not None:
        if rating_val >= 4.0:
            tone = f"{subject} has an excellent customer rating of {rating_val}/5"
        elif rating_val >= 3.2:
            tone = f"{subject} has a decent customer rating of {rating_val}/5"
        else:
            tone = f"{subject} has a poor customer rating of {rating_val}/5 and disappointing quality"
        if num_ratings:
            tone += f" across {num_ratings} ratings"
        parts.append(tone + ".")
    else:
        parts.append(f"{subject} specification summary.")

    if curr_price:
        price_note = f"Priced at {curr_price}"
        if discount:
            price_note += f" ({discount}% discount value)"
        parts.append(price_note + ".")

    if battery:
        parts.append(f"Battery backup rated for {battery} days.")

    # Include up to 4 other descriptive attributes (skip empty/index/already-used fields)
    skip_norms = {
        "", "brand", "model_name", "product_name", "product", "title", "name",
        "rating", "stars", "star_rating", "score", "number_of_ratings",
        "current_price", "price", "original_price", "discount_percentage", "discount",
        "battery_life_days", "battery_life", "battery",
    }
    extras: List[str] = []
    for col in fieldnames:
        if not col or not col.strip():
            continue
        norm = _normalize_csv_header(col)
        if norm in skip_norms or norm.startswith("unnamed"):
            continue
        val = str(row.get(col, "") or "").strip()
        if val and val.lower() not in ("nan", "none", "null"):
            extras.append(f"{col.strip()}: {val}")
        if len(extras) >= 4:
            break
    if extras:
        parts.append("Specs: " + ", ".join(extras) + ".")

    return " ".join(parts)


def _summarize_review_batch(reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(reviews)
    pos = sum(1 for r in reviews if r.get("sentiment") == "Positive")
    neg = total - pos
    low_q = sum(1 for r in reviews if r.get("is_low_quality") or r.get("quality", {}).get("is_low_quality"))
    mismatch_cnt = sum(
        1 for r in reviews if r.get("is_rating_mismatch") or r.get("rating_mismatch", {}).get("is_mismatch")
    )
    avg_conf = round(sum(float(r.get("confidence", 0.0)) for r in reviews) / max(1, total), 1)

    aspect_summary: Dict[str, Dict[str, int]] = {
        "Battery": {"Positive": 0, "Negative": 0, "Neutral": 0},
        "Quality": {"Positive": 0, "Negative": 0, "Neutral": 0},
        "Delivery": {"Positive": 0, "Negative": 0, "Neutral": 0},
        "Price": {"Positive": 0, "Negative": 0, "Neutral": 0},
        "Durability": {"Positive": 0, "Negative": 0, "Neutral": 0},
        "Support": {"Positive": 0, "Negative": 0, "Neutral": 0},
    }
    for r in reviews:
        aspects = r.get("aspects", {})
        for asp, info in aspects.items():
            if asp in aspect_summary and info.get("mentioned"):
                sent = info.get("sentiment", "Neutral")
                if sent in aspect_summary[asp]:
                    aspect_summary[asp][sent] += 1

    return {
        "total": total,
        "positive": pos,
        "negative": neg,
        "positive_pct": round(pos * 100.0 / max(1, total), 1),
        "negative_pct": round(neg * 100.0 / max(1, total), 1),
        "low_quality_count": low_q,
        "mismatch_count": mismatch_cnt,
        "avg_confidence": avg_conf,
        "aspect_summary": aspect_summary,
    }


# ---------------------------------------------------------------------------
# Standardized Frontend Page Routes
# ---------------------------------------------------------------------------


@main_bp.route("/")
def welcome():
    """Page 1: Full-screen Dark-Navy Welcome Splash Page."""
    return render_template("welcome.html")


@main_bp.route("/home")
def home():
    """Main Overview & Quick Workspace."""
    analytics = get_dashboard_analytics()
    benchmark = predictor.get_benchmark()
    return render_template("home.html", analytics=analytics, benchmark=benchmark)


@main_bp.route("/analyze")
def analyze():
    """Universal URL, Single-Review, and Batch CSV Analyzer."""
    benchmark = predictor.get_benchmark()
    return render_template("analyze.html", benchmark=benchmark)


@main_bp.route("/dashboard")
def dashboard():
    """Analytics Dashboard with Chart.js visualizations."""
    analytics = get_dashboard_analytics()
    benchmark = predictor.get_benchmark()
    return render_template("dashboard.html", analytics=analytics, benchmark=benchmark)


@main_bp.route("/reviews")
def reviews():
    """Searchable & Filterable Reviews Explorer."""
    platform = request.args.get("platform", "all")
    sentiment = request.args.get("sentiment", "all")
    source_type = request.args.get("source_type", "all")
    search = request.args.get("search", "").strip()
    quality_only = request.args.get("quality_only", "false").lower() == "true"
    mismatch_only = request.args.get("mismatch_only", "false").lower() == "true"

    data = query_reviews(
        platform=platform,
        sentiment=sentiment,
        source_type=source_type,
        search=search,
        quality_only=quality_only,
        mismatch_only=mismatch_only,
        limit=200,
    )
    return render_template(
        "reviews.html",
        reviews_data=data,
        filters={
            "platform": platform,
            "sentiment": sentiment,
            "source_type": source_type,
            "search": search,
            "quality_only": quality_only,
            "mismatch_only": mismatch_only,
        },
    )


@main_bp.route("/models")
def models():
    """5-Model Imbalance-Aware Benchmark & Auto Best-Model Comparison."""
    benchmark = predictor.get_benchmark()
    return render_template("models.html", benchmark=benchmark)


@main_bp.route("/demo")
def demo():
    """Interactive 1-Click Stage Presentation & Live Walkthrough Demo."""
    analytics = get_dashboard_analytics()
    benchmark = predictor.get_benchmark()
    return render_template("demo.html", analytics=analytics, benchmark=benchmark)


# ---------------------------------------------------------------------------
# REST API Endpoints
# ---------------------------------------------------------------------------


@main_bp.route("/api/health", methods=["GET"])
def api_health():
    benchmark = predictor.get_benchmark()
    analytics = get_dashboard_analytics()
    return jsonify(
        {
            "status": "ok",
            "best_model": benchmark.get("best_model_name"),
            "total_reviews_in_db": analytics.get("total_reviews", 0),
        }
    )


@main_bp.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Review text is required."}), 400

    raw_rating = payload.get("rating")
    rating_val: Optional[float] = None
    if raw_rating is not None and str(raw_rating).strip() != "":
        try:
            rating_val = float(raw_rating)
        except (TypeError, ValueError):
            rating_val = None

    result = predictor.predict_one(text, rating=rating_val)

    if payload.get("save", False):
        product_url = str(payload.get("product_url", "")).strip()
        platform = str(payload.get("platform", "Live Predictor")).strip() or "Live Predictor"
        product_name = str(payload.get("product_name", "Single Review Entry")).strip() or "Single Review Entry"
        product_id = str(payload.get("product_id", "")).strip()

        if product_url:
            try:
                parsed = parse_ecommerce_url(product_url)
                platform = parsed["platform"]
                product_id = parsed["product_id"]
                if product_name == "Single Review Entry":
                    product_name = parsed["product_name"]
            except ValueError:
                pass

        record_id = insert_review_record(
            {
                "platform": platform,
                "category": "Live Submission",
                "product_name": product_name,
                "product_id": product_id,
                "product_url": product_url,
                "rating": rating_val,
                "original_text": result["original_text"],
                "cleaned_text": result["cleaned_text"],
                "sentiment": result["sentiment"],
                "label": result["label"],
                "confidence": result["confidence"],
                "aspects": result["aspects"],
                "quality": result["quality"],
                "rating_mismatch": result["rating_mismatch"],
                "source_type": "Live Prediction",
            }
        )
        result["saved_id"] = record_id

    return jsonify(result)


@main_bp.route("/api/analyze-url", methods=["POST"])
def api_analyze_url():
    payload = request.get_json(silent=True) or {}
    raw_url = str(payload.get("url", "")).strip()
    try:
        parsed_url = parse_ecommerce_url(raw_url)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    # Use Live RapidAPI Real-Time Amazon Data when configured and URL is Amazon
    reviews_list: List[Dict[str, Any]] = []
    already_scored = False

    if Config.LIVE_REVIEW_API_KEY and parsed_url["platform"] == "Amazon":
        live_res = fetch_live_amazon_reviews(
            parsed_url,
            api_key=Config.LIVE_REVIEW_API_KEY,
            api_host=Config.LIVE_REVIEW_API_HOST,
            max_pages=Config.LIVE_API_MAX_PAGES,
            cookie=Config.AMAZON_REVIEW_COOKIE,
        )
        if live_res.get("ok"):
            if live_res.get("product_title"):
                parsed_url["product_name"] = live_res["product_title"]
            raw_live = live_res["reviews"]
            scored = predictor.predict_batch(
                [r["original_text"] for r in raw_live],
                ratings=[r.get("rating") for r in raw_live],
            )
            for idx, r in enumerate(raw_live):
                r["sentiment"] = scored[idx]["sentiment"]
                r["label"] = scored[idx]["label"]
                r["confidence"] = scored[idx]["confidence"]
                r["normalized_text"] = scored[idx]["normalized_text"]
                r["slang_normalized"] = scored[idx]["slang_normalized"]
                r["cleaned_text"] = scored[idx]["cleaned_text"]
                r["aspects"] = scored[idx]["aspects"]
                r["quality"] = scored[idx]["quality"]
                r["is_low_quality"] = scored[idx]["quality"]["is_low_quality"]
                r["rating_mismatch"] = scored[idx]["rating_mismatch"]
                r["is_rating_mismatch"] = scored[idx]["rating_mismatch"]["is_mismatch"]
                r["mismatch_note"] = scored[idx]["rating_mismatch"]["note"]
            insert_live_reviews_dedup(raw_live, product_id=parsed_url["product_id"])
            reviews_list = raw_live
            already_scored = True
            data_mode = "Live API"
            total_ratings = live_res.get("total_ratings")
            ratings_note = f" (out of {total_ratings:,} total Amazon ratings)" if isinstance(total_ratings, int) else ""
            slices = live_res.get("sampling_slices") or []
            slice_note = f" using multi-slice {', '.join(slices)}" if len(slices) > 1 else ""
            mode_reason = (
                f"Fetched {len(reviews_list)} live verified review(s) across {live_res.get('pages_fetched', 1)} page(s)"
                f"{slice_note} via Real-Time Amazon Data API ({live_res['country']} / ASIN {parsed_url['product_id']}){ratings_note} and cached to SQLite."
            )
        else:
            lookup = find_reviews_for_url(parsed_url)
            data_mode = lookup["data_mode"]
            mode_reason = f"Live API fallback ({live_res.get('error')}) — {lookup['mode_reason']}"
            reviews_list = lookup["reviews"]
    else:
        lookup = find_reviews_for_url(parsed_url)
        data_mode = lookup["data_mode"]
        mode_reason = lookup["mode_reason"]
        reviews_list = lookup["reviews"]

    record_url_analysis(parsed_url, data_mode)

    # Re-score non-live reviews with the currently active best model for consistent probabilities
    if reviews_list and not already_scored:
        scored = predictor.predict_batch(
            [r["original_text"] for r in reviews_list],
            ratings=[r.get("rating") for r in reviews_list],
        )
        for idx, r in enumerate(reviews_list):
            r["sentiment"] = scored[idx]["sentiment"]
            r["confidence"] = scored[idx]["confidence"]
            r["normalized_text"] = scored[idx]["normalized_text"]
            r["slang_normalized"] = scored[idx]["slang_normalized"]
            r["cleaned_text"] = scored[idx]["cleaned_text"]
            r["aspects"] = scored[idx]["aspects"]
            r["quality"] = scored[idx]["quality"]
            r["is_low_quality"] = scored[idx]["quality"]["is_low_quality"]
            r["rating_mismatch"] = scored[idx]["rating_mismatch"]
            r["is_rating_mismatch"] = scored[idx]["rating_mismatch"]["is_mismatch"]
            r["mismatch_note"] = scored[idx]["rating_mismatch"]["note"]

    summary = _summarize_review_batch(reviews_list)
    return jsonify(
        {
            "product": parsed_url,
            "data_mode": data_mode,
            "mode_reason": mode_reason,
            "available_modes": ["Live API", "Cached", "CSV Upload", "Multi-Platform Demo"],
            "summary": summary,
            "reviews": reviews_list,
        }
    )


@main_bp.route("/api/upload-csv", methods=["POST"])
def api_upload_csv():
    if "file" not in request.files:
        return jsonify({"error": "No CSV file provided under field 'file'."}), 400

    uploaded = request.files["file"]
    filename = uploaded.filename or ""
    if not filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a valid .csv file."}), 400

    raw_bytes = uploaded.read()
    try:
        text_stream = io.StringIO(raw_bytes.decode("utf-8-sig"))
    except UnicodeDecodeError:
        text_stream = io.StringIO(raw_bytes.decode("latin-1"))

    reader = csv.DictReader(text_stream)
    if not reader.fieldnames:
        return jsonify({"error": "CSV file is empty or missing headers."}), 400

    all_rows = list(reader)
    if not all_rows:
        return jsonify({"error": "CSV file has headers but contains zero data rows."}), 400

    fieldnames = [c for c in reader.fieldnames if c is not None]
    lower_map = {_normalize_csv_header(col): col for col in fieldnames if col and col.strip()}

    text_col = None
    detection_mode = "named_column"
    for cand in CSV_TEXT_CANDIDATES:
        if cand in lower_map:
            text_col = lower_map[cand]
            break

    if not text_col:
        text_col = _detect_free_text_column(all_rows, fieldnames, lower_map)
        if text_col:
            detection_mode = "auto_text_column"

    if text_col:
        detected_label = text_col
        detection_note = f"Detected review text column '{text_col}'."
    else:
        detection_mode = "structured_catalog"
        detected_label = "Structured Attributes (Auto-Synthesized)"
        visible_cols = [c.strip() for c in fieldnames if c and c.strip()][:6]
        detection_note = (
            "No written review column found — automatically synthesized natural-language summaries "
            f"from structured columns ({', '.join(visible_cols)}) for ML & aspect analysis."
        )

    optional_url = (request.form.get("product_url") or "").strip()
    optional_platform = (request.form.get("platform") or "").strip()
    optional_product = (request.form.get("product_name") or "").strip()
    product_id = ""
    if optional_url:
        try:
            parsed = parse_ecommerce_url(optional_url)
            optional_platform = optional_platform or parsed["platform"]
            optional_product = optional_product or parsed["product_name"]
            product_id = parsed["product_id"]
        except ValueError:
            pass

    rows_input: List[Dict[str, Any]] = []
    for row in all_rows:
        if text_col:
            rev_text = str(row.get(text_col, "") or "").strip()
        else:
            rev_text = _synthesize_structured_row_text(row, fieldnames, lower_map)
        if not rev_text:
            continue

        brand_val = _first_csv_value(row, lower_map, ("brand", "manufacturer"))
        model_val = _first_csv_value(
            row, lower_map, ("product_name", "product", "model_name", "class_name", "title", "name")
        )
        combined_prod = " ".join(p for p in (brand_val, model_val) if p and p not in model_val) if (brand_val and model_val) else (model_val or brand_val)

        plat = (
            _first_csv_value(row, lower_map, ("platform", "store", "source", "marketplace"))
            or optional_platform
            or brand_val
            or "CSV Store"
        )
        prod = combined_prod or optional_product or "CSV Uploaded Product"
        cat = (
            _first_csv_value(row, lower_map, ("category", "department_name", "division_name", "dial_shape"))
            or "CSV Batch"
        )
        rating_raw = _first_csv_value(row, lower_map, ("rating", "stars", "star_rating", "score"))
        rating_val = _parse_numeric_value(rating_raw)

        rows_input.append(
            {
                "platform": plat,
                "product_name": prod,
                "category": cat,
                "rating": rating_val,
                "original_text": rev_text,
            }
        )

    if not rows_input:
        return jsonify({"error": "No non-empty review rows found in the uploaded CSV."}), 400

    predictions = predictor.predict_batch(
        [r["original_text"] for r in rows_input],
        ratings=[r["rating"] for r in rows_input],
    )
    enriched: List[Dict[str, Any]] = []
    for idx, pred in enumerate(predictions):
        meta = rows_input[idx]
        enriched.append(
            {
                **pred,
                "platform": meta["platform"],
                "product_name": meta["product_name"],
                "category": meta["category"],
                "rating": meta["rating"],
                "product_id": product_id,
                "product_url": optional_url,
                "source_type": "CSV Upload",
                "is_low_quality": pred["quality"]["is_low_quality"],
                "is_rating_mismatch": pred["rating_mismatch"]["is_mismatch"],
                "mismatch_note": pred["rating_mismatch"]["note"],
            }
        )

    saved_count = insert_csv_reviews_dedup(enriched)
    summary = _summarize_review_batch(enriched)

    return jsonify(
        {
            "data_mode": "CSV Upload",
            "filename": filename,
            "detected_text_column": detected_label,
            "detection_mode": detection_mode,
            "detection_note": detection_note,
            "saved_count": saved_count,
            "summary": summary,
            "reviews": enriched[:100],
        }
    )


def _parse_pasted_reviews(raw_input: str) -> List[Dict[str, Any]]:
    """Parse pasted JSON array or multi-line text (with optional 'N★ | review' prefix) into review dicts."""
    stripped = (raw_input or "").strip()
    if not stripped:
        return []

    parsed_items: List[Dict[str, Any]] = []
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                obj = obj.get("reviews") or obj.get("data") or [obj]
            if isinstance(obj, list):
                for entry in obj:
                    if isinstance(entry, str) and entry.strip():
                        parsed_items.append({"text": entry.strip(), "rating": None})
                    elif isinstance(entry, dict):
                        txt = str(
                            entry.get("review_text")
                            or entry.get("review_comment")
                            or entry.get("text")
                            or entry.get("review")
                            or entry.get("original_text")
                            or ""
                        ).strip()
                        title = str(entry.get("review_title") or entry.get("title") or "").strip()
                        full_txt = f"{title}. {txt}".strip(". ") if title and title not in txt else (txt or title)
                        if not full_txt:
                            continue
                        raw_r = entry.get("rating") or entry.get("review_star_rating") or entry.get("stars")
                        r_val: Optional[float] = None
                        if raw_r is not None:
                            try:
                                r_val = float(str(raw_r).split()[0])
                            except (ValueError, IndexError):
                                r_val = None
                        parsed_items.append({"text": full_txt, "rating": r_val})
                if parsed_items:
                    return parsed_items
        except ValueError:
            pass

    # Fallback: line-by-line parsing supporting optional "5 | Great product" or "1★ | Bad product"
    line_rating_re = re.compile(r"^\s*([1-5](?:\.\d)?)\s*(?:★|stars?|/5)?\s*[|:\-]\s*(.+)$", re.IGNORECASE)
    for line in stripped.splitlines():
        clean_line = line.strip()
        if not clean_line:
            continue
        m = line_rating_re.match(clean_line)
        if m:
            parsed_items.append({"text": m.group(2).strip(), "rating": float(m.group(1))})
        else:
            parsed_items.append({"text": clean_line, "rating": None})
    return parsed_items


@main_bp.route("/api/import-reviews", methods=["POST"])
def api_import_reviews():
    """
    Analyze & persist pasted multi-review text or JSON from any restricted storefront
    (Flipkart, Myntra, Meesho, Ajio, Amazon, etc.) without browser scraping (#8).
    """
    payload = request.get_json(silent=True) or {}
    raw_input = str(payload.get("raw_input", "") or payload.get("text", "")).strip()
    parsed_items = _parse_pasted_reviews(raw_input)
    if not parsed_items:
        return jsonify({"error": "Please paste at least one review line or a valid JSON review array."}), 400

    parsed_items = parsed_items[:200]
    product_url = str(payload.get("product_url", "")).strip()
    platform = str(payload.get("platform", "")).strip() or "Direct Import"
    product_name = str(payload.get("product_name", "")).strip() or "Imported Product"
    category = str(payload.get("category", "")).strip() or "General"
    product_id = ""
    parsed_meta: Optional[Dict[str, Any]] = None

    if product_url:
        try:
            parsed_meta = parse_ecommerce_url(product_url)
            platform = str(payload.get("platform", "")).strip() or parsed_meta["platform"]
            product_name = str(payload.get("product_name", "")).strip() or parsed_meta["product_name"]
            category = str(payload.get("category", "")).strip() or parsed_meta["inferred_category"]
            product_id = parsed_meta["product_id"]
        except ValueError:
            pass

    predictions = predictor.predict_batch(
        [item["text"] for item in parsed_items],
        ratings=[item["rating"] for item in parsed_items],
    )
    enriched: List[Dict[str, Any]] = []
    for idx, pred in enumerate(predictions):
        enriched.append(
            {
                **pred,
                "platform": platform,
                "product_name": product_name,
                "category": category,
                "rating": parsed_items[idx]["rating"],
                "product_id": product_id,
                "product_url": product_url,
                "source_type": "Direct Import",
                "is_low_quality": pred["quality"]["is_low_quality"],
                "is_rating_mismatch": pred["rating_mismatch"]["is_mismatch"],
                "mismatch_note": pred["rating_mismatch"]["note"],
            }
        )

    from database.db import insert_reviews_bulk

    should_save = payload.get("save", True) is not False
    saved_count = insert_reviews_bulk(enriched) if should_save else 0
    if should_save and parsed_meta is not None:
        record_url_analysis(parsed_meta, "Direct Import")
    summary = _summarize_review_batch(enriched)

    return jsonify(
        {
            "data_mode": "Direct Import",
            "saved_count": saved_count,
            "product": {
                "platform": platform,
                "product_name": product_name,
                "category": category,
                "product_id": product_id,
                "product_url": product_url,
            },
            "summary": summary,
            "reviews": enriched,
        }
    )


@main_bp.route("/api/sample-csv", methods=["GET"])
def api_sample_csv():
    """Provide a downloadable multi-platform sample CSV for instant testing."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["platform", "category", "product_name", "rating", "review_text"])
    sample_rows = [
        ["Flipkart", "Electronics", "boAt Airdopes 141", 5, "Great battery backup of 40 hours and punchy bass for the price. Fast delivery!"],
        ["Amazon", "Electronics", "Anker USB-C Cable", 1, "Stopped charging within ten days and connector broke easily. Waste of money."],
        ["Myntra", "Fashion", "Roadster Denim Jacket", 5, "Awesome stitching quality and comfortable cotton denim. Worth every rupee."],
        ["Meesho", "Home & Appliances", "Steel Flask 1L", 2, "Cap started leaking on day two and customer support never responded."],
        ["Walmart", "Electronics", "Onn Wireless Mouse", 4, "Smooth tracking and decent battery durability for daily office use."],
        ["eBay", "Electronics", "Generic Earphones", 1, "asdfghjk zzzzzz 12345 bad"],
    ]
    writer.writerows(sample_rows)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_ecommerce_reviews.csv"},
    )


@main_bp.route("/api/dashboard", methods=["GET"])
def api_dashboard():
    return jsonify(
        {
            "analytics": get_dashboard_analytics(),
            "benchmark": predictor.get_benchmark(),
        }
    )


@main_bp.route("/api/reviews", methods=["GET"])
def api_reviews():
    data = query_reviews(
        platform=request.args.get("platform", "all"),
        sentiment=request.args.get("sentiment", "all"),
        source_type=request.args.get("source_type", "all"),
        search=request.args.get("search", "").strip(),
        quality_only=request.args.get("quality_only", "false").lower() == "true",
        mismatch_only=request.args.get("mismatch_only", "false").lower() == "true",
        limit=int(request.args.get("limit", 100)),
        offset=int(request.args.get("offset", 0)),
    )
    return jsonify(data)


@main_bp.route("/api/models", methods=["GET"])
def api_models():
    return jsonify(predictor.get_benchmark())


@main_bp.route("/api/models/retrain", methods=["POST"])
def api_models_retrain():
    train_and_evaluate()
    benchmark = predictor.reload()
    return jsonify({"status": "retrained", "benchmark": benchmark})
