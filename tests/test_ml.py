"""Unit tests for Stages 1-6 ML pipeline, preprocessing, URL parsing, and insights."""

import json
from pathlib import Path

import joblib
import pytest

from config import Config
from ml.dataset import ensure_dataset_csv
from ml.insights import (
    analyze_aspect_sentiments,
    assess_review_quality,
    detect_rating_mismatch,
    parse_ecommerce_url,
)
from ml.preprocessor import clean_and_preprocess, normalize_slang_and_typos
from ml.trainer import train_and_evaluate


def test_dataset_imbalance_and_volume(tmp_path: Path):
    csv_path = tmp_path / "test_reviews.csv"
    rows = ensure_dataset_csv(csv_path)
    assert len(rows) >= 120
    pos = sum(1 for r in rows if r["label"] == 1)
    neg = sum(1 for r in rows if r["label"] == 0)
    assert pos > neg > 0
    pos_ratio = pos / len(rows)
    assert 0.55 <= pos_ratio <= 0.95


def test_stage2_preprocessing_preserves_original_and_negations():
    raw = "<p>Battery is NOT good!</p> Visit https://shop.example.com/item123 #awful"
    res = clean_and_preprocess(raw)
    assert res["original_text"] == raw
    assert "http" not in res["cleaned_text"]
    assert "<p>" not in res["cleaned_text"]
    assert "not" in res["cleaned_text"].split()
    assert "batteri" in res["cleaned_text"].split()


def test_universal_url_parser_multi_platform():
    fk = parse_ecommerce_url("https://www.flipkart.com/boat-rockerz-450/p/itm64d21?pid=ACC9981")
    assert fk["platform"] == "Flipkart"
    assert fk["product_id"] == "ACC9981"

    myntra = parse_ecommerce_url("https://www.myntra.com/shirts/roadster/roadster-men-cotton-shirt/2233445/buy")
    assert myntra["platform"] == "Myntra"
    assert myntra["product_id"] == "2233445"

    amz = parse_ecommerce_url("https://www.amazon.in/Samsung-Galaxy-M34/dp/B0C7C88Z3X")
    assert amz["platform"] == "Amazon"
    assert amz["product_id"] == "B0C7C88Z3X"

    custom = parse_ecommerce_url("https://www.bestbuy.com/site/sony-headphones/654321.p")
    assert custom["platform"] == "Best Buy"

    with pytest.raises(ValueError):
        parse_ecommerce_url("ftp://invalid-scheme.com/item")


def test_stage6_aspects_and_gibberish_detection():
    text = "Great battery life and fast delivery, but price is too high and support was rude."
    aspects = analyze_aspect_sentiments(text)
    assert set(aspects.keys()) == {"Battery", "Quality", "Delivery", "Price", "Durability", "Support"}
    assert aspects["Battery"]["mentioned"] is True
    assert aspects["Battery"]["sentiment"] == "Positive"
    assert aspects["Delivery"]["sentiment"] == "Positive"
    assert aspects["Support"]["sentiment"] == "Negative"

    gib = assess_review_quality("asdfghjkl zzzzzzz 12345 !!")
    assert gib["is_low_quality"] is True

    valid = assess_review_quality("Solid build quality and comfortable cushioning for daily runs.")
    assert valid["is_low_quality"] is False


def test_five_model_training_and_artifacts(tmp_path: Path):
    csv_path = tmp_path / "reviews.csv"
    models_dir = tmp_path / "models"
    ensure_dataset_csv(csv_path)
    summary = train_and_evaluate(dataset_path=csv_path, models_dir=models_dir)

    assert len(summary["models"]) == 5
    keys = {m["key"] for m in summary["models"]}
    assert keys == {"logistic_regression", "svm", "random_forest", "catboost", "distilbert"}
    assert sum(1 for m in summary["models"] if m["is_best"]) == 1

    for m in summary["models"]:
        for field in ("accuracy", "precision", "recall", "negative_recall", "f1_score", "roc_auc"):
            assert 0.0 <= m[field] <= 1.0
        assert len(m["confusion_matrix"]) == 2
        assert len(m["confusion_matrix"][0]) == 2

    assert (models_dir / "best_model.pkl").exists()
    assert (models_dir / "tfidf_vectorizer.pkl").exists()
    assert (models_dir / "benchmark_results.json").exists()

    loaded_model = joblib.load(models_dir / "best_model.pkl")
    loaded_vec = joblib.load(models_dir / "tfidf_vectorizer.pkl")
    assert loaded_model is not None and loaded_vec is not None

    with (models_dir / "benchmark_results.json").open("r", encoding="utf-8") as fh:
        disk_json = json.load(fh)
    assert disk_json["best_model_name"] == summary["best_model_name"]


def test_hinglish_slang_and_typo_normalization():
    raw_pos = "Paisa vasool! Awsm qlty & btry goooood mast hai"
    norm_pos = normalize_slang_and_typos(raw_pos)
    assert "worth the money" in norm_pos
    assert "awesome" in norm_pos
    assert "quality" in norm_pos
    assert "battery" in norm_pos
    assert "good" in norm_pos

    prep_neg = clean_and_preprocess("Bakwas product, badddd delvry, paisa barbad!")
    assert prep_neg["original_text"] == "Bakwas product, badddd delvry, paisa barbad!"
    assert prep_neg["slang_normalized"] is True
    assert "terrible" in prep_neg["normalized_text"]
    assert "delivery" in prep_neg["normalized_text"]
    assert "waste of money" in prep_neg["normalized_text"]


def test_rating_mismatch_and_logistics_only_detector():
    aligned = detect_rating_mismatch(5.0, "Positive", 95.0, {})
    assert aligned["is_mismatch"] is False

    high_star_neg = detect_rating_mismatch(5.0, "Negative", 88.0, {})
    assert high_star_neg["is_mismatch"] is True
    assert high_star_neg["mismatch_type"] == "high_star_negative_text"

    logistics_only = detect_rating_mismatch(
        1.0,
        "Negative",
        78.0,
        {
            "Quality": {"mentioned": True, "sentiment": "Positive"},
            "Delivery": {"mentioned": True, "sentiment": "Negative"},
        },
    )
    assert logistics_only["is_mismatch"] is True
    assert logistics_only["mismatch_type"] == "logistics_only"
    assert "Logistics Issue Only" in logistics_only["note"]
