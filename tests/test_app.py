"""Flask page routes and REST API integration tests."""

import io
from pathlib import Path

import pytest

from app import create_app
from database.db import seed_database


@pytest.fixture()
def client(tmp_path: Path):
    db_file = tmp_path / "test_sentiment.db"
    seed_csv = tmp_path / "seed_reviews.csv"
    seed_database(db_path=db_file, dataset_path=seed_csv, force=True)
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_file,
            "SKIP_STARTUP_SEED": True,
        }
    )
    # Monkeypatch Config.DATABASE_PATH during test so db helpers hit tmp_path
    from config import Config

    orig_db = Config.DATABASE_PATH
    Config.DATABASE_PATH = db_file
    try:
        with app.test_client() as test_client:
            yield test_client
    finally:
        Config.DATABASE_PATH = orig_db


def test_welcome_and_all_standardized_pages(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Get Started" in html
    assert "/home" in html
    for store in ("Flipkart", "Myntra", "Amazon", "eBay", "Walmart", "Any Store"):
        assert store in html

    for route in ("/home", "/analyze", "/dashboard", "/reviews", "/models"):
        r = client.get(route)
        assert r.status_code == 200, f"Failed route {route}"


def test_predict_endpoint_positive_negative_and_save(client):
    pos_res = client.post(
        "/api/predict",
        json={
            "text": "Excellent sound quality and amazing battery life! Totally worth the price.",
            "save": False,
        },
    )
    assert pos_res.status_code == 200
    pos_data = pos_res.get_json()
    assert pos_data["sentiment"] == "Positive"
    assert pos_data["confidence"] >= 50.0
    assert "Battery" in pos_data["aspects"]

    neg_res = client.post(
        "/api/predict",
        json={
            "text": "Worst product ever! Battery died in one hour, broken plastic, terrible support.",
            "platform": "Flipkart",
            "product_name": "Faulty Headset",
            "save": True,
        },
    )
    assert neg_res.status_code == 200
    neg_data = neg_res.get_json()
    assert neg_data["sentiment"] == "Negative"
    assert "saved_id" in neg_data


def test_url_analyzer_and_csv_caching_flow(client):
    test_url = "https://www.meesho.com/cotton-summer-kurti/p/mk778899"

    # Before CSV upload -> Multi-Platform Demo (not fabricated live scraping)
    res1 = client.post("/api/analyze-url", json={"url": test_url})
    assert res1.status_code == 200
    d1 = res1.get_json()
    assert d1["product"]["platform"] == "Meesho"
    assert d1["data_mode"] == "Multi-Platform Demo"
    assert len(d1["reviews"]) > 0

    # Upload CSV linked to that URL -> switches future URL checks to Cached
    csv_content = (
        "platform,product_name,rating,review_text\n"
        "Meesho,Cotton Summer Kurti,5,Soft breathable fabric and neat stitching quality!\n"
        "Meesho,Cotton Summer Kurti,1,Color faded badly and delivery was delayed.\n"
    ).encode("utf-8")

    up_res = client.post(
        "/api/upload-csv",
        data={
            "file": (io.BytesIO(csv_content), "kurti_reviews.csv"),
            "product_url": test_url,
        },
        content_type="multipart/form-data",
    )
    assert up_res.status_code == 200
    up_data = up_res.get_json()
    assert up_data["data_mode"] == "CSV Upload"
    assert up_data["saved_count"] == 2

    # Re-analyze same URL -> now Cached!
    res2 = client.post("/api/analyze-url", json={"url": test_url})
    assert res2.status_code == 200
    d2 = res2.get_json()
    assert d2["data_mode"] == "Cached"
    assert d2["summary"]["total"] == 2


def test_api_health_dashboard_reviews_models_and_sample_csv(client):
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/dashboard").status_code == 200
    assert client.get("/api/reviews").status_code == 200
    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    assert len(models_res.get_json()["models"]) == 5

    csv_res = client.get("/api/sample-csv")
    assert csv_res.status_code == 200
    assert "review_text" in csv_res.get_data(as_text=True)


def test_live_amazon_api_integration_mocked(client, monkeypatch):
    from config import Config
    import backend.live_api as live_api

    class _MockResp:
        def __init__(self, page: str):
            self.status_code = 200
            self.page = page

        def json(self):
            if self.page == "1":
                revs = [
                    {
                        "product_title": "Apple iPhone 11 (64GB, Black)",
                        "review_title": "Awesome battery life",
                        "review_comment": "Display quality is crisp and battery lasts all day long!",
                        "review_star_rating": "5.0 out of 5 stars",
                    },
                    {
                        "product_title": "Apple iPhone 11 (64GB, Black)",
                        "review_title": "Battery drains fast",
                        "review_comment": "Received scratched screen and terrible battery health.",
                        "review_star_rating": "1.0 out of 5 stars",
                    },
                ]
            elif self.page == "2":
                revs = [
                    {
                        "product_title": "Apple iPhone 11 (64GB, Black)",
                        "review_title": "Great camera and fast delivery",
                        "review_comment": "Arrived sealed and camera quality is super sharp.",
                        "review_star_rating": "5.0 out of 5 stars",
                    }
                ]
            else:
                revs = []
            return {
                "status": "OK",
                "data": {
                    "asin": "B07ZPKN6YR",
                    "country": "US",
                    "total_ratings": 82000,
                    "reviews": revs,
                },
            }

    monkeypatch.setattr(Config, "LIVE_REVIEW_API_KEY", "test-rapidapi-key")
    monkeypatch.setattr(Config, "LIVE_API_MAX_PAGES", 3)
    monkeypatch.setattr(
        live_api.requests,
        "get",
        lambda *args, **kwargs: _MockResp(kwargs.get("params", {}).get("page", "1")),
    )

    res = client.post(
        "/api/analyze-url",
        json={"url": "https://www.amazon.com/Apple-iPhone-11-64GB/dp/B07ZPKN6YR"},
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["data_mode"] == "Live API"
    assert data["product"]["platform"] == "Amazon"
    assert data["product"]["product_name"] == "Apple iPhone 11 (64GB, Black)"
    assert data["summary"]["total"] == 3
    assert "2 page(s)" in data["mode_reason"]
    assert "82,000" in data["mode_reason"]


def test_womens_clothing_spaced_csv_headers(client):
    csv_content = (
        ",Clothing ID,Age,Title,Review Text,Rating,Recommended IND,Positive Feedback Count,Division Name,Department Name,Class Name\n"
        "0,767,33,Absolutely wonderful,Silky soft fabric and flattering fit!,5,1,0,Initmates,Intimate,Intimates\n"
        "1,1080,34,,Cheap fabric tore on first wear and poor stitching.,1,0,4,General,Dresses,Dresses\n"
    ).encode("utf-8")

    res = client.post(
        "/api/upload-csv",
        data={"file": (io.BytesIO(csv_content), "Womens Clothing E-Commerce Reviews.csv")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    d = res.get_json()
    assert d["detected_text_column"] == "Review Text"
    assert d["saved_count"] == 2
    assert d["reviews"][0]["product_name"] == "Intimates"
    assert d["reviews"][0]["category"] == "Intimate"

    # Re-uploading the exact same CSV should analyze it without duplicating DB rows
    res_dup = client.post(
        "/api/upload-csv",
        data={"file": (io.BytesIO(csv_content), "Womens Clothing E-Commerce Reviews.csv")},
        content_type="multipart/form-data",
    )
    assert res_dup.status_code == 200
    assert res_dup.get_json()["saved_count"] == 0


def test_structured_catalog_csv_smartwatches_and_custom_text_csv(client):
    smartwatches_csv = (
        ",Brand,Current Price,Original Price,Discount Percentage,Rating,Number OF Ratings,Model Name,Dial Shape,Strap Color,Strap Material,Touchscreen,Battery Life (Days),Bluetooth,Display Size,Weight\n"
        "0,Noise,1499,4999,70,4.3,12500,ColorFit Pulse,Square,Black,Silicone,Yes,10,Yes,1.4 inches,35 g\n"
        "1,Generic,699,1999,65,2.1,85,Cheap Band,Rectangle,Blue,Plastic,No,1,Yes,0.96 inches,25 g\n"
    ).encode("utf-8")

    res = client.post(
        "/api/upload-csv",
        data={"file": (io.BytesIO(smartwatches_csv), "smartwatches.csv")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    d = res.get_json()
    assert d["detection_mode"] == "structured_catalog"
    assert d["saved_count"] == 2
    assert d["reviews"][0]["sentiment"] == "Positive"
    assert d["reviews"][1]["sentiment"] == "Negative"
    assert d["reviews"][0]["aspects"]["Battery"]["mentioned"] is True

    custom_csv = (
        "store,item,buyer_thought\n"
        "Flipkart,USB Hub,Super fast data transfer and sturdy aluminum build!\n"
        "Flipkart,USB Hub,Stopped working after two days and heats up badly.\n"
    ).encode("utf-8")

    res2 = client.post(
        "/api/upload-csv",
        data={"file": (io.BytesIO(custom_csv), "custom_thoughts.csv")},
        content_type="multipart/form-data",
    )
    assert res2.status_code == 200
    d2 = res2.get_json()
    assert d2["detection_mode"] == "auto_text_column"
    assert d2["detected_text_column"] == "buyer_thought"
    assert d2["saved_count"] == 2


def test_neural_clause_absa_mixed_contrast_review(client):
    res = client.post(
        "/api/predict",
        json={
            "text": "Screen quality is super bright, though battery took 6 hours to charge.",
            "save": False,
        },
    )
    assert res.status_code == 200
    data = res.get_json()
    aspects = data["aspects"]
    assert aspects["Quality"]["mentioned"] is True
    assert aspects["Quality"]["sentiment"] == "Positive"
    assert aspects["Quality"]["method"] == "neural_clause"
    assert aspects["Battery"]["mentioned"] is True
    assert aspects["Battery"]["sentiment"] == "Negative"
    assert aspects["Battery"]["method"] == "neural_clause"


def test_hinglish_prediction_and_rating_mismatch_persistence(client):
    res_pos = client.post(
        "/api/predict",
        json={
            "text": "Paisa vasool product! Awsm qlty and btry backup mast hai.",
            "rating": 5,
            "save": False,
        },
    )
    assert res_pos.status_code == 200
    pos_data = res_pos.get_json()
    assert pos_data["slang_normalized"] is True
    assert pos_data["sentiment"] == "Positive"
    assert pos_data["rating_mismatch"]["is_mismatch"] is False

    res_mismatch = client.post(
        "/api/predict",
        json={
            "text": "Awesome sound quality and crisp display, only delivery courier arrived terribly late.",
            "rating": 1,
            "product_name": "Courier Test Buds",
            "save": True,
        },
    )
    assert res_mismatch.status_code == 200
    mm_data = res_mismatch.get_json()
    assert mm_data["rating_mismatch"]["is_mismatch"] is True
    assert mm_data["rating_mismatch"]["mismatch_type"] == "logistics_only"

    rev_res = client.get("/api/reviews?mismatch_only=true")
    assert rev_res.status_code == 200
    assert any(r["id"] == mm_data["saved_id"] for r in rev_res.get_json()["reviews"])

    dash_res = client.get("/api/dashboard")
    assert dash_res.status_code == 200
    assert dash_res.get_json()["analytics"]["rating_mismatch_count"] >= 1


def test_amazon_page1_multislice_fallback_and_direct_import(client, monkeypatch):
    from config import Config
    import backend.live_api as live_api

    class _BlockedPage2Resp:
        def __init__(self, params):
            page = params.get("page", "1")
            sort_by = params.get("sort_by", "TOP_REVIEWS")
            star_rating = params.get("star_rating", "ALL")
            if page != "1":
                self.status_code = 503
                self._payload = {"status": "ERROR"}
                return
            self.status_code = 200
            if sort_by == "MOST_RECENT":
                revs = [{"product_title": "Sony WH-1000XM5", "review_title": "Recent gem", "review_comment": "Superb ANC quality.", "review_star_rating": "5.0 out of 5 stars"}]
            elif star_rating == "CRITICAL":
                revs = [{"product_title": "Sony WH-1000XM5", "review_title": "Too pricey", "review_comment": "Awful clamp force and defective hinge.", "review_star_rating": "1.0 out of 5 stars"}]
            elif star_rating == "POSITIVE":
                revs = [{"product_title": "Sony WH-1000XM5", "review_title": "Best sound", "review_comment": "Crisp audio and long battery life.", "review_star_rating": "5.0 out of 5 stars"}]
            else:
                revs = [{"product_title": "Sony WH-1000XM5", "review_title": "Top pick", "review_comment": "Great noise cancellation overall.", "review_star_rating": "5.0 out of 5 stars"}]
            self._payload = {
                "status": "OK",
                "data": {"asin": "B09XS7JWHH", "country": "US", "total_ratings": 14000, "reviews": revs},
            }

        def json(self):
            return self._payload

    monkeypatch.setattr(Config, "LIVE_REVIEW_API_KEY", "test-rapidapi-key")
    monkeypatch.setattr(Config, "LIVE_API_MAX_PAGES", 5)
    monkeypatch.setattr(
        live_api.requests,
        "get",
        lambda *args, **kwargs: _BlockedPage2Resp(kwargs.get("params", {})),
    )

    res = client.post(
        "/api/analyze-url",
        json={"url": "https://www.amazon.com/dp/B09XS7JWHH"},
    )
    assert res.status_code == 200
    d = res.get_json()
    assert d["data_mode"] == "Live API"
    assert d["summary"]["total"] == 4
    assert "MOST_RECENT" in d["mode_reason"]

    # Direct Paste / JSON Importer for anti-bot restricted sites like Flipkart
    imp_res = client.post(
        "/api/import-reviews",
        json={
            "product_url": "https://www.flipkart.com/boat-rockerz-450/p/itm999?pid=FK777",
            "raw_input": (
                "5 | Paisa vasool headphones! Awsm sound quality and long battery backup.\n"
                "1 | Bakwas product, broken band in 2 days and terrible support."
            ),
        },
    )
    assert imp_res.status_code == 200
    imp_data = imp_res.get_json()
    assert imp_data["data_mode"] == "Direct Import"
    assert imp_data["saved_count"] == 2
    assert imp_data["product"]["platform"] == "Flipkart"

    # Subsequent URL analysis should immediately load Cached imported reviews
    cached_res = client.post(
        "/api/analyze-url",
        json={"url": "https://www.flipkart.com/boat-rockerz-450/p/itm999?pid=FK777"},
    )
    assert cached_res.status_code == 200
    assert cached_res.get_json()["data_mode"] == "Cached"
    assert cached_res.get_json()["summary"]["total"] == 2


def test_demo_showcase_page_and_dry_run_import(client):
    res = client.get("/demo")
    assert res.status_code == 200
    assert b"Interactive Live Demo Showcase" in res.data

    dry_res = client.post(
        "/api/import-reviews",
        json={
            "platform": "Flipkart",
            "save": False,
            "raw_input": "5 | Paisa vasool! Awsm qlty.\n1 | Delivery late, though product quality is super good.",
        },
    )
    assert dry_res.status_code == 200
    d = dry_res.get_json()
    assert d["saved_count"] == 0
    assert d["summary"]["total"] == 2
