"""Application configuration with built-in .env fallback."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_env_fallback(env_path: Path) -> None:
    """Load key=value pairs from .env if python-dotenv is unavailable."""
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path)
        return
    except ImportError:
        pass

    if not env_path.exists():
        return

    try:
        with env_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        pass


_load_env_fallback(BASE_DIR / ".env")


class Config:
    """Central configuration for Flask, SQLite, and ML artifacts."""

    BASE_DIR = BASE_DIR
    SECRET_KEY = os.environ.get("SECRET_KEY", "vtu-bcs586-sentiment-secret-key")
    DEBUG = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    _RENDER_PORT = os.environ.get("PORT")
    HOST = "0.0.0.0" if _RENDER_PORT else os.environ.get("FLASK_HOST", "127.0.0.1")
    PORT = int(_RENDER_PORT or os.environ.get("FLASK_PORT", "5000"))

    DATA_DIR = BASE_DIR / "data"
    MODELS_DIR = BASE_DIR / "models"
    DATABASE_DIR = BASE_DIR / "database"

    DATASET_PATH = DATA_DIR / "ecommerce_reviews.csv"
    DATABASE_PATH = Path(
        os.environ.get("DATABASE_PATH", str(DATABASE_DIR / "sentiment.db"))
    )

    BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
    TFIDF_VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
    BENCHMARK_RESULTS_PATH = MODELS_DIR / "benchmark_results.json"

    MAX_CONTENT_LENGTH = 25 * 1024 * 1024  # 25 MB CSV upload limit
    ALLOWED_EXTENSIONS = {"csv"}

    # Optional external API key if user connects a live review provider
    LIVE_REVIEW_API_KEY = os.environ.get("LIVE_REVIEW_API_KEY", "")
    LIVE_REVIEW_API_HOST = os.environ.get(
        "LIVE_REVIEW_API_HOST", "real-time-amazon-data.p.rapidapi.com"
    )
    LIVE_API_MAX_PAGES = max(
        1, min(10, int(os.environ.get("LIVE_API_MAX_PAGES", "5")))
    )
    AMAZON_REVIEW_COOKIE = os.environ.get("AMAZON_REVIEW_COOKIE", "").strip()
    ENABLE_LIVE_URL_METADATA = (
        os.environ.get("ENABLE_LIVE_URL_METADATA", "false").lower() == "true"
    )
