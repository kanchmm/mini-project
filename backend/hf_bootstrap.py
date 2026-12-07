"""Optional Hugging Face Hub bootstrap to download trained models & DB on Space startup."""

import gzip
import os
import shutil
from pathlib import Path

from config import Config


def _unpack_gz_db() -> None:
    """Unpack database/sentiment.db.gz -> database/sentiment.db if present."""
    gz_db = Config.DATABASE_DIR / "sentiment.db.gz"
    if gz_db.exists() and not Config.DATABASE_PATH.exists():
        Config.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(gz_db, "rb") as f_in, Config.DATABASE_PATH.open("wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        gz_db.unlink(missing_ok=True)
        print(f"Unpacked {gz_db.name} -> {Config.DATABASE_PATH}", flush=True)


def bootstrap_hf_artifacts() -> None:
    """
    Unpack bundled compressed SQLite DB if present, and if HF_ARTIFACT_REPO
    is set and models/best_model.pkl is missing locally, download models/
    and database/sentiment.db.gz from Hugging Face Hub.
    """
    _unpack_gz_db()

    repo_id = os.environ.get("HF_ARTIFACT_REPO", "").strip()
    if not repo_id:
        return

    if Config.BEST_MODEL_PATH.exists() and Config.DATABASE_PATH.exists():
        return

    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError:
        return

    token = os.environ.get("HF_TOKEN") or None
    local_dir = Path(Config.BASE_DIR) if hasattr(Config, "BASE_DIR") else Path(__file__).resolve().parent.parent

    print(f"Bootstrapping model/database artifacts from Hugging Face Hub: {repo_id}...", flush=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type=os.environ.get("HF_ARTIFACT_REPO_TYPE", "model"),
        local_dir=str(local_dir),
        token=token,
    )
    _unpack_gz_db()
