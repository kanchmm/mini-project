"""Application entry point for the VTU BCS586 E-Commerce Sentiment Analysis Web App."""

from flask import Flask, jsonify

from backend.hf_bootstrap import bootstrap_hf_artifacts
from backend.routes import main_bp
from config import Config
from database.db import get_dashboard_analytics, seed_database
from ml.predictor import predictor


def create_app(test_config: dict | None = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder="frontend/templates",
        static_folder="frontend/static",
    )
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    db_path = app.config.get("DATABASE_PATH", Config.DATABASE_PATH)

    # Ensure database is initialized/seeded and ML artifacts are ready
    if not app.config.get("SKIP_STARTUP_SEED", False):
        bootstrap_hf_artifacts()
        seed_database(db_path=db_path)
        get_dashboard_analytics(db_path=db_path)
        predictor.ensure_loaded()

    app.register_blueprint(main_bp)

    @app.errorhandler(404)
    def not_found(_err):
        return jsonify({"error": "Endpoint or page not found."}), 404

    @app.errorhandler(413)
    def too_large(_err):
        return jsonify({"error": "Uploaded file exceeds 25 MB limit."}), 413

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
