"""Stage 4 + Stage 6 Inference Engine: Loads Joblib artifacts & produces predictions + insights."""

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from config import Config
from ml.insights import (
    analyze_aspect_sentiments,
    assess_review_quality,
    detect_rating_mismatch,
    extract_aspect_clauses,
)
from ml.preprocessor import clean_and_preprocess, normalize_slang_and_typos, preprocess_text
from ml.trainer import train_and_evaluate


class SentimentPredictor:
    """Thread-safe singleton-friendly predictor wrapping the winning ML model."""

    def __init__(
        self,
        best_model_path: Optional[Path] = None,
        tfidf_path: Optional[Path] = None,
        benchmark_path: Optional[Path] = None,
    ):
        self.best_model_path = best_model_path or Config.BEST_MODEL_PATH
        self.tfidf_path = tfidf_path or Config.TFIDF_VECTORIZER_PATH
        self.benchmark_path = benchmark_path or Config.BENCHMARK_RESULTS_PATH
        self._lock = threading.Lock()
        self._model = None
        self._tfidf = None
        self._benchmark: Optional[Dict[str, Any]] = None

    def ensure_loaded(self, force_reload: bool = False) -> None:
        with self._lock:
            if (
                not force_reload
                and self._model is not None
                and self._tfidf is not None
                and self._benchmark is not None
            ):
                return

            if (
                not self.best_model_path.exists()
                or not self.tfidf_path.exists()
                or not self.benchmark_path.exists()
            ):
                train_and_evaluate(models_dir=self.best_model_path.parent)

            self._model = joblib.load(self.best_model_path)
            self._tfidf = joblib.load(self.tfidf_path)
            with self.benchmark_path.open("r", encoding="utf-8") as fh:
                self._benchmark = json.load(fh)
            if getattr(self._model, "_mode", "") == "gpu_finetuned_distilbert" and hasattr(self._model, "_ensure_hf_loaded"):
                self._model._ensure_hf_loaded()

    def get_benchmark(self) -> Dict[str, Any]:
        self.ensure_loaded()
        assert self._benchmark is not None
        return self._benchmark

    def reload(self) -> Dict[str, Any]:
        self.ensure_loaded(force_reload=True)
        return self.get_benchmark()

    def _score_texts_pos_prob(self, texts: List[str]) -> List[float]:
        """Return positive-class probability (0..1) for each raw text/clause."""
        if not texts:
            return []
        assert self._model is not None and self._tfidf is not None and self._benchmark is not None
        input_type = self._benchmark.get("best_model_input_type", "tfidf")
        if input_type == "raw_text":
            norm_texts = [normalize_slang_and_typos(t) for t in texts]
            prob_mat = np.asarray(self._model.predict_proba(norm_texts))
        elif input_type == "tfidf_dense":
            cleaned = [preprocess_text(t) for t in texts]
            vec = self._tfidf.transform(cleaned).toarray()
            prob_mat = np.asarray(self._model.predict_proba(vec))
        else:
            cleaned = [preprocess_text(t) for t in texts]
            vec = self._tfidf.transform(cleaned)
            prob_mat = np.asarray(self._model.predict_proba(vec))
        return [float(p) for p in prob_mat[:, 1]]

    def predict_one(self, review_text: str, rating: Optional[float] = None) -> Dict[str, Any]:
        """Run full Stages 2-6 pipeline on a single review."""
        self.ensure_loaded()
        assert self._model is not None and self._tfidf is not None and self._benchmark is not None

        prep = clean_and_preprocess(review_text)
        original_text = str(prep["original_text"])
        normalized_text = str(prep["normalized_text"])
        cleaned_text = str(prep["cleaned_text"])
        input_type = self._benchmark.get("best_model_input_type", "tfidf")

        # Extract aspect clauses upfront so review + clauses run in a single DistilBERT/TF-IDF forward pass
        extracted = extract_aspect_clauses(normalized_text)
        unique_clauses: List[str] = []
        seen_clauses = set()
        for info in extracted.values():
            if info["mentioned"]:
                for c in info["clauses"]:
                    if c not in seen_clauses:
                        seen_clauses.add(c)
                        unique_clauses.append(c)

        if input_type == "raw_text":
            batch_inputs = [normalized_text] + [normalize_slang_and_typos(c) for c in unique_clauses]
            prob_mat = np.asarray(self._model.predict_proba(batch_inputs))
            probs = prob_mat[0]
            clause_probs = dict(zip(unique_clauses, [float(p) for p in prob_mat[1:, 1]]))
        elif input_type == "tfidf_dense":
            batch_clean = [cleaned_text] + [preprocess_text(c) for c in unique_clauses]
            vec = self._tfidf.transform(batch_clean).toarray()
            prob_mat = np.asarray(self._model.predict_proba(vec))
            probs = prob_mat[0]
            clause_probs = dict(zip(unique_clauses, [float(p) for p in prob_mat[1:, 1]]))
        else:
            batch_clean = [cleaned_text] + [preprocess_text(c) for c in unique_clauses]
            vec = self._tfidf.transform(batch_clean)
            prob_mat = np.asarray(self._model.predict_proba(vec))
            probs = prob_mat[0]
            clause_probs = dict(zip(unique_clauses, [float(p) for p in prob_mat[1:, 1]]))

        neg_prob = float(probs[0])
        pos_prob = float(probs[1])
        label = 1 if pos_prob >= 0.5 else 0
        sentiment = "Positive" if label == 1 else "Negative"
        confidence = round(max(pos_prob, neg_prob) * 100.0, 2)

        aspects = analyze_aspect_sentiments(
            normalized_text,
            overall_sentiment=sentiment,
            precomputed_clause_probs=clause_probs,
        )
        quality = assess_review_quality(original_text)
        rating_mismatch = detect_rating_mismatch(rating, sentiment, confidence, aspects)

        return {
            "original_text": original_text,
            "normalized_text": normalized_text,
            "slang_normalized": bool(prep["slang_normalized"]),
            "cleaned_text": cleaned_text,
            "tokens": prep["tokens"],
            "preprocessing_engines": prep["engines"],
            "rating": rating,
            "sentiment": sentiment,
            "label": label,
            "confidence": confidence,
            "probabilities": {
                "positive": round(pos_prob * 100.0, 2),
                "negative": round(neg_prob * 100.0, 2),
            },
            "model_used": self._benchmark.get("best_model_name", "Best Model"),
            "aspects": aspects,
            "quality": quality,
            "rating_mismatch": rating_mismatch,
        }

    def predict_batch(
        self,
        review_texts: List[str],
        ratings: Optional[List[Optional[float]]] = None,
    ) -> List[Dict[str, Any]]:
        """Run Stages 2-6 pipeline over a batch of reviews efficiently."""
        self.ensure_loaded()
        assert self._model is not None and self._tfidf is not None and self._benchmark is not None

        if not review_texts:
            return []

        preps = [clean_and_preprocess(t) for t in review_texts]
        originals = [str(p["original_text"]) for p in preps]
        normalizeds = [str(p["normalized_text"]) for p in preps]
        cleaneds = [str(p["cleaned_text"]) for p in preps]
        input_type = self._benchmark.get("best_model_input_type", "tfidf")

        if input_type == "raw_text":
            prob_matrix = np.asarray(self._model.predict_proba(normalizeds))
        elif input_type == "tfidf_dense":
            vec = self._tfidf.transform(cleaneds).toarray()
            prob_matrix = np.asarray(self._model.predict_proba(vec))
        else:
            vec = self._tfidf.transform(cleaneds)
            prob_matrix = np.asarray(self._model.predict_proba(vec))

        # Collect all unique aspect clauses across the batch and score in one vectorized pass
        unique_clauses: List[str] = []
        seen_clauses = set()
        for norm_txt in normalizeds:
            extracted = extract_aspect_clauses(norm_txt)
            for info in extracted.values():
                if info["mentioned"]:
                    for c in info["clauses"]:
                        if c not in seen_clauses:
                            seen_clauses.add(c)
                            unique_clauses.append(c)

        clause_prob_map: Dict[str, float] = {}
        if unique_clauses:
            clause_scores = self._score_texts_pos_prob(unique_clauses)
            clause_prob_map = dict(zip(unique_clauses, clause_scores))

        results: List[Dict[str, Any]] = []
        model_name = self._benchmark.get("best_model_name", "Best Model")

        for idx, prep in enumerate(preps):
            neg_prob = float(prob_matrix[idx, 0])
            pos_prob = float(prob_matrix[idx, 1])
            label = 1 if pos_prob >= 0.5 else 0
            sentiment = "Positive" if label == 1 else "Negative"
            confidence = round(max(pos_prob, neg_prob) * 100.0, 2)
            original_text = originals[idx]
            normalized_text = normalizeds[idx]
            item_rating = ratings[idx] if ratings and idx < len(ratings) else None
            aspects = analyze_aspect_sentiments(
                normalized_text,
                overall_sentiment=sentiment,
                precomputed_clause_probs=clause_prob_map,
            )
            rating_mismatch = detect_rating_mismatch(item_rating, sentiment, confidence, aspects)
            results.append(
                {
                    "original_text": original_text,
                    "normalized_text": normalized_text,
                    "slang_normalized": bool(prep["slang_normalized"]),
                    "cleaned_text": cleaneds[idx],
                    "tokens": prep["tokens"],
                    "rating": item_rating,
                    "sentiment": sentiment,
                    "label": label,
                    "confidence": confidence,
                    "probabilities": {
                        "positive": round(pos_prob * 100.0, 2),
                        "negative": round(neg_prob * 100.0, 2),
                    },
                    "model_used": model_name,
                    "aspects": aspects,
                    "quality": assess_review_quality(original_text),
                    "rating_mismatch": rating_mismatch,
                }
            )
        return results


predictor = SentimentPredictor()
