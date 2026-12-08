"""Stages 4 & 5: Imbalance-Aware 5-Model Training, Evaluation & Auto Best-Model Selection."""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import Config
from ml.dataset import ensure_dataset_csv
from ml.features import (
    DenseFloat32Transformer,
    DistilBertSentimentClassifier,
    create_tfidf_vectorizer,
)
from ml.preprocessor import normalize_slang_and_typos, preprocess_text


def _build_boosting_pipeline(n_features: int):
    """
    Build CatBoost (when installed) or memory-safe SelectKBest(chi2) +
    HistGradientBoostingClassifier(class_weight='balanced') fallback.
    """
    k_best = min(1500, max(10, n_features))
    try:
        from catboost import CatBoostClassifier  # type: ignore

        pipe = Pipeline(
            [
                ("select", SelectKBest(chi2, k=k_best)),
                ("dense", DenseFloat32Transformer()),
                (
                    "clf",
                    CatBoostClassifier(
                        iterations=350,
                        depth=6,
                        learning_rate=0.08,
                        auto_class_weights="Balanced",
                        thread_count=-1,
                        verbose=0,
                        random_seed=42,
                    ),
                ),
            ]
        )
        return pipe, "CatBoost", "SelectKBest(chi2) + CatBoost (auto_class_weights='Balanced')", True
    except Exception:
        pipe = Pipeline(
            [
                ("select", SelectKBest(chi2, k=k_best)),
                ("dense", DenseFloat32Transformer()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.1,
                        max_depth=8,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
        return (
            pipe,
            "CatBoost (HistGB Fallback)",
            "SelectKBest(chi2) + HistGradientBoosting(class_weight='balanced')",
            False,
        )


def _evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    train_time_ms: float,
) -> Dict[str, Any]:
    """Compute Stage 5 imbalance-aware classification metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    neg_recall = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    pos_recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = 0.5

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    selection_score = 0.45 * f1_macro + 0.35 * neg_recall + 0.20 * auc

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall": round(rec_macro, 4),
        "negative_recall": round(neg_recall, 4),
        "positive_recall": round(pos_recall, 4),
        "f1_score": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm,
        "selection_score": round(selection_score, 4),
        "train_time_ms": round(train_time_ms, 2),
    }


def train_and_evaluate(
    dataset_path: Optional[Path] = None,
    models_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Train and evaluate all 5 imbalance-aware models on a single stratified split,
    automatically select the best model, and persist Joblib + JSON artifacts.
    """
    csv_path = dataset_path or Config.DATASET_PATH
    out_dir = models_dir or Config.MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        ensure_dataset_csv(csv_path)

    df = pd.read_csv(csv_path)
    if "original_text" not in df.columns:
        raise ValueError("Dataset CSV must contain an 'original_text' column.")
    if "label" not in df.columns:
        raise ValueError("Dataset CSV must contain a 'label' column (1=Positive, 0=Negative).")

    df = df.dropna(subset=["original_text", "label"]).copy()
    if "cleaned_text" not in df.columns:
        df["cleaned_text"] = df["original_text"].astype(str).apply(preprocess_text)
    else:
        df["cleaned_text"] = df["cleaned_text"].fillna("").astype(str)
        empty_mask = df["cleaned_text"].str.strip() == ""
        if empty_mask.any():
            df.loc[empty_mask, "cleaned_text"] = df.loc[empty_mask, "original_text"].astype(str).apply(preprocess_text)

    X_clean = df["cleaned_text"].astype(str).tolist()
    X_raw = [normalize_slang_and_typos(t) for t in df["original_text"].astype(str).tolist()]
    y = df["label"].astype(int).to_numpy()
    large_corpus = len(df) >= 5000

    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, stratify=y, random_state=42
    )

    X_train_clean = [X_clean[i] for i in train_idx]
    X_test_clean = [X_clean[i] for i in test_idx]
    X_train_raw = [X_raw[i] for i in train_idx]
    X_test_raw = [X_raw[i] for i in test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    # Stage 3: TF-IDF Vectorizer (unigrams + bigrams)
    tfidf = create_tfidf_vectorizer(large_corpus=large_corpus)
    X_train_tfidf = tfidf.fit_transform(X_train_clean)
    X_test_tfidf = tfidf.transform(X_test_clean)

    results: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Any] = {}

    # 1. Logistic Regression (LR)
    t0 = time.perf_counter()
    lr = LogisticRegression(
        class_weight="balanced",
        C=2.0 if large_corpus else 5.0,
        solver="lbfgs",
        max_iter=500,
        random_state=42,
    )
    lr.fit(X_train_tfidf, y_train)
    lr_time = (time.perf_counter() - t0) * 1000
    lr_pred = lr.predict(X_test_tfidf)
    lr_prob = lr.predict_proba(X_test_tfidf)[:, 1]
    lr_metrics = _evaluate_predictions(y_test, lr_pred, lr_prob, lr_time)
    results.append({
        "key": "logistic_regression",
        "name": "Logistic Regression",
        "short_name": "LR",
        "feature_pipeline": f"TF-IDF (1,2-grams, {X_train_tfidf.shape[1]} dims)",
        "imbalance_strategy": "class_weight='balanced'",
        "input_type": "tfidf",
        **lr_metrics,
    })
    fitted_models["logistic_regression"] = lr

    # 2. Support Vector Machine (SVM)
    t0 = time.perf_counter()
    base_svm = LinearSVC(class_weight="balanced", C=0.6 if large_corpus else 1.0, random_state=42)
    svm = CalibratedClassifierCV(base_svm, cv=3, method="sigmoid")
    svm.fit(X_train_tfidf, y_train)
    svm_time = (time.perf_counter() - t0) * 1000
    svm_pred = svm.predict(X_test_tfidf)
    svm_prob = svm.predict_proba(X_test_tfidf)[:, 1]
    svm_metrics = _evaluate_predictions(y_test, svm_pred, svm_prob, svm_time)
    results.append({
        "key": "svm",
        "name": "Support Vector Machine",
        "short_name": "SVM",
        "feature_pipeline": f"TF-IDF (1,2-grams, {X_train_tfidf.shape[1]} dims)",
        "imbalance_strategy": "LinearSVC(class_weight='balanced') + Sigmoid Calibration",
        "input_type": "tfidf",
        **svm_metrics,
    })
    fitted_models["svm"] = svm

    # 3. Random Forest (RF)
    t0 = time.perf_counter()
    rf_jobs = 1 if (os.environ.get("RENDER") or os.environ.get("PORT")) else -1
    rf = RandomForestClassifier(
        n_estimators=120 if large_corpus else 250,
        max_depth=45 if large_corpus else 18,
        min_samples_leaf=3 if large_corpus else 2,
        max_features="sqrt" if large_corpus else 0.15,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=rf_jobs,
    )
    rf.fit(X_train_tfidf, y_train)
    rf_time = (time.perf_counter() - t0) * 1000
    rf_pred = rf.predict(X_test_tfidf)
    rf_prob = rf.predict_proba(X_test_tfidf)[:, 1]
    rf_metrics = _evaluate_predictions(y_test, rf_pred, rf_prob, rf_time)
    results.append({
        "key": "random_forest",
        "name": "Random Forest",
        "short_name": "RF",
        "feature_pipeline": f"TF-IDF (1,2-grams, {X_train_tfidf.shape[1]} dims)",
        "imbalance_strategy": "class_weight='balanced_subsample'",
        "input_type": "tfidf",
        **rf_metrics,
    })
    fitted_models["random_forest"] = rf

    # 4. CatBoost (or HistGradientBoosting fallback)
    boost_pipe, boost_name, boost_strategy, is_catboost = _build_boosting_pipeline(X_train_tfidf.shape[1])
    t0 = time.perf_counter()
    boost_pipe.fit(X_train_tfidf, y_train)
    boost_time = (time.perf_counter() - t0) * 1000
    boost_pred = boost_pipe.predict(X_test_tfidf).ravel().astype(int)
    boost_prob = boost_pipe.predict_proba(X_test_tfidf)[:, 1]
    boost_metrics = _evaluate_predictions(y_test, boost_pred, boost_prob, boost_time)
    results.append({
        "key": "catboost",
        "name": boost_name,
        "short_name": "CatBoost" if is_catboost else "HistGB/CatBoost",
        "feature_pipeline": f"TF-IDF (1,2-grams) -> Top-{min(1500, X_train_tfidf.shape[1])} Chi2",
        "imbalance_strategy": boost_strategy,
        "input_type": "tfidf",
        **boost_metrics,
    })
    fitted_models["catboost"] = boost_pipe

    # 5. BERT / DistilBERT Classifier
    t0 = time.perf_counter()
    bert_clf = DistilBertSentimentClassifier(max_components=128 if large_corpus else 96, c_value=2.0)
    bert_clf.fit(X_train_raw, y_train)
    bert_time = (time.perf_counter() - t0) * 1000
    bert_pred = bert_clf.predict(X_test_raw)
    bert_prob = bert_clf.predict_proba(X_test_raw)[:, 1]
    bert_metrics = _evaluate_predictions(y_test, bert_pred, bert_prob, bert_time)
    results.append({
        "key": "distilbert",
        "name": "BERT / DistilBERT",
        "short_name": "DistilBERT",
        "feature_pipeline": bert_clf.engine_label,
        "imbalance_strategy": "Contextual Embeddings + class_weight='balanced'",
        "input_type": "raw_text",
        **bert_metrics,
    })
    fitted_models["distilbert"] = bert_clf

    # Auto Best-Model Selection prioritizing imbalance-aware composite score
    best_entry = max(
        results,
        key=lambda r: (r["selection_score"], r["f1_score"], r["negative_recall"], r["roc_auc"]),
    )
    for r in results:
        r["is_best"] = r["key"] == best_entry["key"]

    best_model_obj = fitted_models[best_entry["key"]]

    # Save artifacts using Joblib
    best_model_path = out_dir / "best_model.pkl"
    tfidf_path = out_dir / "tfidf_vectorizer.pkl"
    benchmark_path = out_dir / "benchmark_results.json"

    joblib.dump(best_model_obj, best_model_path, compress=3)
    joblib.dump(tfidf, tfidf_path, compress=3)

    total_count = int(len(y))
    pos_count = int((y == 1).sum())
    neg_count = int((y == 0).sum())

    benchmark_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selection_criterion": "0.45 * Macro-F1 + 0.35 * Negative-Class Recall + 0.20 * ROC-AUC",
        "best_model_key": best_entry["key"],
        "best_model_name": best_entry["name"],
        "best_model_input_type": best_entry["input_type"],
        "best_model_metrics": best_entry,
        "dataset_summary": {
            "total_reviews": total_count,
            "train_size": int(len(y_train)),
            "test_size": int(len(y_test)),
            "positive_count": pos_count,
            "negative_count": neg_count,
            "positive_pct": round(pos_count * 100.0 / total_count, 1),
            "negative_pct": round(neg_count * 100.0 / total_count, 1),
            "imbalance_ratio": f"{round(pos_count / max(1, neg_count), 2)}:1",
        },
        "models": results,
    }

    with benchmark_path.open("w", encoding="utf-8") as fh:
        json.dump(benchmark_payload, fh, indent=2)

    return benchmark_payload


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Trained 5 models on {summary['dataset_summary']['total_reviews']} reviews.")
    print(f"Best Model Selected: {summary['best_model_name']} (Score={summary['best_model_metrics']['selection_score']})")
    for m in summary["models"]:
        print(
            f" - {m['name']}: Acc={m['accuracy']:.4f}, Prec={m['precision']:.4f}, "
            f"Rec={m['recall']:.4f}, NegRec={m['negative_recall']:.4f}, "
            f"F1={m['f1_score']:.4f}, AUC={m['roc_auc']:.4f}"
        )
