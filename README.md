# Sentiment Analysis of E-Commerce Product Reviews using Machine Learning (VTU BCS586)

A full-stack, imbalance-aware NLP & Machine Learning web application built with **Flask**, **Scikit-Learn**, **NLTK**, **SQLite**, **Bootstrap 5**, and **Chart.js**.

## 6-Stage Proposed System Architecture

1. **Customer Reviews Ingestion** (`ml/dataset.py`, `ml/insights.py`, `backend/routes.py`)
   - **Universal Store URL Analyzer**: Accepts any valid `http://` or `https://` product URL across Flipkart, Myntra, Amazon, Meesho, eBay, Walmart, or any store, extracting platform, product ID/slug, and inferred category while transparently distinguishing `Live API`, `Cached`, `CSV Upload`, and `Multi-Platform Demo` data modes (never fabricating live scraped reviews).
   - **Batch CSV Upload**, **Single-Review Live Predictor**, and a **100,000-review imbalanced SQLite dataset** (75,000 Positive / 25,000 Negative sourced from `McAuley-Lab/Amazon-Reviews-2023` + curated multi-platform showcase reviews).
2. **Text Pre-processing Pipeline** (`ml/preprocessor.py`)
   - Lowercasing, HTML/URL/symbol cleaning, negation-preserving stop-word removal, and Porter stemming (NLTK with offline-safe fallback). Preserves original text alongside cleaned text.
3. **Feature Extraction** (`ml/features.py`)
   - Unigram + Bigram `TfidfVectorizer` for classical ML models and a `BERT / DistilBERT` contextual embedding pipeline (Hugging Face `transformers` when available, with a fast CPU-safe subword + semantic SVD fallback).
4. **Imbalance-Aware Multi-Model Classification & Auto Best-Model Selection** (`ml/trainer.py`)
   - Stratified 80/20 split with `class_weight="balanced"` / balanced sample weights across all 5 classifiers:
     1. Logistic Regression (LR)
     2. Support Vector Machine (SVM)
     3. Random Forest (RF)
     4. CatBoost (or imbalance-weighted Gradient Boosting fallback)
     5. BERT / DistilBERT Classifier
   - Automatically selects the top model using `0.45 * Macro-F1 + 0.35 * Negative-Class Recall + 0.20 * ROC-AUC` and saves `models/best_model.pkl`, `models/tfidf_vectorizer.pkl`, and `models/benchmark_results.json` via Joblib.
5. **Imbalance-Aware Evaluation**
   - Tracks Accuracy, Precision, Recall, Negative-Class Recall, F1-Score, ROC-AUC, and Confusion Matrices with interactive Chart.js visualizations.
6. **Sentiment Output & Value-Add Insights** (`ml/insights.py`, `ml/predictor.py`)
   - Outputs Positive/Negative sentiment with confidence probability, 6-aspect sentiment breakdown (**Battery, Quality, Delivery, Price, Durability, Support**), and a **Low-Quality / Gibberish Review Warning** badge.

## Quick Start

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ml.trainer
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Routes
- `/` — Full-screen Welcome splash page
- `/home` — Workspace hub & 6-stage architecture
- `/analyze` — Universal URL, Single-Review, and Batch CSV analyzer
- `/dashboard` — Multi-platform & aspect analytics dashboard
- `/reviews` — Searchable & filterable SQLite reviews explorer
- `/models` — 5-model benchmark comparison & retraining
