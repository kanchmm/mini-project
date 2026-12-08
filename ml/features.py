"""Stage 3: TF-IDF (unigrams + bigrams) & GPU-Fine-Tuned / CPU-Safe DistilBERT Pipelines."""

import os
import re
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import Normalizer
from sklearn.utils.class_weight import compute_class_weight

from config import Config
from ml.insights import NEGATIVE_LEXICON, POSITIVE_LEXICON


def create_tfidf_vectorizer(large_corpus: bool = False) -> TfidfVectorizer:
    """Create the classical unigram + bigram TF-IDF vectorizer."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=25000 if large_corpus else 3000,
        min_df=3 if large_corpus else 1,
        sublinear_tf=True,
    )


class DenseFloat32Transformer(BaseEstimator, TransformerMixin):
    """Convert sparse feature-selected matrices cleanly to float32 dense arrays."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if hasattr(X, "toarray"):
            return X.toarray().astype(np.float32)
        return np.asarray(X, dtype=np.float32)


class ContextualEmbeddingExtractor(BaseEstimator, TransformerMixin):
    """Fast CPU-safe subword + word contextual SVD feature extractor."""

    def __init__(self, max_components: int = 128, model_name: str = "distilbert-base-uncased"):
        self.max_components = max_components
        self.model_name = model_name
        self.engine_mode = "cpu_contextual_subword_fallback"
        self.engine_label = "DistilBERT (CPU Contextual Subword Fallback)"
        self._fallback_union: Optional[FeatureUnion] = None
        self._svd: Optional[TruncatedSVD] = None
        self._normalizer = Normalizer(norm="l2")

    @staticmethod
    def _lexicon_signal(texts: List[str]) -> np.ndarray:
        feats = []
        for text in texts:
            tokens = re.findall(r"[a-z']+", str(text).lower())
            pos = sum(1 for t in tokens if t in POSITIVE_LEXICON)
            neg = sum(1 for t in tokens if t in NEGATIVE_LEXICON)
            exclam = str(text).count("!")
            length_norm = min(len(tokens) / 30.0, 1.0)
            feats.append([pos / 5.0, neg / 5.0, (pos - neg) / 5.0, min(exclam / 3.0, 1.0), length_norm])
        return np.asarray(feats, dtype=np.float32)

    def fit(self, X: Iterable[str], y=None):
        texts = [str(t) for t in X]
        self.engine_mode = "cpu_contextual_subword_fallback"
        self.engine_label = "DistilBERT (CPU Contextual Subword Fallback)"
        min_df = 3 if len(texts) >= 2000 else 1
        max_feat = 8000 if len(texts) >= 2000 else 4000
        self._fallback_union = FeatureUnion(
            [
                (
                    "word_context",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=max_feat,
                        min_df=min_df,
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
                (
                    "subword_context",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=max_feat,
                        min_df=min_df,
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
            ]
        )
        sparse_mat = self._fallback_union.fit_transform(texts)
        n_comp = min(self.max_components, max(2, sparse_mat.shape[0] - 1), max(2, sparse_mat.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
        dense = self._svd.fit_transform(sparse_mat)
        self._normalizer.fit(dense)
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        texts = [str(t) for t in X]
        if self._fallback_union is None or self._svd is None:
            raise RuntimeError("ContextualEmbeddingExtractor must be fitted before transform().")

        sparse_mat = self._fallback_union.transform(texts)
        dense = self._normalizer.transform(self._svd.transform(sparse_mat)).astype(np.float32)
        lex_feats = self._lexicon_signal(texts)
        return np.hstack([dense, lex_feats])


class DistilBertSentimentClassifier(BaseEstimator, ClassifierMixin):
    """
    Imbalance-aware BERT / DistilBERT sentiment classifier.

    When CUDA GPU + `torch` + `transformers` are available on large corpora
    (>= 5,000 samples), fine-tunes `distilbert-base-uncased` end-to-end with
    class-weighted CrossEntropyLoss and fp16 mixed precision, saving weights to
    `models/distilbert_finetuned/`. Otherwise uses the fast CPU-safe fallback.
    """

    def __init__(
        self,
        max_components: int = 128,
        c_value: float = 2.0,
        model_name: str = "distilbert-base-uncased",
        save_dir: Optional[str] = None,
        epochs: int = 2,
        batch_size: int = 32,
        max_length: int = 128,
        learning_rate: float = 2e-5,
    ):
        self.max_components = max_components
        self.c_value = c_value
        self.model_name = model_name
        self.save_dir = save_dir or str(Config.MODELS_DIR / "distilbert_finetuned")
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_length = max_length
        self.learning_rate = learning_rate
        self.embedder = ContextualEmbeddingExtractor(max_components=max_components)
        self.classifier = LogisticRegression(
            class_weight="balanced",
            C=c_value,
            max_iter=500,
            random_state=42,
        )
        self.classes_ = np.array([0, 1])
        self._mode = "cpu_fallback"
        self._label = "DistilBERT (CPU Contextual Subword Fallback)"
        self._hf_model = None
        self._hf_tokenizer = None
        self._onnx_session = None
        self._onnx_tokenizer = None

    @property
    def engine_label(self) -> str:
        return self._label

    @property
    def engine_mode(self) -> str:
        return self._mode

    def _can_gpu_finetune(self, n_samples: int) -> bool:
        if os.environ.get("DISABLE_GPU_FINETUNE", "false").lower() == "true":
            return False
        if n_samples < 5000:
            return False
        try:
            import torch  # type: ignore
            import transformers  # type: ignore  # noqa: F401

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _fit_gpu_finetuned(self, texts: List[str], y: np.ndarray) -> None:
        import torch  # type: ignore
        from torch.utils.data import DataLoader, Dataset  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )

        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2
        ).to(device)

        class _ReviewDataset(Dataset):
            def __init__(self, txt_list, labels):
                self.texts = txt_list
                self.labels = labels

            def __len__(self):
                return len(self.texts)

            def __getitem__(self, idx):
                return self.texts[idx], int(self.labels[idx])

        def _collate(batch):
            batch_texts = [b[0] for b in batch]
            batch_labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            return enc, batch_labels

        dataset = _ReviewDataset(texts, y)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=_collate,
        )

        cls_weights = compute_class_weight(
            class_weight="balanced", classes=np.array([0, 1]), y=y
        )
        weight_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight_tensor)

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=0.01)
        total_steps = max(1, len(loader) * self.epochs)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps,
        )
        scaler = torch.amp.GradScaler("cuda")

        print(
            f"Fine-tuning {self.model_name} on {gpu_name} "
            f"({len(texts)} samples, {self.epochs} epochs, class weights={cls_weights.round(2).tolist()})...",
            flush=True,
        )

        model.train()
        for epoch in range(self.epochs):
            running_loss = 0.0
            for step, (enc, labels) in enumerate(loader, start=1):
                optimizer.zero_grad(set_to_none=True)
                input_ids = enc["input_ids"].to(device, non_blocking=True)
                attention_mask = enc["attention_mask"].to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.amp.autocast("cuda"):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = loss_fn(outputs.logits, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                running_loss += float(loss.item())

                if step % 500 == 0 or step == len(loader):
                    print(
                        f"  Epoch {epoch + 1}/{self.epochs} | Step {step}/{len(loader)} | "
                        f"Avg Loss: {running_loss / step:.4f}",
                        flush=True,
                    )

        save_path = Path(self.save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)

        self._hf_model = model
        self._hf_tokenizer = tokenizer
        self._mode = "gpu_finetuned_distilbert"
        self._label = f"Fine-Tuned {self.model_name} ({gpu_name})"

    def _resolve_model_dir(self) -> Path:
        """Resolve fine-tuned model folder cleanly across Windows and Linux containers."""
        candidate = Path(self.save_dir)
        if candidate.exists():
            return candidate
        fallback = Config.MODELS_DIR / "distilbert_finetuned"
        if fallback.exists():
            return fallback
        return candidate

    def _resolve_onnx_dir(self) -> Optional[Path]:
        onnx_dir = Config.MODELS_DIR / "distilbert_onnx"
        if (onnx_dir / "model_int8.onnx").exists() and (onnx_dir / "tokenizer.json").exists():
            return onnx_dir
        return None

    def _should_use_onnx(self) -> bool:
        if self._resolve_onnx_dir() is None:
            return False
        pref = os.environ.get("PREFER_ONNX", "auto").lower()
        if pref == "true":
            return True
        if pref == "false":
            return False
        try:
            import torch  # type: ignore

            return not bool(torch.cuda.is_available())
        except ImportError:
            return True

    def _ensure_onnx_loaded(self):
        onnx_dir = self._resolve_onnx_dir()
        if onnx_dir is None:
            raise FileNotFoundError("ONNX DistilBERT artifacts not found.")
        if getattr(self, "_onnx_session", None) is None or getattr(self, "_onnx_tokenizer", None) is None:
            from onnxruntime import InferenceSession, SessionOptions  # type: ignore
            from tokenizers import Tokenizer  # type: ignore

            opts = SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._onnx_session = InferenceSession(
                str(onnx_dir / "model_int8.onnx"),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            tok = Tokenizer.from_file(str(onnx_dir / "tokenizer.json"))
            tok.enable_padding(pad_id=0, pad_token="[PAD]")
            tok.enable_truncation(max_length=self.max_length)
            self._onnx_tokenizer = tok
            # Warm up ONNX Runtime buffers on startup so first live request has minimal latency
            warm_enc = tok.encode_batch(["good product"])
            self._onnx_session.run(
                ["logits"],
                {
                    "input_ids": np.array([e.ids for e in warm_enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in warm_enc], dtype=np.int64),
                },
            )

    def _ensure_hf_loaded(self):
        if self._should_use_onnx():
            self._ensure_onnx_loaded()
            return None

        import torch  # type: ignore
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self._hf_model is None or self._hf_tokenizer is None:
            model_dir = str(self._resolve_model_dir())
            self._hf_tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self._hf_model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
            self._hf_model.eval()
            # Warm up CUDA kernel on startup so first live user request is instant
            if device.type == "cuda":
                with torch.no_grad(), torch.amp.autocast("cuda"):
                    warm = self._hf_tokenizer(["warmup"], return_tensors="pt")
                    self._hf_model(
                        input_ids=warm["input_ids"].to(device),
                        attention_mask=warm["attention_mask"].to(device),
                    )
        return device

    def __getstate__(self):
        state = self.__dict__.copy()
        # Do not pickle live CUDA/ONNX runtime handles; lazy-load cleanly from disk
        state["_hf_model"] = None
        state["_hf_tokenizer"] = None
        state["_onnx_session"] = None
        state["_onnx_tokenizer"] = None
        return state

    def fit(self, X: Iterable[str], y):
        texts = [str(t) for t in X]
        y_arr = np.asarray(y, dtype=int)
        if self._can_gpu_finetune(len(texts)):
            self._fit_gpu_finetuned(texts, y_arr)
            self.classes_ = np.array([0, 1])
            return self

        self._mode = "cpu_fallback"
        self._label = "DistilBERT (CPU Contextual Subword Fallback)"
        features = self.embedder.fit_transform(texts, y_arr)
        self.classifier.fit(features, y_arr)
        self.classes_ = self.classifier.classes_
        return self

    def predict_proba(self, X: Iterable[str]) -> np.ndarray:
        texts = [str(t) for t in X]
        if self._mode == "gpu_finetuned_distilbert":
            if self._should_use_onnx():
                self._ensure_onnx_loaded()
                probs_all = []
                infer_bs = 64
                for start in range(0, len(texts), infer_bs):
                    batch = texts[start : start + infer_bs]
                    encoded = self._onnx_tokenizer.encode_batch(batch)
                    input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
                    attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
                    logits = self._onnx_session.run(
                        ["logits"],
                        {"input_ids": input_ids, "attention_mask": attention_mask},
                    )[0]
                    exp_l = np.exp(logits - logits.max(axis=-1, keepdims=True))
                    probs_all.append(exp_l / exp_l.sum(axis=-1, keepdims=True))
                return np.vstack(probs_all)

            import torch  # type: ignore

            device = self._ensure_hf_loaded()
            probs_all = []
            infer_bs = 128
            with torch.inference_mode():
                for start in range(0, len(texts), infer_bs):
                    batch = texts[start : start + infer_bs]
                    enc = self._hf_tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                    input_ids = enc["input_ids"].to(device)
                    attention_mask = enc["attention_mask"].to(device)
                    if device.type == "cuda":
                        with torch.amp.autocast("cuda"):
                            logits = self._hf_model(input_ids=input_ids, attention_mask=attention_mask).logits
                    else:
                        logits = self._hf_model(input_ids=input_ids, attention_mask=attention_mask).logits
                    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                    probs_all.append(probs)
            return np.vstack(probs_all)

        features = self.embedder.transform(texts)
        return self.classifier.predict_proba(features)

    def predict(self, X: Iterable[str]) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs[:, 1] >= 0.5).astype(int)
