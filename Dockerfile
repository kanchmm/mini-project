FROM python:3.12-slim

# Hugging Face Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    FLASK_DEBUG=false \
    ENABLE_HF_BERT=auto \
    DISABLE_GPU_FINETUNE=true

WORKDIR /app

COPY --chown=user:user requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir transformers>=4.44.0 huggingface_hub>=0.24.0 \
    && python -c "import nltk; nltk.download('stopwords', quiet=True)"

COPY --chown=user:user . .

RUN mkdir -p data models database && chown -R user:user /app

USER user

EXPOSE 7860

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 300 app:app"]
