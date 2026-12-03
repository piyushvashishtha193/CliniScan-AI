# CliniScan AI: API (port 8000) + Streamlit UI (port 8501, or $PORT).
# CPU-only image; Whisper runs int8 on CPU, so keep demo clips short.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WHISPER_DEVICE=cpu \
    WHISPER_COMPUTE_TYPE=int8 \
    DIARIZATION_DEVICE=cpu \
    HF_HOME=/app/data/hf-cache

WORKDIR /app

# CPU builds of torch first, so pyannote doesn't pull the multi-GB CUDA wheels
RUN pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY ui ./ui
COPY .streamlit ./.streamlit
COPY samples ./samples
COPY docker/start.sh ./start.sh
RUN chmod +x start.sh && mkdir -p data

# Non-root user (Hugging Face Spaces runs containers as uid 1000)
RUN useradd -m -u 1000 app && chown -R app /app
USER app

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["./start.sh"]
