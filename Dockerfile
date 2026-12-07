FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

ENV NUMBA_CACHE_DIR=/tmp

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py chicken_audio.onnx ./

EXPOSE 7860

CMD uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}