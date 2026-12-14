# syntax=docker/dockerfile:1
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=10 \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_DOWNLOAD_TIMEOUT=60

COPY requirements.txt .
# CPU-only Torch avoids the multi-GB CUDA/Triton wheels from PyPI.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.8,<3" \
    && pip install -r requirements.txt
COPY init_model.py server.py ./

RUN mkdir -p "$HF_HOME"
