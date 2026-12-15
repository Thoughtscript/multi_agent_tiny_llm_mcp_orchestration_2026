FROM python:3.12-slim

WORKDIR /app
COPY supervisor/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY supervisor/main.py supervisor/index.html ./
COPY common ./common

ENV PYTHONUNBUFFERED=1
