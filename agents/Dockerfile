FROM python:3.12-slim

WORKDIR /app
COPY agents/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY agents/server.py .
COPY common ./common

ENV PYTHONUNBUFFERED=1
