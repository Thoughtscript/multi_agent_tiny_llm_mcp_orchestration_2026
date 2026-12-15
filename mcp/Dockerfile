FROM python:3.12-slim

WORKDIR /app
COPY mcp/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY mcp/server.py .
COPY common ./common

ENV PYTHONUNBUFFERED=1
