FROM python:3.11-slim

LABEL maintainer="maintainer@example.com"
LABEL description="RAG Experiments - Pipeline tools for embedding, indexing, and evaluation"
LABEL version="0.1.0"

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# PyTorch with CUDA 12.1 (needed for GPU embedding step)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121

# AWS CLI v2 (for S3 sync in Argo Workflows)
RUN curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip" \
    && unzip awscliv2.zip \
    && ./aws/install \
    && rm -rf awscliv2.zip aws

# Python dependencies (layer cached until requirements-docker.txt changes)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Application code
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY config/ ./config/
COPY experiments/ ./experiments/

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

CMD ["/bin/bash"]
