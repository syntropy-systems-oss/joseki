FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.9.3
WORKDIR /opt/joseki
ARG TORCH_EXTRA=cpu
COPY pyproject.toml uv.lock ./
# Install ONLY runtime ML/game dependencies — NEVER copy or install `joseki/` grading code into agent containers.
RUN uv sync --locked --extra ${TORCH_EXTRA} --no-dev --no-install-project --no-cache

ENV PATH="/opt/joseki/.venv/bin:${PATH}"
WORKDIR /workspace
