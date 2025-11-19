FROM python:3.11-slim

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc libpq-dev curl && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install deps (requirements path relative to build context)
COPY ./requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Feature cache dir
RUN mkdir -p /app/.cache/features

# Ensure imports resolve when /app is bind-mounted
ENV PYTHONPATH=/app

# Default command (overridden by compose services)
CMD ["bash", "-lc", "python -V && pip -V && ls -la /app"]
