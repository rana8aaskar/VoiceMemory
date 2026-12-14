FROM python:3.12-slim

# ffmpeg is required for audio conversion/clipping.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (better layer caching).
# Default: full requirements (local embeddings). For low-memory cloud-embedding deploy,
# build with: --build-arg REQUIREMENTS=requirements.deploy.txt
ARG REQUIREMENTS=requirements.txt
COPY requirements.txt requirements.deploy.txt ./
RUN pip install --no-cache-dir -r ${REQUIREMENTS}

# Copy application code.
COPY app ./app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Render provides PORT; HF Spaces expects 7860 by default.
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
