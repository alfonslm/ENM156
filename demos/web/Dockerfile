# The browser demo (#107), with CPU-only PyTorch. Build from the repository root:
#
#   docker build -f demos/web/Dockerfile -t enm156-demo .
#   docker run -p 127.0.0.1:8000:8000 -v ./models:/models enm156-demo
#
# Dockerfile.dockerignore next to this file keeps the build context to what is copied.
FROM python:3.11-slim

WORKDIR /app

# pesq has no wheels, so it is compiled; the compiler is removed in the same layer.
COPY requirements.txt .
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt \
 && apt-get purge -y build-essential \
 && apt-get autoremove -y \
 && rm -rf /var/lib/apt/lists/*

# denoiser finds the repository by its config.toml, and reads its defaults from it.
COPY config.toml .
COPY src/ src/

# The default checkpoints are downloaded here, at build time, so the image works
# offline. Copied before the rest of demos/web/, so code changes don't download again.
ARG MODELS_RELEASE=https://github.com/supersonic-lumina/ENM156/releases/download/demo-models
COPY demos/web/fetch_defaults.py demos/web/default-models.sha256 demos/web/
RUN python demos/web/fetch_defaults.py "$MODELS_RELEASE" /app/default-models

COPY demos/web/ demos/web/

RUN useradd --create-home demo && mkdir /models
USER demo
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python", "demos/web/server.py", "--models", "/app/default-models", "/models", "--host", "0.0.0.0"]
