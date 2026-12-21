# Minimal toolchain image for portable AGCoord overflow checks.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/howhard-cache/fastembed \
    HF_HOME=/opt/howhard-cache/huggingface

RUN apt-get update && \
    apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml /tmp/pyproject.toml

RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -c "import pathlib, tomllib; d = tomllib.loads(pathlib.Path('/tmp/pyproject.toml').read_text(encoding='utf-8')); deps = d['project']['dependencies'] + d['project']['optional-dependencies']['test'] + d['project']['optional-dependencies']['docs']; pathlib.Path('/tmp/requirements.txt').write_text('\n'.join(deps) + '\n', encoding='utf-8')" && \
    python -m pip install --no-cache-dir -r /tmp/requirements.txt && \
    rm -f /tmp/pyproject.toml /tmp/requirements.txt

RUN mkdir -p /opt/howhard-cache/fastembed /opt/howhard-cache/huggingface && \
    python -c "from fastembed import TextEmbedding; from huggingface_hub import snapshot_download; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/opt/howhard-cache/fastembed', threads=1); snapshot_download('Xenova/ms-marco-MiniLM-L-4-v2', revision='e8fdba61d478d042b338f7bcf7ba4e48ed7d46d7', allow_patterns=['*.json', '*.txt', 'onnx/model_quantized.onnx'])" && \
    chmod -R a+rX /opt/howhard-cache

RUN python -c "import pathlib, site; pathlib.Path(site.getsitepackages()[0], 'howhard-workspace.pth').write_text('/workspace/src\n', encoding='utf-8')"

WORKDIR /workspace
