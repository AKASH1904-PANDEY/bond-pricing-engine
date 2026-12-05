# Base image pinned to an exact CPython patch release + Debian release.
FROM python:3.13.18-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HYPOTHESIS_STORAGE_DIRECTORY=/tmp/hypothesis \
    MYPY_CACHE_DIR=/tmp/mypy \
    RUFF_CACHE_DIR=/tmp/ruff

WORKDIR /app

# Dependencies first (layer cache). Every package is pinned AND hash-verified.
COPY requirements.txt ./
RUN pip install --require-hashes --no-deps -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data
COPY scripts ./scripts

RUN useradd --create-home --uid 10001 app && mkdir -p /app/out && chown -R app /app
USER app

ENTRYPOINT ["bash", "scripts/run_all.sh"]
