# ============================================================================
# InferaGate — imagen multi-stage, usuario no root
# ============================================================================
# --- Etapa 1: builder --------------------------------------------------------
FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir ".[semantic]" \
    # psycopg2 para el compose con PostgreSQL:
    && /opt/venv/bin/pip install --no-cache-dir psycopg2-binary

# --- Etapa 2: runtime --------------------------------------------------------
FROM python:3.12-slim

RUN addgroup --system app && adduser --system --ingroup app app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app config ./config
COPY --chown=app:app evals ./evals

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    IG_MODELS_CONFIG_PATH=/app/config/models.yaml \
    IG_PRICES_CONFIG_PATH=/app/config/prices.yaml

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "--factory", "inferagate.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
