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
# Migraciones + entrypoint: el contenedor aplica `alembic upgrade head` antes
# de arrancar (IG_RUN_MIGRATIONS=false para desactivarlo, p. ej. con réplicas).
COPY --chown=app:app alembic.ini ./alembic.ini
COPY --chown=app:app alembic ./alembic
COPY --chown=app:app --chmod=755 scripts/entrypoint.sh /app/entrypoint.sh
# Los CLI de claves, que el README ejecuta dentro del contenedor
# (`docker compose exec gateway python scripts/create_key.py ...`). Solo los .py:
# el entrypoint ya tiene su sitio en /app/entrypoint.sh.
COPY --chown=app:app scripts/*.py ./scripts/

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    IG_MODELS_CONFIG_PATH=/app/config/models.yaml \
    IG_PRICES_CONFIG_PATH=/app/config/prices.yaml

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["uvicorn", "--factory", "inferagate.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
