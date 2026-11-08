"""Fábrica de la aplicación FastAPI de InferaGate.

`create_app()` compone: settings → BD → configuración declarativa → router →
breakers → cachés → cliente httpx → middleware de auth → endpoints.
Arranque: ``uvicorn --factory inferagate.app:create_app``.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from inferagate import __version__
from inferagate.api.openai_compat import Gateway
from inferagate.api.openai_compat import router as api_router
from inferagate.auth.budget import BudgetLedger
from inferagate.auth.middleware import AuthMiddleware
from inferagate.cache.exact import ExactCache
from inferagate.cache.semantic import SemanticCache
from inferagate.config import load_models_config, load_prices_config
from inferagate.db import ensure_schema, make_engine, make_session_factory
from inferagate.routing.breaker import BreakerRegistry
from inferagate.routing.router import Router
from inferagate.settings import Settings
from inferagate.telemetry.cost import PriceBook
from inferagate.telemetry.logs import setup_logging

logger = logging.getLogger("inferagate.app")


def _redis_client(settings: Settings):
    """Cliente Redis async. Si la librería no conecta, la caché degrada a miss."""
    try:
        import redis.asyncio as aioredis

        return aioredis.from_url(settings.redis_url, decode_responses=True)
    except Exception as exc:  # pragma: no cover - defensivo
        logger.warning("Redis no disponible; caché exacta deshabilitada: %s", exc)
        return None


def create_app(
    settings: Settings | None = None,
    *,
    redis_client=None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Construye la app. Los parámetros keyword permiten inyección en tests."""
    settings = settings or Settings()
    setup_logging(settings.debug)

    engine = make_engine(settings.database_url)
    ensure_schema(engine, auto_create=settings.db_auto_create)  # Alembic manda; ver db.py
    session_factory = make_session_factory(engine)

    models_cfg = load_models_config(settings.models_config_path)
    prices_cfg = load_prices_config(settings.prices_config_path)

    client = http_client or httpx.AsyncClient(
        limits=httpx.Limits(
            max_connections=settings.http_max_connections,
            max_keepalive_connections=settings.http_max_keepalive_connections,
        )
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await client.aclose()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Pasarela LLM OpenAI-compatible con enrutado, cachés y cuotas.",
        lifespan=lifespan,
    )

    # Ledger compartido middleware ↔ gateway: reservas de peticiones en vuelo y
    # coste ya conocido pero aún no persistido.
    budget = BudgetLedger(session_factory)

    gateway = Gateway(
        settings=settings,
        model_router=Router(models_cfg),
        breakers=BreakerRegistry(
            failure_threshold=settings.breaker_failure_threshold,
            cooldown_seconds=settings.breaker_cooldown_seconds,
            probe_timeout_seconds=settings.breaker_probe_timeout_seconds,
        ),
        pricebook=PriceBook(prices_cfg),
        exact_cache=ExactCache(
            redis_client if redis_client is not None else _redis_client(settings),
            ttl_seconds=settings.cache_ttl_seconds,
        ),
        semantic_cache=SemanticCache(settings),
        http_client=client,
        session_factory=session_factory,
        budget=budget,
    )
    app.state.gateway = gateway
    app.state.settings = settings
    app.state.session_factory = session_factory
    app.state.budget = budget

    app.include_router(api_router)

    @app.get("/health")
    async def health():
        """Sonda de vida para orquestadores y smoke tests."""
        return {"status": "ok", "service": "inferagate", "version": __version__}

    @app.get("/metrics")
    async def metrics_endpoint():
        """Exposición Prometheus."""
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # Middleware ASGI puro (ver auth/middleware.py). add_middleware lo apila
    # por fuera de los routers, protegiendo todo /v1/*.
    app.add_middleware(
        AuthMiddleware,
        session_factory=session_factory,
        warning_ratio=settings.budget_warning_ratio,
        ledger=budget,
    )

    return app
