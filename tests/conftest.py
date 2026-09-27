"""Fixtures compartidas: app con SQLite temporal, configs YAML de prueba,
cliente ASGI (los backends externos se mockean con respx) y claves de API."""

from __future__ import annotations

import pytest
import yaml
from httpx import ASGITransport, AsyncClient

from inferagate.app import create_app
from inferagate.auth.middleware import hash_key
from inferagate.db import ApiKey
from inferagate.settings import Settings

MODELS_TEST = {
    "aliases": {
        "fast": {
            "description": "alias con fallback a-b",
            "backends": [
                {
                    "name": "backend-a",
                    "base_url": "http://backend-a.test/v1",
                    "api_key_env": None,
                    "model": "model-a",
                    "timeout": 5,
                    "max_context": 8192,
                },
                {
                    "name": "backend-b",
                    "base_url": "http://backend-b.test/v1",
                    "api_key_env": None,
                    "model": "model-b",
                    "timeout": 5,
                    "max_context": 8192,
                },
            ],
        },
        "solo": {
            "backends": [
                {
                    "name": "backend-solo",
                    "base_url": "http://backend-solo.test/v1",
                    "api_key_env": None,
                    "model": "model-solo",
                    "timeout": 5,
                    "max_context": 8192,
                }
            ]
        },
        "abtest": {
            "backends": [
                {
                    "name": "backend-a",
                    "base_url": "http://backend-a.test/v1",
                    "api_key_env": None,
                    "model": "model-a",
                    "timeout": 5,
                    "max_context": 8192,
                },
                {
                    "name": "backend-b",
                    "base_url": "http://backend-b.test/v1",
                    "api_key_env": None,
                    "model": "model-b",
                    "timeout": 5,
                    "max_context": 8192,
                },
            ],
            "ab": {"enabled": True, "weight_first": 1.0},
        },
        "embed": {
            "backends": [
                {
                    "name": "backend-emb",
                    "base_url": "http://backend-emb.test/v1",
                    "api_key_env": None,
                    "model": "model-emb",
                    "timeout": 5,
                    "max_context": 8192,
                }
            ]
        },
    }
}

PRICES_TEST = {
    "prices": {
        "model-a": {"input_eur_per_million": 1.0, "output_eur_per_million": 2.0},
        "model-b": {"input_eur_per_million": 0.5, "output_eur_per_million": 1.5},
        "model-solo": {"input_eur_per_million": 10.0, "output_eur_per_million": 30.0},
        "qwen-local": {"input_eur_per_million": 0.0, "output_eur_per_million": 0.0},
    },
    "default": {"input_eur_per_million": 0.0, "output_eur_per_million": 0.0},
}


class DummyRedis:
    """Doble de Redis async mínimo para la caché exacta en tests."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str):
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None):
        self.store[key] = value


@pytest.fixture
def test_settings(tmp_path) -> Settings:
    models_path = tmp_path / "models.yaml"
    prices_path = tmp_path / "prices.yaml"
    models_path.write_text(yaml.safe_dump(MODELS_TEST), encoding="utf-8")
    prices_path.write_text(yaml.safe_dump(PRICES_TEST), encoding="utf-8")
    return Settings(
        database_url=f"sqlite:///{tmp_path}/test.db",
        db_auto_create=True,  # los tests no ejecutan Alembic (salvo los que lo prueban)
        models_config_path=str(models_path),
        prices_config_path=str(prices_path),
        retry_max_attempts=1,
        retry_backoff_base=0.0,
        breaker_failure_threshold=3,
        breaker_cooldown_seconds=60.0,
        cache_enabled=True,
        semantic_cache_enabled=False,
        pii_default_mode="mask",
        injection_default_mode="log",
    )


@pytest.fixture
def dummy_redis() -> DummyRedis:
    return DummyRedis()


@pytest.fixture
def app(test_settings, dummy_redis):
    return create_app(test_settings, redis_client=dummy_redis)


@pytest.fixture
async def client(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://gateway.test") as c:
        yield c


def crear_clave(
    app,
    name: str = "clave-test",
    budget: float = 100.0,
    disabled: bool = False,
    pii_mode: str = "mask",
    injection_mode: str = "log",
) -> str:
    """Inserta una API key directamente en la BD del app y devuelve la clave."""
    clave = f"ig-test-{name}"
    with app.state.session_factory() as session:
        session.add(
            ApiKey(
                key_hash=hash_key(clave),
                name=name,
                monthly_budget_eur=budget,
                disabled=disabled,
                pii_mode=pii_mode,
                injection_mode=injection_mode,
            )
        )
        session.commit()
    return clave


def chat_response(model: str = "model-a", content: str = "¡Hola!", pt: int = 10, ct: int = 5) -> dict:
    """Respuesta OpenAI chat.completion mínima válida."""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
    }
