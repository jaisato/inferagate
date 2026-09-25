"""Degradación fail-open de la caché exacta: Redis caído, entradas corruptas
y el gateway siguiendo vivo sin caché."""

from __future__ import annotations

import json

import pytest
import respx
from httpx import ASGITransport, AsyncClient, Response
from prometheus_client import REGISTRY

from inferagate.app import create_app
from inferagate.cache.exact import ExactCache
from tests.conftest import chat_response, crear_clave


class RedisRoto:
    """Doble de Redis cuyo get/set siempre falla con el error indicado."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    async def get(self, key: str):
        raise self.error

    async def set(self, key: str, value: str, ex: int | None = None):
        raise self.error


class RedisConDatos:
    """Doble de Redis que devuelve un valor fijo (p. ej. una entrada corrupta)."""

    def __init__(self, valor: str) -> None:
        self.valor = valor

    async def get(self, key: str):
        return self.valor

    async def set(self, key: str, value: str, ex: int | None = None):
        pass


def _errores_exact() -> float:
    valor = REGISTRY.get_sample_value(
        "inferagate_cache_events_total", {"cache": "exact", "result": "error"}
    )
    return valor or 0.0


async def test_exact_cache_miss_on_redis_timeout():
    cache = ExactCache(RedisRoto(TimeoutError("redis timeout")))
    antes = _errores_exact()
    assert await cache.get("igcache:clave") is None
    assert _errores_exact() == antes + 1


async def test_exact_cache_miss_on_redis_connection_error():
    cache = ExactCache(RedisRoto(ConnectionError("redis caído")))
    assert await cache.get("igcache:clave") is None


async def test_exact_cache_set_silent_failure_on_redis_down():
    cache = ExactCache(RedisRoto(ConnectionError("redis caído")))
    antes = _errores_exact()
    await cache.set("igcache:clave", {"response": {}})  # no debe lanzar
    assert _errores_exact() == antes + 1


async def test_exact_cache_miss_on_json_decode_error():
    cache = ExactCache(RedisConDatos("{esto no es json"))
    antes = _errores_exact()
    assert await cache.get("igcache:clave") is None
    assert _errores_exact() == antes + 1


async def test_gateway_continues_when_cache_fails(test_settings):
    """Con Redis roto, una petición cacheable sigue resolviéndose contra el backend."""
    app = create_app(test_settings, redis_client=RedisRoto(ConnectionError("redis caído")))
    clave = crear_clave(app, name="sin-redis")
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(200, json=chat_response())
            )
            r = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hola"}],
                    "temperature": 0.0,  # cacheable: fuerza el intento de caché
                },
                headers={"Authorization": f"Bearer {clave}"},
            )
    assert r.status_code == 200
    assert json.loads(r.text)["choices"][0]["message"]["content"] == "¡Hola!"
    assert r.headers["x-inferagate-cache"] == "miss"


async def test_invalid_utf8_and_non_object_cache_values_are_misses():
    for raw in [b"\xff", "[]", "42", '"text"']:
        cache = ExactCache(RedisConDatos(raw))
        assert await cache.get("igcache:corrupt") is None


@pytest.mark.parametrize("entry", [{}, {"response": []}, {"response": {}, "tokens_in": "broken"}, {"response": {}, "cost_eur": float("nan")}, {"response": {}, "tokens_out": -1}])
async def test_corrupt_cache_schema_is_a_miss(entry):
    assert await ExactCache(RedisConDatos(json.dumps(entry))).get("key") is None
