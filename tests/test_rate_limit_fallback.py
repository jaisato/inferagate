"""429/408 del backend: retry con Retry-After acotado y fallback al siguiente.

Antes un 429 se devolvía al cliente tal cual y contaba como éxito del backend;
ahora se trata como un fallo del backend (retry, breaker, fallback) y, si
todos los backends limitan, el gateway responde 429 con el menor Retry-After."""

from __future__ import annotations

import asyncio

import pytest
import respx
from httpx import Response

from inferagate.api.execution import BackendExecutor
from inferagate.config import BackendConfig
from inferagate.routing.breaker import BreakerRegistry
from inferagate.routing.providers.openai_like import BackendHTTPError
from tests.conftest import chat_response, crear_clave
from tests.test_streaming import SSE_CHUNKS


def _peticion(**extra) -> dict:
    base = {"model": "fast", "messages": [{"role": "user", "content": "hola"}]}
    base.update(extra)
    return base


@pytest.fixture
def clave(app):
    return crear_clave(app, name="rate-limit")


def _headers(clave):
    return {"Authorization": f"Bearer {clave}"}


async def test_429_falls_back_to_next_backend(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        ruta_a = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(429, json={"error": {"message": "rate limited"}})
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(model="model-b"))
        )
        r = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
    assert r.status_code == 200
    assert r.headers["x-inferagate-backend"] == "backend-b"
    # Sin Retry-After se reintenta como un 5xx (retry_max_attempts=1 en tests).
    assert ruta_a.call_count == 2


async def test_408_falls_back_to_next_backend(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(408, text="request timeout")
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(model="model-b"))
        )
        r = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
    assert r.status_code == 200
    assert r.headers["x-inferagate-backend"] == "backend-b"


async def test_long_retry_after_skips_retries_and_falls_back_immediately(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        ruta_a = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(429, text="slow down", headers={"Retry-After": "30"})
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(model="model-b"))
        )
        r = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
    assert r.status_code == 200
    assert r.headers["x-inferagate-backend"] == "backend-b"
    assert ruta_a.call_count == 1  # 30 s > IG_RETRY_AFTER_MAX_SECONDS: ni un reintento


async def test_429_counts_as_backend_failure_for_the_breaker(app, client, clave):
    """Tres 429 seguidos (umbral de test) abren el breaker: el backend está saturado."""
    breaker = app.state.gateway.breakers.get("backend-a")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(429, text="slow down", headers={"Retry-After": "60"})
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(model="model-b"))
        )
        for _ in range(3):
            r = await client.post(
                "/v1/chat/completions", json=_peticion(), headers=_headers(clave)
            )
            assert r.status_code == 200
    assert breaker.state.value == "open"


async def test_all_backends_429_returns_429_with_min_retry_after(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(429, text="a", headers={"Retry-After": "45"})
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(429, text="b", headers={"Retry-After": "12"})
        )
        r = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "upstream_rate_limited"
    assert r.headers["retry-after"] == "12"


async def test_all_backends_429_without_retry_after_has_no_header(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(429, text="a")
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(429, text="b")
        )
        r = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "upstream_rate_limited"
    assert "retry-after" not in r.headers


async def test_mixed_429_and_5xx_is_a_plain_502(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(429, text="a", headers={"Retry-After": "45"})
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(503, text="b")
        )
        r = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "all_backends_failed"


async def test_stream_429_before_first_chunk_falls_back(app, client, clave):
    cuerpo_b = SSE_CHUNKS.replace(b"model-a", b"model-b")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(429, text="rate limited", headers={"Retry-After": "30"})
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=cuerpo_b, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(stream=True), headers=_headers(clave)
        )
    assert r.status_code == 200
    assert r.headers["x-inferagate-backend"] == "backend-b"
    assert r.headers["content-type"].startswith("text/event-stream")


async def test_stream_all_429_returns_json_429(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(429, text="a", headers={"Retry-After": "5"})
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(429, text="b", headers={"Retry-After": "9"})
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(stream=True), headers=_headers(clave)
        )
    assert r.status_code == 429
    assert r.headers["content-type"].startswith("application/json")
    assert r.headers["retry-after"] == "5"


async def test_embeddings_429_single_backend_returns_429(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-emb.test/v1/embeddings").mock(
            return_value=Response(429, text="quota", headers={"Retry-After": "3"})
        )
        r = await client.post(
            "/v1/embeddings", json={"model": "embed", "input": "hola"}, headers=_headers(clave)
        )
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "upstream_rate_limited"
    assert r.headers["retry-after"] == "3"


# ------------------------------------------------------------ executor (unidad)


def _backend() -> BackendConfig:
    return BackendConfig(name="bk", base_url="http://bk.test/v1", model="m")


async def test_short_retry_after_is_waited_before_retrying(monkeypatch):
    esperas: list[float] = []

    async def sleep_falso(segundos: float) -> None:
        esperas.append(segundos)

    monkeypatch.setattr(asyncio, "sleep", sleep_falso)
    ejecutor = BackendExecutor(
        BreakerRegistry(), retry_max_attempts=2, retry_backoff_base=0.25,
        retry_after_max_seconds=2.0,
    )
    respuestas = [
        BackendHTTPError("bk", 429, retry_after=1.5),  # > backoff 0.25 → espera 1.5
        BackendHTTPError("bk", 429, retry_after=0.1),  # < backoff 0.5 → espera 0.5
        "ok",
    ]

    async def llamada():
        r = respuestas.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    assert await ejecutor.with_retries(llamada, _backend()) == "ok"
    assert esperas == [1.5, 0.5]


async def test_retry_after_above_max_aborts_remaining_retries(monkeypatch):
    esperas: list[float] = []

    async def sleep_falso(segundos: float) -> None:
        esperas.append(segundos)

    monkeypatch.setattr(asyncio, "sleep", sleep_falso)
    ejecutor = BackendExecutor(
        BreakerRegistry(), retry_max_attempts=3, retry_backoff_base=0.25,
        retry_after_max_seconds=2.0,
    )
    llamadas = 0

    async def llamada():
        nonlocal llamadas
        llamadas += 1
        raise BackendHTTPError("bk", 429, retry_after=2.1)

    with pytest.raises(BackendHTTPError) as exc:
        await ejecutor.with_retries(llamada, _backend())
    assert exc.value.retry_after == 2.1
    assert llamadas == 1  # ni un reintento: el gateway hará fallback
    assert esperas == []
