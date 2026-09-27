"""Caminos de error del proveedor OpenAI-like: 4xx/5xx, cabeceras y streaming."""

from __future__ import annotations

from email.utils import formatdate

import pytest
import respx
from httpx import AsyncClient, Response

from inferagate.config import BackendConfig
from inferagate.routing.providers.openai_like import (
    BackendClientError,
    BackendHTTPError,
    _headers,
    chat_completions,
    embeddings,
    parse_retry_after,
    stream_chat_completions,
)


def _backend(api_key_env: str | None = None) -> BackendConfig:
    return BackendConfig(
        name="prov",
        base_url="http://prov.test/v1",
        api_key_env=api_key_env,
        model="model-prov",
        timeout=5,
    )


async def test_backend_5xx_raises_http_error_with_truncated_body():
    async with AsyncClient() as client:
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://prov.test/v1/chat/completions").mock(
                return_value=Response(500, text="x" * 3000)
            )
            with pytest.raises(BackendHTTPError) as exc:
                await chat_completions(client, _backend(), {"messages": []})
    assert exc.value.status_code == 500
    assert len(exc.value.body) == 2000  # el cuerpo se trunca a 2000 chars


async def test_backend_4xx_raises_client_error():
    """En no-stream el 4xx NO lanza (passthrough sin fallback); la excepción
    BackendClientError es el contrato del camino streaming (ver más abajo)."""
    async with AsyncClient() as client:
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://prov.test/v1/chat/completions").mock(
                return_value=Response(404, json={"error": {"message": "no such model"}})
            )
            resp = await chat_completions(client, _backend(), {"messages": []})
    assert resp.status_code == 404  # sin excepción: error del cliente
    error = BackendClientError("prov", 404, "cuerpo del error")
    assert error.status_code == 404
    assert error.body == "cuerpo del error"


def test_headers_without_api_key_env(monkeypatch):
    monkeypatch.delenv("PROV_KEY_INEXISTENTE", raising=False)
    sin_variable = _headers(_backend(api_key_env="PROV_KEY_INEXISTENTE"))
    assert "Authorization" not in sin_variable
    sin_env = _headers(_backend(api_key_env=None))
    assert sin_env == {"Content-Type": "application/json"}


def test_headers_with_api_key_set(monkeypatch):
    monkeypatch.setenv("PROV_KEY", "secreta-123")
    cabeceras = _headers(_backend(api_key_env="PROV_KEY"))
    assert cabeceras["Authorization"] == "Bearer secreta-123"


async def test_embeddings_5xx_raises():
    async with AsyncClient() as client:
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://prov.test/v1/embeddings").mock(
                return_value=Response(503, text="mantenimiento")
            )
            with pytest.raises(BackendHTTPError):
                await embeddings(client, _backend(), {"input": "hola"})


async def test_stream_4xx_before_first_chunk_raises_client_error():
    async with AsyncClient() as client:
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://prov.test/v1/chat/completions").mock(
                return_value=Response(404, text='{"error": {"message": "modelo retirado"}}')
            )
            flujo = stream_chat_completions(client, _backend(), {"messages": [], "stream": True})
            with pytest.raises(BackendClientError) as exc:
                await flujo.__anext__()
    assert exc.value.status_code == 404
    assert "modelo retirado" in exc.value.body


async def test_stream_429_before_first_chunk_is_retryable_with_retry_after():
    """Antes el 429 se trataba como error del cliente (sin fallback); ahora es
    un fallo del backend con la espera que pidió."""
    async with AsyncClient() as client:
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://prov.test/v1/chat/completions").mock(
                return_value=Response(
                    429, text='{"error": {"message": "rate limited"}}',
                    headers={"Retry-After": "7"},
                )
            )
            flujo = stream_chat_completions(client, _backend(), {"messages": [], "stream": True})
            with pytest.raises(BackendHTTPError) as exc:
                await flujo.__anext__()
    assert exc.value.status_code == 429
    assert exc.value.retry_after == 7.0
    assert "rate limited" in exc.value.body


@pytest.mark.parametrize("status", [429, 408])
async def test_backend_429_and_408_raise_retryable_error(status):
    async with AsyncClient() as client:
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://prov.test/v1/chat/completions").mock(
                return_value=Response(status, text="slow down")
            )
            with pytest.raises(BackendHTTPError) as exc:
                await chat_completions(client, _backend(), {"messages": []})
    assert exc.value.status_code == status
    assert exc.value.retry_after is None  # sin cabecera


async def test_embeddings_429_raises_retryable_error():
    async with AsyncClient() as client:
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://prov.test/v1/embeddings").mock(
                return_value=Response(429, text="quota", headers={"Retry-After": "1.5"})
            )
            with pytest.raises(BackendHTTPError) as exc:
                await embeddings(client, _backend(), {"input": "hola"})
    assert exc.value.retry_after == 1.5


def test_parse_retry_after_seconds_and_http_date():
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("30") == 30.0
    assert parse_retry_after(" 2.5 ") == 2.5
    assert parse_retry_after("-3") == 0.0  # nunca negativo
    assert parse_retry_after("mañana") is None
    # Fecha HTTP: se convierte a segundos relativos al instante dado.
    ahora = 1_700_000_000.0
    fecha = formatdate(ahora + 120, usegmt=True)
    assert parse_retry_after(fecha, now=ahora) == pytest.approx(120.0, abs=1.0)
    pasada = formatdate(ahora - 120, usegmt=True)
    assert parse_retry_after(pasada, now=ahora) == 0.0
