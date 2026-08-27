"""Cliente httpx passthrough para backends OpenAI-compatible.

Cubre chat completions (stream y no-stream) y embeddings contra cualquier
endpoint /v1 estándar: Ollama (/v1 nativo), vLLM, Groq, Mistral, OpenRouter…
El gateway reescribe `model` (alias → modelo real) y reenvía el resto del
payload tal cual (passthrough fiel del contrato OpenAI).
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

from inferagate.config import BackendConfig


class BackendHTTPError(Exception):
    """Respuesta 5xx del backend (candidata a retry/fallback)."""

    def __init__(self, backend: str, status_code: int, body: str = "") -> None:
        self.backend = backend
        self.status_code = status_code
        self.body = body[:2000]
        super().__init__(f"{backend} devolvió HTTP {status_code}")


class BackendClientError(Exception):
    """Respuesta 4xx del backend: se reenvía al cliente sin fallback."""

    def __init__(self, backend: str, status_code: int, body: str) -> None:
        self.backend = backend
        self.status_code = status_code
        self.body = body
        super().__init__(f"{backend} devolvió HTTP {status_code}")


def _headers(backend: BackendConfig) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if backend.api_key_env:
        clave = os.environ.get(backend.api_key_env, "")
        if clave:
            headers["Authorization"] = f"Bearer {clave}"
    return headers


def prepare_payload(payload: dict[str, Any], backend: BackendConfig) -> dict[str, Any]:
    """Copia el payload sustituyendo el alias por el modelo real del backend."""
    nuevo = dict(payload)
    nuevo["model"] = backend.model
    return nuevo


async def chat_completions(
    client: httpx.AsyncClient, backend: BackendConfig, payload: dict[str, Any]
) -> httpx.Response:
    """POST /chat/completions no-stream. 5xx → BackendHTTPError; 4xx se devuelve
    tal cual (error del cliente: no tiene sentido reintentar ni hacer fallback)."""
    resp = await client.post(
        f"{backend.base_url}/chat/completions",
        json=prepare_payload(payload, backend),
        headers=_headers(backend),
        timeout=backend.timeout,
    )
    if resp.status_code >= 500:
        raise BackendHTTPError(backend.name, resp.status_code, resp.text)
    return resp


async def embeddings(
    client: httpx.AsyncClient, backend: BackendConfig, payload: dict[str, Any]
) -> httpx.Response:
    """POST /embeddings (no-stream)."""
    resp = await client.post(
        f"{backend.base_url}/embeddings",
        json=prepare_payload(payload, backend),
        headers=_headers(backend),
        timeout=backend.timeout,
    )
    if resp.status_code >= 500:
        raise BackendHTTPError(backend.name, resp.status_code, resp.text)
    return resp


async def stream_chat_completions(
    client: httpx.AsyncClient, backend: BackendConfig, payload: dict[str, Any]
) -> AsyncIterator[str]:
    """POST /chat/completions con stream=true; reenvía los `data:` SSE.

    Genera cada línea de datos SSE (sin el prefijo ``data: ``), incluida la
    señal final ``[DONE]``. Si el backend responde 5xx antes del primer byte,
    lanza BackendHTTPError (permite fallback al siguiente backend).
    """
    async with client.stream(
        "POST",
        f"{backend.base_url}/chat/completions",
        json=prepare_payload(payload, backend),
        headers=_headers(backend),
        timeout=backend.timeout,
    ) as resp:
        if resp.status_code >= 500:
            texto = (await resp.aread()).decode("utf-8", errors="replace")
            raise BackendHTTPError(backend.name, resp.status_code, texto)
        if resp.status_code >= 400:
            # Error del cliente: se propaga el cuerpo como excepción específica.
            texto = (await resp.aread()).decode("utf-8", errors="replace")
            raise BackendClientError(backend.name, resp.status_code, texto)
        async for linea in resp.aiter_lines():
            if not linea:
                continue
            if linea.startswith("data:"):
                yield linea[5:].strip()
            # Se ignoran comentarios SSE (":" keep-alive) y otros campos.
