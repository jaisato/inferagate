"""Cliente httpx passthrough para backends OpenAI-compatible.

Cubre chat completions (stream y no-stream) y embeddings contra cualquier
endpoint /v1 estándar: Ollama (/v1 nativo), vLLM, Groq, Mistral, OpenRouter…
El gateway reescribe `model` (alias → modelo real) y reenvía el resto del
payload tal cual (passthrough fiel del contrato OpenAI).
"""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from inferagate.config import BackendConfig

# 4xx que describen el estado del backend, no un error del cliente: se tratan
# como los 5xx (retry con backoff y fallback al siguiente backend).
RETRYABLE_4XX = frozenset({408, 429})
# El backend rechaza la credencial DEL GATEWAY (la de `api_key_env`), no la del
# cliente: reintentar no sirve y el cliente no puede arreglarlo. Es un fallo del
# backend (breaker y fallback, sin reintentos) y su cuerpo no se reenvia.
CREDENTIAL_REJECTED_STATUS = 401


def is_retryable_status(status_code: int) -> bool:
    return status_code >= 500 or status_code in RETRYABLE_4XX


def parse_retry_after(valor: str | None, now: float | None = None) -> float | None:
    """Segundos de espera de una cabecera Retry-After (delta o fecha HTTP).

    None si falta o no se entiende. Nunca negativo.
    """
    if not valor:
        return None
    valor = valor.strip()
    try:
        return max(0.0, float(valor))
    except ValueError:
        pass
    try:
        fecha = parsedate_to_datetime(valor)
    except (TypeError, ValueError, IndexError):
        return None
    if fecha is None:
        return None
    ahora = time.time() if now is None else now
    return max(0.0, fecha.timestamp() - ahora)


class BackendHTTPError(Exception):
    """Respuesta 5xx, 408 o 429 del backend (candidata a retry/fallback).

    `retry_after` son los segundos que pidió el backend (cabecera Retry-After)
    o None; el executor decide si esperarlos o saltar al siguiente backend.
    """

    def __init__(
        self,
        backend: str,
        status_code: int,
        body: str = "",
        retry_after: float | None = None,
    ) -> None:
        self.backend = backend
        self.status_code = status_code
        self.body = body[:2000]
        self.retry_after = retry_after
        super().__init__(f"{backend} devolvió HTTP {status_code}")

    @classmethod
    def from_response(cls, backend: str, status_code: int, body: str, headers) -> BackendHTTPError:
        return cls(backend, status_code, body, parse_retry_after(headers.get("retry-after")))


class BackendCredentialError(Exception):
    """HTTP 401 del backend: rechaza la credencial del gateway (`api_key_env`).

    Sin reintentos (``with_retries`` no la captura) pero con fallback al
    siguiente backend y fallo en su breaker. El cuerpo de la respuesta no se
    guarda: algunos proveedores repiten en él parte de la clave rechazada
    («Incorrect API key provided: sk-...abcd») y no debe llegar al cliente.
    """

    retry_after: float | None = None

    def __init__(self, backend: str, status_code: int = CREDENTIAL_REJECTED_STATUS) -> None:
        self.backend = backend
        self.status_code = status_code
        super().__init__(f"{backend} rechazó la credencial del gateway (HTTP {status_code})")


def raise_for_backend_status(backend: str, status_code: int, body: str, headers) -> None:
    """Lanza la excepción que corresponde a un estado del backend que no es del cliente."""
    if status_code == CREDENTIAL_REJECTED_STATUS:
        raise BackendCredentialError(backend, status_code)
    if is_retryable_status(status_code):
        raise BackendHTTPError.from_response(backend, status_code, body, headers)


class BackendClientError(Exception):
    """Respuesta 4xx del backend (salvo 401/408/429): se reenvía sin fallback."""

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
    """POST /chat/completions no-stream. 5xx/408/429 → BackendHTTPError; 401 →
    BackendCredentialError; el resto de 4xx se devuelve tal cual (error del
    cliente: ni retry ni fallback)."""
    resp = await client.post(
        f"{backend.base_url}/chat/completions",
        json=prepare_payload(payload, backend),
        headers=_headers(backend),
        timeout=backend.timeout,
    )
    raise_for_backend_status(backend.name, resp.status_code, resp.text, resp.headers)
    return resp


async def embeddings(
    client: httpx.AsyncClient, backend: BackendConfig, payload: dict[str, Any]
) -> httpx.Response:
    """POST /embeddings (no-stream). Misma política de errores que el chat."""
    resp = await client.post(
        f"{backend.base_url}/embeddings",
        json=prepare_payload(payload, backend),
        headers=_headers(backend),
        timeout=backend.timeout,
    )
    raise_for_backend_status(backend.name, resp.status_code, resp.text, resp.headers)
    return resp


async def stream_chat_completions(
    client: httpx.AsyncClient, backend: BackendConfig, payload: dict[str, Any]
) -> AsyncIterator[str]:
    """POST /chat/completions con stream=true; reenvía los `data:` SSE.

    Genera cada línea de datos SSE (sin el prefijo ``data: ``), incluida la
    señal final ``[DONE]``. Si el backend responde 5xx/408/429 antes del primer
    byte, lanza BackendHTTPError (permite fallback al siguiente backend); con
    401, BackendCredentialError (fallback sin reintentos).
    """
    async with client.stream(
        "POST",
        f"{backend.base_url}/chat/completions",
        json=prepare_payload(payload, backend),
        headers=_headers(backend),
        timeout=backend.timeout,
    ) as resp:
        if resp.status_code == CREDENTIAL_REJECTED_STATUS:
            raise BackendCredentialError(backend.name, resp.status_code)
        if is_retryable_status(resp.status_code):
            texto = (await resp.aread()).decode("utf-8", errors="replace")
            raise BackendHTTPError.from_response(
                backend.name, resp.status_code, texto, resp.headers
            )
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
