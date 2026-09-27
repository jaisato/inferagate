"""Ejecución contra backends: permiso del circuit breaker y reintentos.

Un único punto para el patrón permiso → llamada con backoff → success/failure
que comparten chat, streaming y embeddings.
"""

from __future__ import annotations

import asyncio
import logging

import httpx

from inferagate.config import BackendConfig
from inferagate.routing.breaker import BreakerPermit, BreakerRegistry
from inferagate.routing.providers.openai_like import BackendHTTPError

logger = logging.getLogger("inferagate.api")


class BackendExecutor:
    """Envuelve el breaker y los reintentos de las llamadas a un backend."""

    def __init__(
        self, breakers: BreakerRegistry, retry_max_attempts: int, retry_backoff_base: float
    ) -> None:
        self.breakers = breakers
        self._intentos = retry_max_attempts + 1
        self._backoff_base = retry_backoff_base

    def permit(self, backend: BackendConfig) -> BreakerPermit | None:
        """Permiso de tráfico del breaker del backend, o None si está abierto."""
        return self.breakers.get(backend.name).allow_request()

    def success(self, backend: BackendConfig, permit: BreakerPermit) -> None:
        self.breakers.get(backend.name).record_success(permit)

    def failure(self, backend: BackendConfig, permit: BreakerPermit) -> None:
        self.breakers.get(backend.name).record_failure(permit)

    def abandon(self, backend: BackendConfig, permit: BreakerPermit) -> None:
        """Para el `finally` de quien posee el permiso: si la llamada salió sin
        veredicto (excepción no capturada, stream nunca iterado) cuenta como
        fallo; si ya hubo success/failure no hace nada."""
        self.breakers.get(backend.name).abandon(permit)

    async def with_retries(self, llamada, backend: BackendConfig):
        """Reintentos con backoff exponencial ante timeout/transporte/5xx."""
        ultima: Exception | None = None
        for i in range(self._intentos):
            try:
                return await llamada()
            except (httpx.TransportError, BackendHTTPError) as exc:
                ultima = exc
                logger.warning(
                    "fallo de backend, se reintenta",
                    extra={"backend": backend.name, "intento": i + 1, "error": str(exc)},
                )
                if i < self._intentos - 1:
                    await asyncio.sleep(self._backoff_base * (2**i))
        assert ultima is not None  # intentos >= 1: siempre hay una última excepción
        raise ultima  # agotados los reintentos de este backend
