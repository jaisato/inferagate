"""Streaming SSE: apertura con fallback temprano y reenvío con contabilidad.

`StreamRelay` reenvía los chunks tal cual llegan del backend, acumula el
usage (reportado o estimado), publica la telemetría y registra el uso; si el
backend se corta a mitad emite un chunk de error OpenAI y la señal [DONE].
`GuardedStreamResponse` garantiza que la reserva de presupuesto se libera
aunque el generador nunca llegue a iterarse.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx
from sse_starlette.sse import EventSourceResponse

from inferagate.api.execution import BackendExecutor
from inferagate.api.usage import (
    TOKENS_FICHERO_REF,
    CompletionEstimate,
    UsageRecorder,
    estimate_prompt_tokens,
    reported_tokens,
)
from inferagate.auth.budget import Reservation
from inferagate.auth.middleware import AuthContext
from inferagate.config import BackendConfig
from inferagate.routing.breaker import BreakerPermit
from inferagate.routing.providers.openai_like import BackendHTTPError, stream_chat_completions

logger = logging.getLogger("inferagate.api")


class GuardedStreamResponse(EventSourceResponse):
    """SSE con limpieza garantizada al terminar la respuesta.

    El `finally` de un generador async solo corre si el generador llegó a
    iterarse; si el cliente se va antes de que Starlette lo arranque, nadie
    liquidaría la reserva. `on_close` se ejecuta siempre (es idempotente).
    """

    def __init__(self, content, *, on_close: Callable[[], None], **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_close()


class StreamRelay:
    """Reenvía streams SSE acumulando usage, telemetría y señales de error."""

    def __init__(
        self,
        executor: BackendExecutor,
        usage: UsageRecorder,
        pricebook,
        estimador: Callable[[str, str], int],
        tokens_fichero_ref: int = TOKENS_FICHERO_REF,
    ) -> None:
        self.executor = executor
        self.usage = usage
        self.pricebook = pricebook
        self._estimar = estimador  # estimate_tokens(text, model) del gateway
        self._tokens_fichero_ref = tokens_fichero_ref

    async def open(
        self, http: httpx.AsyncClient, backend: BackendConfig, payload: dict[str, Any]
    ):
        """Abre el stream y espera el primer chunk (permite fallback temprano)."""

        async def _intento():
            agen = stream_chat_completions(http, backend, payload)
            try:
                primero = await agen.__anext__()
            except StopAsyncIteration:
                raise BackendHTTPError(backend.name, 502, "stream vacío") from None
            return agen, primero

        return await self.executor.with_retries(_intento, backend)

    async def relay(
        self,
        alias: str,
        backend: BackendConfig,
        ab_group: str | None,
        auth: AuthContext,
        agen,
        primero: str,
        t0: float,
        mensajes_originales: list[dict[str, Any]],
        permiso: BreakerPermit,
        reserva: Reservation,
        payload: dict[str, Any] | None = None,
        tokens_out_reservados: int = 0,
    ):
        """Reenvía los chunks SSE tal cual, acumulando usage/telemetría.

        Nota: una vez iniciado el stream ya no hay fallback posible; si el
        backend se corta a mitad, el cliente recibe un chunk de error OpenAI
        y la señal final [DONE] para poder distinguir el truncamiento.
        La reserva se liquida con el coste real en el `finally`, también si
        el cliente aborta a mitad (CancelledError atraviesa el generador).
        Sin ``completion_tokens`` la salida liquidada nunca baja de
        ``tokens_out_reservados`` (el razonamiento oculto no es visible).
        """
        uso: dict[str, int] | None = None
        salida = CompletionEstimate()
        ok = True

        def _procesar(chunk: str) -> None:
            nonlocal uso
            if chunk == "[DONE]":
                return
            try:
                data = json.loads(chunk)
            except json.JSONDecodeError:
                return
            if isinstance(data.get("usage"), dict):
                uso = data["usage"]
            for eleccion in data.get("choices") or []:
                # Contenido, razonamiento, fragmentos de tool calls y audio:
                # muchas respuestas no traen `content`.
                if isinstance(eleccion, dict):
                    salida.add(eleccion.get("delta"), eleccion.get("index", 0))

        try:
            _procesar(primero)
            yield primero
            async for chunk in agen:
                _procesar(chunk)
                yield chunk
        except (httpx.TransportError, BackendHTTPError) as exc:
            ok = False
            self.executor.failure(backend, permiso)
            logger.error(
                "stream interrumpido a mitad", extra={"backend": backend.name, "error": str(exc)}
            )
            yield json.dumps(
                {
                    "error": {
                        "message": f"Stream interrumpido por el backend {backend.name}.",
                        "type": "upstream_error",
                        "code": "stream_interrupted",
                    }
                },
                ensure_ascii=False,
            )
            yield "[DONE]"
        finally:
            latencia = time.perf_counter() - t0
            if ok:
                self.executor.success(backend, permiso)
            # Campo a campo: un usage parcial o con `null` no debe facturar 0
            # ni reventar el `finally` con un int(None).
            tokens_in = reported_tokens(uso, "prompt_tokens")
            if tokens_in is None:
                tokens_in = estimate_prompt_tokens(
                    mensajes_originales,
                    payload,
                    backend.model,
                    self._estimar,
                    self._tokens_fichero_ref,
                )
            tokens_out = reported_tokens(uso, "completion_tokens")
            if tokens_out is None:
                tokens_out = max(
                    salida.tokens(backend.model, self._estimar), tokens_out_reservados
                )
            coste = self.pricebook.cost_eur(backend.model, tokens_in, tokens_out)
            self.usage.observe(
                alias,
                backend.name,
                status="ok" if ok else "error",
                latency_s=latencia,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_eur=coste,
            )
            try:
                await self.usage.record(
                    auth,
                    alias=alias,
                    backend=backend.name,
                    model=backend.model,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_eur=coste,
                    latency_ms=latencia * 1000.0,
                    ab_group=ab_group,
                    reservation=reserva,
                )
            finally:
                reserva.release()  # no-op si record() la liquidó
