"""Endpoints OpenAI-compatible: /v1/chat/completions, /v1/embeddings, /v1/models.

Passthrough fiel del contrato OpenAI: el gateway solo reescribe `model`
(alias → modelo real del backend elegido) y añade cabeceras informativas
`X-InferaGate-*`. El resto del payload y de la respuesta viaja sin tocar.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from typing import Any

import httpx
from anyio import to_thread
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from sse_starlette.sse import EventSourceResponse

from inferagate.auth.middleware import AuthContext, PendingSpend
from inferagate.cache.exact import build_key, should_cache
from inferagate.config import BackendConfig
from inferagate.db import Usage
from inferagate.guardrails import GuardrailBlocked
from inferagate.guardrails.injection import apply_injection
from inferagate.guardrails.pii import apply_pii
from inferagate.routing.breaker import BreakerPermit
from inferagate.routing.providers.openai_like import (
    BackendClientError,
    BackendHTTPError,
    chat_completions,
    embeddings,
    stream_chat_completions,
)
from inferagate.routing.router import UnknownAliasError
from inferagate.telemetry import metrics

logger = logging.getLogger("inferagate.api")

router = APIRouter()


def _error(status: int, mensaje: str, tipo: str, codigo: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": mensaje, "type": tipo, "code": codigo}}, status_code=status
    )


# Cache de encoders tiktoken por modelo; None = tiktoken ausente o modelo
# desconocido. Se puebla desde workers del threadpool → acceso bajo candado.
_ENCODERS: dict[str, Any] = {}
_ENCODERS_LOCK = threading.Lock()


def _crear_encoder(modelo: str):
    try:
        import tiktoken

        try:
            return tiktoken.encoding_for_model(modelo)
        except KeyError:
            return None  # modelo desconocido para tiktoken → heurística
    except ImportError:
        return None  # grupo opcional `tokens` no instalado


def _encoder(modelo: str):
    """Encoder tiktoken del modelo (cacheado), o None si no está disponible."""
    with _ENCODERS_LOCK:
        if modelo not in _ENCODERS:
            _ENCODERS[modelo] = _crear_encoder(modelo)
        return _ENCODERS[modelo]


def estimate_tokens(text: str, model: str) -> int:
    """Tokens del texto cuando el backend no reporta usage.

    Usa tiktoken si está instalado y conoce el modelo; si no, la heurística
    ≈4 chars/token de siempre.
    """
    encoder = _encoder(model)
    if encoder is not None:
        return max(1, len(encoder.encode(text)))
    return max(1, len(text) // 4)


class Gateway:
    """Orquesta guardarraíles → caché → enrutado → telemetría → registro de uso."""

    def __init__(
        self,
        settings,
        model_router,
        breakers,
        pricebook,
        exact_cache,
        semantic_cache,
        http_client: httpx.AsyncClient,
        session_factory,
        pending_spend: PendingSpend | None = None,
    ) -> None:
        self.settings = settings
        self.router = model_router
        self.breakers = breakers
        self.pricebook = pricebook
        self.exact_cache = exact_cache
        self.semantic_cache = semantic_cache
        self.http = http_client
        self.session_factory = session_factory
        self.pending_spend = pending_spend if pending_spend is not None else PendingSpend()

    # ------------------------------------------------------------------ utils

    async def _record_usage(
        self,
        auth: AuthContext,
        *,
        alias: str,
        backend: str,
        model: str,
        tokens_in: int,
        tokens_out: int,
        cost_eur: float,
        latency_ms: float,
        cached: bool = False,
        ab_group: str | None = None,
    ) -> None:
        """Persiste la fila de uso en threadpool (no bloquea el event loop).

        Mientras la fila no está confirmada, el coste vive en `pending_spend`
        para que el corte de presupuesto lo vea aunque la escritura tarde.
        """

        def _insertar() -> None:
            with self.session_factory() as session:
                session.add(
                    Usage(
                        key_id=auth.key_id,
                        alias=alias,
                        backend=backend,
                        model=model,
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        cost_eur=cost_eur,
                        latency_ms=latency_ms,
                        cached=cached,
                        ab_group=ab_group,
                    )
                )
                session.commit()

        self.pending_spend.add(auth.key_id, cost_eur)
        try:
            await to_thread.run_sync(_insertar)
        finally:
            self.pending_spend.discard(auth.key_id, cost_eur)

    async def _con_reintentos(self, llamada, backend: BackendConfig):
        """Reintentos con backoff exponencial ante timeout/transporte/5xx."""
        intentos = self.settings.retry_max_attempts + 1
        ultima: Exception | None = None
        for i in range(intentos):
            try:
                return await llamada()
            except (httpx.TransportError, BackendHTTPError) as exc:
                ultima = exc
                logger.warning(
                    "fallo de backend, se reintenta",
                    extra={"backend": backend.name, "intento": i + 1, "error": str(exc)},
                )
                if i < intentos - 1:
                    await asyncio.sleep(self.settings.retry_backoff_base * (2**i))
        assert ultima is not None  # intentos >= 1: siempre hay una última excepción
        raise ultima  # agotados los reintentos de este backend

    def _log_prompt(self, alias: str, contenido: Any) -> None:
        """Contenido del prompt en DEBUG, SOLO si IG_LOG_PROMPTS=true.

        Privacy by default: con la flag apagada ningún camino del gateway
        registra el contenido de los mensajes.
        """
        if self.settings.log_prompts:
            logger.debug("prompt (%s): %s", alias, json.dumps(contenido, ensure_ascii=False))

    def _guardrails(self, payload: dict[str, Any], auth: AuthContext) -> dict[str, Any]:
        """PII e injection sobre el prompt entrante, según los modos de la clave."""
        mensajes = payload.get("messages") or []
        mensajes, _ = apply_pii(mensajes, auth.pii_mode)
        apply_injection(mensajes, auth.injection_mode, self.settings.injection_block_threshold)
        return {**payload, "messages": mensajes}

    # ------------------------------------------------------------- chat (core)

    async def chat(self, payload: dict[str, Any], auth: AuthContext) -> Response:
        alias = str(payload.get("model", ""))
        # Mensajes tal cual los envió el cliente: la estimación de tokens debe
        # facturar lo recibido, no lo enmascarado por los guardarraíles.
        mensajes_originales = list(payload.get("messages") or [])
        self._log_prompt(alias, mensajes_originales)
        try:
            payload = self._guardrails(payload, auth)
            chain, ab_group = self.router.chain_for(alias)
        except GuardrailBlocked as exc:
            return _error(400, str(exc), "invalid_request_error", f"guardrail_{exc.guardrail}")
        except UnknownAliasError as exc:
            return _error(
                404,
                f"El modelo (alias) {alias!r} no existe. Disponibles: {exc.disponibles}.",
                "invalid_request_error",
                "model_not_found",
            )

        if payload.get("stream"):
            return await self._chat_stream(
                alias, chain, ab_group, payload, auth, mensajes_originales
            )
        return await self._chat_no_stream(alias, chain, ab_group, payload, auth)

    async def _cache_lookup(
        self, alias: str, chain: list[BackendConfig], payload: dict[str, Any], auth: AuthContext
    ) -> Response | None:
        """Busca en caché exacta y semántica (la clave usa el backend primario)."""
        modelo_primario = chain[0].model
        entrada = await self.exact_cache.get(build_key(modelo_primario, payload))
        origen = "exact"
        if entrada is None and self.semantic_cache.enabled:
            entrada = await to_thread.run_sync(
                self.semantic_cache.lookup, modelo_primario, payload
            )
            origen = "semantic"
        if entrada is None:
            return None

        self.exact_cache.record_savings(float(entrada.get("cost_eur", 0.0)))
        metrics.REQUESTS_TOTAL.labels(alias=alias, backend=f"cache-{origen}", status="cached").inc()
        await self._record_usage(
            auth,
            alias=alias,
            backend=f"cache-{origen}",
            model=str(entrada.get("model", modelo_primario)),
            tokens_in=int(entrada.get("tokens_in", 0)),
            tokens_out=int(entrada.get("tokens_out", 0)),
            cost_eur=0.0,
            latency_ms=0.0,
            cached=True,
        )
        return JSONResponse(
            entrada["response"],
            headers={"X-InferaGate-Cache": f"hit-{origen}"},
        )

    async def _chat_no_stream(
        self,
        alias: str,
        chain: list[BackendConfig],
        ab_group: str | None,
        payload: dict[str, Any],
        auth: AuthContext,
    ) -> Response:
        cacheable = should_cache(payload, self.settings)
        if cacheable:
            en_cache = await self._cache_lookup(alias, chain, payload, auth)
            if en_cache is not None:
                return en_cache

        intentado = False
        for backend in chain:
            breaker = self.breakers.get(backend.name)
            permiso = breaker.allow_request()
            if permiso is None:
                logger.info("breaker abierto, se omite backend", extra={"backend": backend.name})
                continue
            intentado = True
            t0 = time.perf_counter()
            try:
                resp = await self._con_reintentos(
                    lambda b=backend: chat_completions(self.http, b, payload), backend
                )
            except (httpx.TransportError, BackendHTTPError) as exc:
                breaker.record_failure(permiso)
                metrics.REQUESTS_TOTAL.labels(
                    alias=alias, backend=backend.name, status="error"
                ).inc()
                logger.warning(
                    "backend agotado, fallback al siguiente",
                    extra={"backend": backend.name, "error": str(exc)},
                )
                continue

            breaker.record_success(permiso)
            latencia = time.perf_counter() - t0

            if resp.status_code >= 400:  # 4xx: error del cliente, passthrough sin fallback
                try:
                    cuerpo = resp.json()
                except json.JSONDecodeError:
                    cuerpo = {"error": {"message": resp.text, "type": "upstream_error"}}
                return JSONResponse(cuerpo, status_code=resp.status_code)

            data = resp.json()
            uso = data.get("usage") or {}
            tokens_in = int(uso.get("prompt_tokens", 0))
            tokens_out = int(uso.get("completion_tokens", 0))
            coste = self.pricebook.cost_eur(backend.model, tokens_in, tokens_out)

            metrics.REQUEST_LATENCY.labels(alias=alias, backend=backend.name).observe(latencia)
            metrics.REQUESTS_TOTAL.labels(alias=alias, backend=backend.name, status="ok").inc()
            metrics.TOKENS_TOTAL.labels(
                alias=alias, backend=backend.name, direction="in"
            ).inc(tokens_in)
            metrics.TOKENS_TOTAL.labels(
                alias=alias, backend=backend.name, direction="out"
            ).inc(tokens_out)
            metrics.COST_EUR_TOTAL.labels(alias=alias, backend=backend.name).inc(coste)

            await self._record_usage(
                auth,
                alias=alias,
                backend=backend.name,
                model=backend.model,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_eur=coste,
                latency_ms=latencia * 1000.0,
                ab_group=ab_group,
            )

            if cacheable:
                entrada = {
                    "response": data,
                    "model": backend.model,
                    "backend": backend.name,
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "cost_eur": coste,
                }
                await self.exact_cache.set(build_key(chain[0].model, payload), entrada)
                if self.semantic_cache.enabled:
                    await to_thread.run_sync(
                        self.semantic_cache.store, chain[0].model, payload, entrada
                    )

            return JSONResponse(
                data,
                headers={
                    "X-InferaGate-Backend": backend.name,
                    "X-InferaGate-Cache": "miss" if cacheable else "bypass",
                },
            )

        if not intentado:
            return _error(
                503,
                "Ningún backend disponible (circuit breakers abiertos).",
                "upstream_error",
                "no_backend_available",
            )
        return _error(
            502,
            "Todos los backends del alias fallaron tras reintentos y fallback.",
            "upstream_error",
            "all_backends_failed",
        )

    # -------------------------------------------------------------- streaming

    async def _abrir_stream(self, backend: BackendConfig, payload: dict[str, Any]):
        """Abre el stream y espera el primer chunk (permite fallback temprano)."""

        async def _intento():
            agen = stream_chat_completions(self.http, backend, payload)
            try:
                primero = await agen.__anext__()
            except StopAsyncIteration:
                raise BackendHTTPError(backend.name, 502, "stream vacío") from None
            return agen, primero

        return await self._con_reintentos(_intento, backend)

    async def _chat_stream(
        self,
        alias: str,
        chain: list[BackendConfig],
        ab_group: str | None,
        payload: dict[str, Any],
        auth: AuthContext,
        mensajes_originales: list[dict[str, Any]],
    ) -> Response:
        t0 = time.perf_counter()
        intentado = False
        for backend in chain:
            breaker = self.breakers.get(backend.name)
            permiso = breaker.allow_request()
            if permiso is None:
                continue
            intentado = True
            try:
                agen, primero = await self._abrir_stream(backend, payload)
            except BackendClientError as exc:
                try:
                    cuerpo = json.loads(exc.body)
                except json.JSONDecodeError:
                    cuerpo = {"error": {"message": exc.body, "type": "upstream_error"}}
                breaker.record_success(permiso)  # 4xx no es un fallo del backend
                return JSONResponse(cuerpo, status_code=exc.status_code)
            except (httpx.TransportError, BackendHTTPError) as exc:
                breaker.record_failure(permiso)
                metrics.REQUESTS_TOTAL.labels(
                    alias=alias, backend=backend.name, status="error"
                ).inc()
                logger.warning(
                    "stream no disponible, fallback",
                    extra={"backend": backend.name, "error": str(exc)},
                )
                continue

            ttft = time.perf_counter() - t0
            metrics.TTFT.labels(alias=alias, backend=backend.name).observe(ttft)

            generador = self._reenviar_stream(
                alias, backend, ab_group, auth, agen, primero, t0, mensajes_originales, permiso
            )
            return EventSourceResponse(
                generador,
                headers={"X-InferaGate-Backend": backend.name, "X-InferaGate-Cache": "bypass"},
            )

        if not intentado:
            return _error(
                503,
                "Ningún backend disponible (circuit breakers abiertos).",
                "upstream_error",
                "no_backend_available",
            )
        return _error(
            502,
            "Todos los backends del alias fallaron antes del primer chunk.",
            "upstream_error",
            "all_backends_failed",
        )

    async def _reenviar_stream(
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
    ):
        """Reenvía los chunks SSE tal cual, acumulando usage/telemetría.

        Nota: una vez iniciado el stream ya no hay fallback posible; si el
        backend se corta a mitad, el cliente recibe un chunk de error OpenAI
        y la señal final [DONE] para poder distinguir el truncamiento.
        """
        uso: dict[str, int] | None = None
        partes_out: list[str] = []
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
                delta = eleccion.get("delta") or {}
                contenido = delta.get("content")
                if isinstance(contenido, str):
                    partes_out.append(contenido)

        try:
            _procesar(primero)
            yield primero
            async for chunk in agen:
                _procesar(chunk)
                yield chunk
        except (httpx.TransportError, BackendHTTPError) as exc:
            ok = False
            breaker = self.breakers.get(backend.name)
            breaker.record_failure(permiso)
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
                self.breakers.get(backend.name).record_success(permiso)
            if uso:
                tokens_in = int(uso.get("prompt_tokens", 0))
                tokens_out = int(uso.get("completion_tokens", 0))
            else:
                texto_entrada = " ".join(
                    str(m.get("content", "")) for m in mensajes_originales
                )
                texto_salida = "".join(partes_out)
                tokens_in = estimate_tokens(texto_entrada, backend.model)
                tokens_out = estimate_tokens(texto_salida, backend.model) if texto_salida else 0
            coste = self.pricebook.cost_eur(backend.model, tokens_in, tokens_out)
            metrics.REQUEST_LATENCY.labels(alias=alias, backend=backend.name).observe(latencia)
            metrics.REQUESTS_TOTAL.labels(
                alias=alias, backend=backend.name, status="ok" if ok else "error"
            ).inc()
            metrics.TOKENS_TOTAL.labels(alias=alias, backend=backend.name, direction="in").inc(
                tokens_in
            )
            metrics.TOKENS_TOTAL.labels(alias=alias, backend=backend.name, direction="out").inc(
                tokens_out
            )
            metrics.COST_EUR_TOTAL.labels(alias=alias, backend=backend.name).inc(coste)
            await self._record_usage(
                auth,
                alias=alias,
                backend=backend.name,
                model=backend.model,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_eur=coste,
                latency_ms=latencia * 1000.0,
                ab_group=ab_group,
            )

    # ------------------------------------------------------------- embeddings

    async def embed(self, payload: dict[str, Any], auth: AuthContext) -> Response:
        alias = str(payload.get("model", ""))
        self._log_prompt(alias, payload.get("input"))
        try:
            entrada = payload.get("input")
            if auth.pii_mode != "off" and isinstance(entrada, str | list):
                textos = [entrada] if isinstance(entrada, str) else list(entrada)
                mensajes = [{"role": "user", "content": t} for t in textos if isinstance(t, str)]
                mensajes, _ = apply_pii(mensajes, auth.pii_mode)
                if isinstance(entrada, str):
                    payload = {**payload, "input": mensajes[0]["content"]}
                else:
                    payload = {**payload, "input": [m["content"] for m in mensajes]}
            chain, ab_group = self.router.chain_for(alias)
        except GuardrailBlocked as exc:
            return _error(400, str(exc), "invalid_request_error", f"guardrail_{exc.guardrail}")
        except UnknownAliasError as exc:
            return _error(
                404,
                f"El modelo (alias) {alias!r} no existe. Disponibles: {exc.disponibles}.",
                "invalid_request_error",
                "model_not_found",
            )

        intentado = False
        for backend in chain:
            breaker = self.breakers.get(backend.name)
            permiso = breaker.allow_request()
            if permiso is None:
                continue
            intentado = True
            t0 = time.perf_counter()
            try:
                resp = await self._con_reintentos(
                    lambda b=backend: embeddings(self.http, b, payload), backend
                )
            except (httpx.TransportError, BackendHTTPError) as exc:
                breaker.record_failure(permiso)
                metrics.REQUESTS_TOTAL.labels(
                    alias=alias, backend=backend.name, status="error"
                ).inc()
                logger.warning(
                    "backend de embeddings falló, fallback",
                    extra={"backend": backend.name, "error": str(exc)},
                )
                continue

            breaker.record_success(permiso)
            latencia = time.perf_counter() - t0
            if resp.status_code >= 400:
                try:
                    cuerpo = resp.json()
                except json.JSONDecodeError:
                    cuerpo = {"error": {"message": resp.text, "type": "upstream_error"}}
                return JSONResponse(cuerpo, status_code=resp.status_code)

            data = resp.json()
            uso = data.get("usage") or {}
            tokens_in = int(uso.get("prompt_tokens", 0))
            coste = self.pricebook.cost_eur(backend.model, tokens_in, 0)
            metrics.REQUEST_LATENCY.labels(alias=alias, backend=backend.name).observe(latencia)
            metrics.REQUESTS_TOTAL.labels(alias=alias, backend=backend.name, status="ok").inc()
            metrics.TOKENS_TOTAL.labels(alias=alias, backend=backend.name, direction="in").inc(
                tokens_in
            )
            metrics.COST_EUR_TOTAL.labels(alias=alias, backend=backend.name).inc(coste)
            await self._record_usage(
                auth,
                alias=alias,
                backend=backend.name,
                model=backend.model,
                tokens_in=tokens_in,
                tokens_out=0,
                cost_eur=coste,
                latency_ms=latencia * 1000.0,
                ab_group=ab_group,
            )
            return JSONResponse(data, headers={"X-InferaGate-Backend": backend.name})

        if not intentado:
            return _error(
                503,
                "Ningún backend disponible (circuit breakers abiertos).",
                "upstream_error",
                "no_backend_available",
            )
        return _error(
            502,
            "Todos los backends del alias fallaron tras reintentos y fallback.",
            "upstream_error",
            "all_backends_failed",
        )


# --------------------------------------------------------------------- rutas


def _gateway(request: Request) -> Gateway:
    return request.app.state.gateway


@router.post("/v1/chat/completions")
async def post_chat_completions(request: Request):
    """Chat completions OpenAI-compatible (SSE si stream=true)."""
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return _error(400, "Cuerpo JSON inválido.", "invalid_request_error", "invalid_json")
    return await _gateway(request).chat(payload, request.state.auth)


@router.post("/v1/embeddings")
async def post_embeddings(request: Request):
    """Embeddings OpenAI-compatible."""
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return _error(400, "Cuerpo JSON inválido.", "invalid_request_error", "invalid_json")
    return await _gateway(request).embed(payload, request.state.auth)


@router.get("/v1/models")
async def get_models(request: Request):
    """Lista los alias lógicos publicados por el gateway (formato OpenAI)."""
    gw = _gateway(request)
    return {
        "object": "list",
        "data": [
            {"id": alias, "object": "model", "created": 0, "owned_by": "inferagate"}
            for alias in gw.router.aliases
        ],
    }
