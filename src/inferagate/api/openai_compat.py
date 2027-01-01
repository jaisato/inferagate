"""Endpoints OpenAI-compatible: /v1/chat/completions, /v1/embeddings, /v1/models.

Passthrough fiel del contrato OpenAI: el gateway solo reescribe `model`
(alias → modelo real del backend elegido) y añade cabeceras informativas
`X-InferaGate-*`. El resto del payload y de la respuesta viaja sin tocar.

El Gateway orquesta; la mecánica vive en componentes propios:
`BackendExecutor` (breaker + reintentos), `UsageRecorder` (métricas +
liquidación + fila usage), `BudgetLedger` (reserva del coste estimado antes
de llamar al backend) y `StreamRelay` (reenvío SSE con contabilidad).
"""

from __future__ import annotations

import functools
import json
import logging
import math
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from anyio import to_thread
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from inferagate.api.execution import BackendExecutor
from inferagate.api.streaming import GuardedStreamResponse, StreamRelay
from inferagate.api.usage import (
    MAX_TOKENS_REPORTADOS,
    Cotas,
    UsageRecorder,
    anular_no_finitos,
    estimate_prompt_tokens,
    reported_tokens,
)
from inferagate.auth.budget import BudgetExceeded, BudgetLedger, Reservation
from inferagate.auth.middleware import AuthContext
from inferagate.cache.exact import build_key, should_cache
from inferagate.config import BackendConfig
from inferagate.guardrails import GuardrailBlocked
from inferagate.guardrails.injection import apply_injection
from inferagate.guardrails.pii import apply_pii
from inferagate.routing.breaker import BreakerPermit
from inferagate.routing.providers.openai_like import (
    BackendClientError,
    BackendCredentialError,
    BackendHTTPError,
    chat_completions,
    embeddings,
)
from inferagate.routing.router import UnknownAliasError
from inferagate.settings import RAZON_ASCII_MAX, RAZON_ASCII_MIN
from inferagate.telemetry import metrics

logger = logging.getLogger("inferagate.api")

router = APIRouter()


def _error(
    status: int, mensaje: str, tipo: str, codigo: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": mensaje, "type": tipo, "code": codigo}},
        status_code=status,
        headers=headers,
    )


class _RespuestaBackend(JSONResponse):
    """JSONResponse para un cuerpo que viene de un backend (o de la caché).

    El JSON de un backend no siempre es estricto: un servidor en Python que
    serializa con ``json.dumps`` por defecto emite ``NaN`` o ``-Infinity`` (p. ej.
    el ``logprob`` de un token imposible), ``1e400`` llega como ``inf`` al
    parsear y un escape ``\\ud83d`` suelto da un surrogate que UTF-8 no codifica.
    ``JSONResponse`` (``allow_nan=False``, UTF-8) lanzaba ValueError: 500 después
    de haber consumido y facturado el backend, y en una petición cacheable la
    entrada ya guardada repetía el 500 en cada acierto. Solo en ese caso se
    anulan los números no finitos, a cualquier nivel (antes solo en ``usage``), y
    se serializa con escapes ASCII, que dejan el surrogate tal como llegó. El
    camino normal no recorre ni serializa dos veces la respuesta.
    """

    def render(self, content: Any) -> bytes:
        try:
            return super().render(content)
        except ValueError:  # incluye UnicodeEncodeError
            return json.dumps(
                anular_no_finitos(content),
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("ascii")


def _all_backends_failed(fallos: list[Exception], detalle: str) -> JSONResponse:
    """502 genérico; si TODOS los backends respondieron 429, se reenvía un 429
    con el menor Retry-After que pidieron (el cliente sabe cuándo insistir)."""
    if fallos and all(
        isinstance(f, BackendHTTPError) and f.status_code == 429 for f in fallos
    ):
        esperas = [f.retry_after for f in fallos if isinstance(f, BackendHTTPError)
                   and f.retry_after is not None]
        cabeceras = {"Retry-After": str(math.ceil(min(esperas)))} if esperas else None
        return _error(
            429,
            "Todos los backends del alias están limitando peticiones (429).",
            "upstream_error",
            "upstream_rate_limited",
            cabeceras,
        )
    return _error(502, detalle, "upstream_error", "all_backends_failed")


async def _con_json(
    backend: BackendConfig, llamada: Awaitable[httpx.Response]
) -> tuple[httpx.Response, Any]:
    """Respuesta del backend y, si es 2xx/3xx, su cuerpo JSON ya parseado.

    Un 200 cuyo cuerpo no es JSON (un proxy intermedio que devuelve HTML, una
    respuesta truncada) hacía lanzar ``resp.json()`` FUERA del manejo de
    errores: 500 al cliente y el breaker contaba un éxito. Parseado aquí, dentro
    de la llamada reintentable, es un fallo del backend como un 502: reintento,
    fallback al siguiente y fallo en el breaker.
    """
    resp = await llamada
    if resp.status_code >= 400:
        return resp, None
    try:
        return resp, resp.json()
    except ValueError as exc:  # JSONDecodeError y UnicodeDecodeError
        raise BackendHTTPError(
            backend.name, 502, f"respuesta {resp.status_code} sin JSON válido: {resp.text}"
        ) from exc


def _gateway_overloaded(alias: str, backend: BackendConfig) -> JSONResponse:
    """503 por saturación del propio gateway: todas las conexiones del pool hacia
    los backends están ocupadas (IG_HTTP_MAX_CONNECTIONS)."""
    logger.warning(
        "pool de conexiones a backends agotado; se rechaza la petición",
        extra={"backend": backend.name},
    )
    metrics.REQUESTS_TOTAL.labels(alias=alias, backend=backend.name, status="overloaded").inc()
    return _error(
        503,
        "El gateway está saturado (sin conexiones libres hacia los backends); reintenta.",
        "server_error",
        "gateway_overloaded",
        {"Retry-After": "1"},
    )


def _invalid_request(mensaje: str) -> JSONResponse:
    return _error(400, mensaje, "invalid_request_error", "invalid_request")


def _budget_error(auth: AuthContext, exc: BudgetExceeded) -> JSONResponse:
    """La estimación no cabe en el saldo: 429 insufficient_quota (como OpenAI)."""
    logger.warning(
        "reserva de presupuesto rechazada",
        extra={"key": auth.name, "estimate_eur": exc.estimate_eur, "spent_eur": exc.spent_eur},
    )
    metrics.BUDGET_REJECTIONS.labels(reason="insufficient").inc()
    return _error(
        429,
        f"Presupuesto mensual insuficiente: la petición podría costar hasta "
        f"{exc.estimate_eur:.4f} € y quedan {exc.remaining_eur:.4f} €.",
        "insufficient_quota",
        "budget_insufficient",
    )


def _pide_audio(payload: dict[str, Any]) -> bool:
    """True si la petición pide salida de audio (modalities o parámetro audio)."""
    modalidades = payload.get("modalities")
    return (isinstance(modalidades, list) and "audio" in modalidades) or bool(
        payload.get("audio")
    )


def _entero(valor: Any, defecto: int) -> int:
    """Entero positivo del payload o el valor por defecto (nunca lanza).

    Acotado a ``MAX_TOKENS_REPORTADOS``: un ``max_tokens``/``n`` enorme del
    cliente (``10**400``, o ``1e400`` que llega como inf) desbordaba el cálculo
    de coste en float con un 500; acotado, la reserva simplemente no cabe
    (429 budget_insufficient).
    """
    try:
        n = int(valor)
    except (TypeError, ValueError, OverflowError):
        return defecto
    if n <= 0:
        return defecto
    return min(n, MAX_TOKENS_REPORTADOS)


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


RAZON_ASCII_POR_DEFECTO = 1.0  # un token por byte: la cota segura


def validate_ascii_ratio(ascii_chars_per_token: float) -> float:
    """Valida la razón caracteres ASCII/token: finita y en [0.1, 100].

    Por debajo de 0.1 no tiene sentido (1.0 ya es un token por byte) y una razón
    diminuta (5e-324) hace ``ascii / razón`` infinito y desborda ``math.ceil``.
    """
    if not (
        math.isfinite(ascii_chars_per_token)
        and RAZON_ASCII_MIN <= ascii_chars_per_token <= RAZON_ASCII_MAX
    ):
        raise ValueError(
            f"ascii_chars_per_token debe ser finito y estar en "
            f"[{RAZON_ASCII_MIN}, {RAZON_ASCII_MAX}]"
        )
    return float(ascii_chars_per_token)


def estimate_tokens(
    text: str, model: str, ascii_chars_per_token: float = RAZON_ASCII_POR_DEFECTO
) -> int:
    """Tokens del texto cuando el backend no reporta usage.

    Usa tiktoken si está instalado y conoce el modelo; si no, la heurística
    :func:`heuristic_tokens` con la razón ASCII indicada (cada gateway pasa la
    suya, sin estado global).
    """
    encoder = _encoder(model)
    if encoder is not None:
        try:
            # El texto viene del cliente o del backend (mensajes, tools,
            # response_format...): «<|endoftext|>» y demás tokens especiales
            # se cuentan como texto normal en vez de hacer lanzar a tiktoken.
            return max(1, len(encoder.encode(text, disallowed_special=())))
        except Exception:  # noqa: BLE001 - estimar nunca debe romper la petición
            logger.warning("tiktoken no pudo tokenizar; se usa la heurística")
    return heuristic_tokens(text, ascii_chars_per_token)


def heuristic_tokens(
    text: str, ascii_chars_per_token: float = RAZON_ASCII_POR_DEFECTO
) -> int:
    """Estimación sin tokenizador (tiktoken ausente o modelo desconocido).

    Sobreestima a propósito: un BPE a nivel de byte nunca necesita más tokens
    que bytes, así que por defecto cuenta un token por byte UTF-8. El ASCII
    usa ``ascii_chars_per_token`` (IG_BUDGET_HEURISTIC_ASCII_CHARS_PER_TOKEN;
    1.0 = un token por carácter; ≈4 es lo típico en inglés, pero texto de alta
    entropía como base64, hashes o código minificado lo infraestimaba). Lo no
    ASCII (CJK, emoji...) siempre cuenta un token por byte UTF-8.
    ``surrogatepass`` evita que un surrogate suelto lance.
    """
    ascii_ = 0
    bytes_no_ascii = 0
    for c in text:
        if ord(c) < 128:
            ascii_ += 1
        else:
            bytes_no_ascii += len(c.encode("utf-8", "surrogatepass"))
    return max(1, math.ceil(ascii_ / ascii_chars_per_token) + bytes_no_ascii)


def _ids_de_tokens(valor: Any) -> bool:
    return isinstance(valor, list) and all(
        isinstance(t, int) and not isinstance(t, bool) for t in valor
    )


def estimate_embedding_tokens(
    entrada: Any, model: str, estimador: Callable[[str, str], int] = estimate_tokens
) -> int:
    """Tokens de la entrada de /v1/embeddings cuando el backend no reporta usage.

    La entrada puede venir ya tokenizada (lista de IDs o lista de listas de
    IDs): entonces se cuentan los IDs; tokenizar su texto decimal
    («1234, 5678») no tiene relación con los tokens reales.

    Acotada a ``MAX_TOKENS_REPORTADOS``, como las estimaciones del chat: va a la
    misma columna INTEGER de ``usage``, y con IG_MAX_REQUEST_BYTES subido y una
    razón de 0.1 caracteres por token la heurística pasa de 2**31.
    """
    return min(_tokens_embedding(entrada, model, estimador), MAX_TOKENS_REPORTADOS)


def _tokens_embedding(entrada: Any, model: str, estimador: Callable[[str, str], int]) -> int:
    if _ids_de_tokens(entrada) and entrada:
        return len(entrada)
    elementos = entrada if isinstance(entrada, list) else [entrada]
    ids = 0
    textos: list[str] = []
    for elemento in elementos:
        if _ids_de_tokens(elemento):
            ids += len(elemento)
        else:
            textos.append(str(elemento))
    if not textos:
        return max(1, ids)
    return ids + estimador(" ".join(textos), model)


class Gateway:
    """Orquesta guardarraíles → caché → reserva → enrutado → telemetría → uso."""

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
        budget: BudgetLedger | None = None,
    ) -> None:
        self.settings = settings
        self.router = model_router
        self.breakers = breakers
        self.pricebook = pricebook
        self.exact_cache = exact_cache
        self.semantic_cache = semantic_cache
        self.http = http_client
        self.session_factory = session_factory
        self.budget = budget if budget is not None else BudgetLedger(session_factory)
        self.usage = UsageRecorder(session_factory, self.budget)
        self.executor = BackendExecutor(
            breakers,
            settings.retry_max_attempts,
            settings.retry_backoff_base,
            settings.retry_after_max_seconds,
        )
        # Estimador propio de este gateway: la razón ASCII viaja con él (sin
        # estado global), así dos apps en un proceso no se pisan.
        self._estimar: Callable[[str, str], int] = functools.partial(
            estimate_tokens,
            ascii_chars_per_token=validate_ascii_ratio(
                settings.budget_heuristic_ascii_chars_per_token
            ),
        )
        self.stream_relay = StreamRelay(
            self.executor,
            self.usage,
            pricebook,
            self._estimar,
        )

    # ------------------------------------------------------------------ utils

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

    # ------------------------------------------------------------ presupuesto

    def _estimate_chat(
        self, chain: list[BackendConfig], payload: dict[str, Any], mensajes: list[dict[str, Any]]
    ) -> float:
        """Cota superior del coste de un chat en el backend más caro de la cadena:
        tokens de entrada estimados × max_tokens de salida."""
        tokens_in = estimate_prompt_tokens(
            mensajes,
            payload,
            chain[0].model,
            self._estimar,
            self._cotas(),
        )
        tokens_out = self._reserved_output_tokens(payload)
        return max(self.pricebook.cost_eur(b.model, tokens_in, tokens_out) for b in chain)

    def _cotas(self) -> Cotas:
        """Cotas de ficheros y audio configuradas (leídas en cada petición)."""
        return Cotas(
            fichero=self.settings.budget_estimate_file_ref_tokens,
            audio=self.settings.budget_estimate_audio_tokens,
            imagen=self.settings.budget_estimate_image_tokens,
        )

    def _reserved_output_tokens(self, payload: dict[str, Any]) -> int:
        """Tokens de salida reservados: (texto + audio) × n por elección.

        - texto: max_completion_tokens (o max_tokens, o
          IG_BUDGET_ESTIMATE_MAX_TOKENS, que entonces se inyecta en la petición
          reenviada como límite real; ver :meth:`_payload_backend`);
        - audio: IG_BUDGET_ESTIMATE_AUDIO_TOKENS si se pide salida de audio
          (``modalities`` con ``"audio"`` o parámetro ``audio``), 0 si no.

        Cuando el backend no reporta ``completion_tokens`` la salida se liquida
        exactamente a este valor, por construcción:
        - es el techo: el backend aplica el límite de salida de la petición, así
          que no puede generar más; estimar la salida visible (heurística de un
          token por byte, audio por bytes) la sobrestimaba varias veces;
        - es el suelo: el razonamiento oculto de los modelos de razonamiento no
          aparece en la respuesta y no se puede reconstruir.
        Así la liquidación nunca supera la reserva. Si el backend sí reporta
        usage, se factura lo reportado (autoritativo), que solo puede superar la
        reserva si el backend ignora el límite.

        El producto se acota a ``MAX_TOKENS_REPORTADOS``, como cada factor: sin
        tope, ``max_tokens`` y ``n`` enormes daban hasta 10**18 tokens. Con un
        modelo a 0 € (los locales, el precio por defecto) la reserva cabía, y si
        el backend no reportaba usage (streaming sin ``include_usage``) esa
        salida iba a la fila de ``usage``, cuyas columnas son INTEGER: en
        PostgreSQL la inserción fallaba (fuera de rango) y la fila se perdía.
        """
        limite = payload.get("max_completion_tokens")
        if limite is None:
            limite = payload.get("max_tokens")
        por_eleccion = _entero(limite, self.settings.budget_estimate_max_tokens)
        if _pide_audio(payload):
            por_eleccion += self.settings.budget_estimate_audio_tokens
        return min(por_eleccion * _entero(payload.get("n"), 1), MAX_TOKENS_REPORTADOS)

    def _payload_backend(
        self, payload: dict[str, Any], backend: BackendConfig
    ) -> dict[str, Any]:
        """Petición a reenviar: si el cliente no fija límite de salida, se
        inyecta IG_BUDGET_ESTIMATE_MAX_TOKENS (+ la cota de audio si se pide
        salida de audio) por elección, para que la reserva sea un límite que el
        backend aplica de verdad. El parámetro es ``injected_limit_param`` del
        backend o, si no lo fija, IG_BUDGET_INJECTED_LIMIT_PARAM ("max_tokens"
        por defecto; "max_completion_tokens" para modelos de razonamiento de
        OpenAI). Si el cliente ya envía cualquiera de los dos no se inyecta
        nada. La contabilidad usa el payload original."""
        if any(payload.get(campo) is not None for campo in ("max_tokens", "max_completion_tokens")):
            return payload
        limite = self.settings.budget_estimate_max_tokens
        if _pide_audio(payload):
            limite += self.settings.budget_estimate_audio_tokens
        parametro = backend.injected_limit_param or self.settings.budget_injected_limit_param
        return {**payload, parametro: limite}

    def _estimate_embed(self, chain: list[BackendConfig], entrada: Any) -> float:
        tokens_in = estimate_embedding_tokens(entrada, chain[0].model, self._estimar)
        return max(self.pricebook.cost_eur(b.model, tokens_in, 0) for b in chain)

    async def _reservar(self, auth: AuthContext, estimacion: float) -> Reservation:
        return await self.budget.reserve(
            auth.key_id, auth.budget_eur, estimacion, auth.budget_snapshot
        )

    # ------------------------------------------------------------- chat (core)

    async def chat(self, payload: dict[str, Any], auth: AuthContext) -> Response:
        alias = str(payload.get("model", ""))
        mensajes = payload.get("messages")
        if mensajes is not None and not (
            isinstance(mensajes, list) and all(isinstance(m, dict) for m in mensajes)
        ):
            # Antes llegaba a los guardarraíles y reventaba con un 500
            # (``str.get``/``int`` no iterable): es un error del cliente.
            return _invalid_request("'messages' debe ser una lista de objetos mensaje.")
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
        return await self._chat_no_stream(
            alias, chain, ab_group, payload, auth, mensajes_originales
        )

    async def _cache_lookup(
        self, alias: str, chain: list[BackendConfig], payload: dict[str, Any], auth: AuthContext
    ) -> Response | None:
        """Busca en caché exacta y semántica (la clave usa el backend primario).

        Ambas se consultan en el ámbito de la API key: nunca se sirve a una
        clave una respuesta cacheada para otra.
        """
        modelo_primario = chain[0].model
        ambito = auth.cache_scope
        entrada = await self.exact_cache.get(build_key(modelo_primario, payload, ambito))
        origen = "exact"
        if entrada is None and self.semantic_cache.enabled:
            entrada = await to_thread.run_sync(
                self.semantic_cache.lookup, modelo_primario, payload, ambito
            )
            origen = "semantic"
        if entrada is None:
            return None

        self.exact_cache.record_savings(float(entrada.get("cost_eur", 0.0)))
        self.usage.count_cached(alias, origen)
        await self.usage.record(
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
        return _RespuestaBackend(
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
        mensajes_originales: list[dict[str, Any]],
    ) -> Response:
        cacheable = should_cache(payload, self.settings)
        if cacheable:
            # Un acierto no cuesta nada: se sirve sin consumir saldo reservable.
            en_cache = await self._cache_lookup(alias, chain, payload, auth)
            if en_cache is not None:
                return en_cache

        try:
            reserva = await self._reservar(
                auth, self._estimate_chat(chain, payload, mensajes_originales)
            )
        except BudgetExceeded as exc:
            return _budget_error(auth, exc)
        try:
            return await self._chat_backends(
                alias, chain, ab_group, payload, auth, cacheable, reserva, mensajes_originales
            )
        finally:
            reserva.release()  # no-op si se liquidó con el coste real

    async def _chat_backends(
        self,
        alias: str,
        chain: list[BackendConfig],
        ab_group: str | None,
        payload: dict[str, Any],
        auth: AuthContext,
        cacheable: bool,
        reserva: Reservation,
        mensajes_originales: list[dict[str, Any]] | None = None,
    ) -> Response:
        intentado = False
        fallos: list[Exception] = []
        for backend in chain:
            permiso = self.executor.permit(backend)
            if permiso is None:
                logger.info("breaker abierto, se omite backend", extra={"backend": backend.name})
                continue
            intentado = True
            t0 = time.perf_counter()
            try:
                resp, cuerpo_json = await self.executor.with_retries(
                    lambda b=backend: _con_json(
                        b, chat_completions(self.http, b, self._payload_backend(payload, b))
                    ),
                    backend,
                )
                self.executor.success(backend, permiso)
            except httpx.PoolTimeout:
                self.executor.release(backend, permiso)
                return _gateway_overloaded(alias, backend)
            except (httpx.TransportError, BackendHTTPError, BackendCredentialError) as exc:
                fallos.append(exc)
                self.executor.failure(backend, permiso)
                self.usage.count_error(alias, backend.name)
                logger.warning(
                    "backend agotado, fallback al siguiente",
                    extra={"backend": backend.name, "error": str(exc)},
                )
                continue
            finally:
                # Salida sin veredicto (excepción no prevista): cuenta como fallo
                # y, si era la sonda de half-open, libera su plaza.
                self.executor.abandon(backend, permiso)
            latencia = time.perf_counter() - t0

            if resp.status_code >= 400:  # 4xx (salvo 408/429): del cliente, sin fallback
                try:
                    cuerpo = resp.json()
                except ValueError:  # JSONDecodeError y UnicodeDecodeError (no UTF-8)
                    cuerpo = {"error": {"message": resp.text, "type": "upstream_error"}}
                return _RespuestaBackend(cuerpo, status_code=resp.status_code)

            data = cuerpo_json
            uso = data.get("usage") if isinstance(data, dict) else None
            # Sin usage reportado se estima (como en streaming): facturar 0
            # dejaba esas peticiones gratis y fuera del presupuesto.
            tokens_in = reported_tokens(uso, "prompt_tokens")
            if tokens_in is None:
                tokens_in = estimate_prompt_tokens(
                    mensajes_originales or payload.get("messages"),
                    payload,
                    backend.model,
                    self._estimar,
                    self._cotas(),
                )
            tokens_out = reported_tokens(uso, "completion_tokens")
            if tokens_out is None:
                # Sin completion_tokens se liquida exactamente la salida
                # reservada (ver _reserved_output_tokens).
                tokens_out = self._reserved_output_tokens(payload)
            coste = self.pricebook.cost_eur(backend.model, tokens_in, tokens_out)

            self.usage.observe(
                alias,
                backend.name,
                status="ok",
                latency_s=latencia,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_eur=coste,
            )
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

            if cacheable:
                entrada = {
                    "response": data,
                    "model": backend.model,
                    "backend": backend.name,
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "cost_eur": coste,
                }
                ambito = auth.cache_scope
                await self.exact_cache.set(build_key(chain[0].model, payload, ambito), entrada)
                if self.semantic_cache.enabled:
                    await to_thread.run_sync(
                        self.semantic_cache.store, chain[0].model, payload, entrada, ambito
                    )

            return _RespuestaBackend(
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
        return _all_backends_failed(
            fallos, "Todos los backends del alias fallaron tras reintentos y fallback."
        )

    # -------------------------------------------------------------- streaming

    async def _chat_stream(
        self,
        alias: str,
        chain: list[BackendConfig],
        ab_group: str | None,
        payload: dict[str, Any],
        auth: AuthContext,
        mensajes_originales: list[dict[str, Any]],
    ) -> Response:
        try:
            reserva = await self._reservar(
                auth, self._estimate_chat(chain, payload, mensajes_originales)
            )
        except BudgetExceeded as exc:
            return _budget_error(auth, exc)
        try:
            respuesta = await self._open_stream(
                alias, chain, ab_group, payload, auth, mensajes_originales, reserva
            )
        except BaseException:
            reserva.release()
            raise
        if not isinstance(respuesta, GuardedStreamResponse):
            reserva.release()  # error JSON: no hay stream que la liquide
        return respuesta

    async def _open_stream(
        self,
        alias: str,
        chain: list[BackendConfig],
        ab_group: str | None,
        payload: dict[str, Any],
        auth: AuthContext,
        mensajes_originales: list[dict[str, Any]],
        reserva: Reservation,
    ) -> Response:
        """Abre el stream con fallback temprano; el SSE devuelto posee la reserva."""
        t0 = time.perf_counter()
        intentado = False
        fallos: list[Exception] = []
        for backend in chain:
            permiso = self.executor.permit(backend)
            if permiso is None:
                continue
            intentado = True
            entregado = False  # el permiso pasa al relay al devolver el SSE
            try:
                agen, primero = await self.stream_relay.open(
                    self.http, backend, self._payload_backend(payload, backend)
                )
            except BackendClientError as exc:
                try:
                    cuerpo = json.loads(exc.body)
                except json.JSONDecodeError:
                    cuerpo = {"error": {"message": exc.body, "type": "upstream_error"}}
                self.executor.success(backend, permiso)  # 4xx no es un fallo del backend
                return _RespuestaBackend(cuerpo, status_code=exc.status_code)
            except httpx.PoolTimeout:
                self.executor.release(backend, permiso)
                return _gateway_overloaded(alias, backend)
            except (httpx.TransportError, BackendHTTPError, BackendCredentialError) as exc:
                fallos.append(exc)
                self.executor.failure(backend, permiso)
                self.usage.count_error(alias, backend.name)
                logger.warning(
                    "stream no disponible, fallback",
                    extra={"backend": backend.name, "error": str(exc)},
                )
                continue
            else:
                ttft = time.perf_counter() - t0
                metrics.TTFT.labels(alias=alias, backend=backend.name).observe(ttft)

                generador = self.stream_relay.relay(
                    alias, backend, ab_group, auth, agen, primero, t0, mensajes_originales,
                    permiso, reserva, payload, self._reserved_output_tokens(payload),
                    self._cotas(),
                )

                def _cerrar(b: BackendConfig = backend, p: BreakerPermit = permiso) -> None:
                    reserva.release()
                    self.executor.abandon(b, p)

                entregado = True
                return GuardedStreamResponse(
                    generador,
                    on_close=_cerrar,
                    headers={
                        "X-InferaGate-Backend": backend.name,
                        "X-InferaGate-Cache": "bypass",
                    },
                )
            finally:
                if not entregado:
                    self.executor.abandon(backend, permiso)

        if not intentado:
            return _error(
                503,
                "Ningún backend disponible (circuit breakers abiertos).",
                "upstream_error",
                "no_backend_available",
            )
        return _all_backends_failed(
            fallos, "Todos los backends del alias fallaron antes del primer chunk."
        )

    # ------------------------------------------------------------- embeddings

    async def embed(self, payload: dict[str, Any], auth: AuthContext) -> Response:
        alias = str(payload.get("model", ""))
        self._log_prompt(alias, payload.get("input"))
        entrada_original = payload.get("input")
        try:
            entrada = entrada_original
            if auth.pii_mode != "off" and isinstance(entrada, str | list):
                elementos = [entrada] if isinstance(entrada, str) else list(entrada)
                # Solo se analizan los textos; los IDs ya tokenizados (lista de
                # enteros o lista de listas) no son texto y se reenvían en su
                # sitio. Antes se reconstruía ``input`` solo con los textos: una
                # entrada tokenizada llegaba al backend como ``[]`` (y una mixta
                # perdía sus elementos tokenizados) en el modo por defecto, mask.
                posiciones = [i for i, e in enumerate(elementos) if isinstance(e, str)]
                mensajes = [{"role": "user", "content": elementos[i]} for i in posiciones]
                mensajes, hallazgos = apply_pii(mensajes, auth.pii_mode)
                if hallazgos:
                    for i, mensaje in zip(posiciones, mensajes, strict=True):
                        elementos[i] = mensaje["content"]
                    nueva = elementos[0] if isinstance(entrada, str) else elementos
                    payload = {**payload, "input": nueva}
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

        try:
            reserva = await self._reservar(auth, self._estimate_embed(chain, entrada_original))
        except BudgetExceeded as exc:
            return _budget_error(auth, exc)
        try:
            return await self._embed_backends(
                alias, chain, ab_group, payload, auth, reserva, entrada_original
            )
        finally:
            reserva.release()

    async def _embed_backends(
        self,
        alias: str,
        chain: list[BackendConfig],
        ab_group: str | None,
        payload: dict[str, Any],
        auth: AuthContext,
        reserva: Reservation,
        entrada_original: Any = None,
    ) -> Response:
        intentado = False
        fallos: list[Exception] = []
        for backend in chain:
            permiso = self.executor.permit(backend)
            if permiso is None:
                continue
            intentado = True
            t0 = time.perf_counter()
            try:
                resp, cuerpo_json = await self.executor.with_retries(
                    lambda b=backend: _con_json(b, embeddings(self.http, b, payload)), backend
                )
                self.executor.success(backend, permiso)
            except httpx.PoolTimeout:
                self.executor.release(backend, permiso)
                return _gateway_overloaded(alias, backend)
            except (httpx.TransportError, BackendHTTPError, BackendCredentialError) as exc:
                fallos.append(exc)
                self.executor.failure(backend, permiso)
                self.usage.count_error(alias, backend.name)
                logger.warning(
                    "backend de embeddings falló, fallback",
                    extra={"backend": backend.name, "error": str(exc)},
                )
                continue
            finally:
                self.executor.abandon(backend, permiso)
            latencia = time.perf_counter() - t0
            if resp.status_code >= 400:
                try:
                    cuerpo = resp.json()
                except ValueError:  # JSONDecodeError y UnicodeDecodeError (no UTF-8)
                    cuerpo = {"error": {"message": resp.text, "type": "upstream_error"}}
                return _RespuestaBackend(cuerpo, status_code=resp.status_code)

            data = cuerpo_json
            uso = data.get("usage") if isinstance(data, dict) else None
            tokens_in = reported_tokens(uso, "prompt_tokens")
            if tokens_in is None:
                entrada = entrada_original if entrada_original is not None else payload.get("input")
                tokens_in = estimate_embedding_tokens(entrada, backend.model, self._estimar)
            coste = self.pricebook.cost_eur(backend.model, tokens_in, 0)
            self.usage.observe(
                alias,
                backend.name,
                status="ok",
                latency_s=latencia,
                tokens_in=tokens_in,
                tokens_out=None,  # embeddings no emite dirección de salida
                cost_eur=coste,
            )
            await self.usage.record(
                auth,
                alias=alias,
                backend=backend.name,
                model=backend.model,
                tokens_in=tokens_in,
                tokens_out=0,
                cost_eur=coste,
                latency_ms=latencia * 1000.0,
                ab_group=ab_group,
                reservation=reserva,
            )
            return _RespuestaBackend(data, headers={"X-InferaGate-Backend": backend.name})

        if not intentado:
            return _error(
                503,
                "Ningún backend disponible (circuit breakers abiertos).",
                "upstream_error",
                "no_backend_available",
            )
        return _all_backends_failed(
            fallos, "Todos los backends del alias fallaron tras reintentos y fallback."
        )


# --------------------------------------------------------------------- rutas


def _gateway(request: Request) -> Gateway:
    return request.app.state.gateway


def _float_finito(texto: str) -> float:
    valor = float(texto)
    if not math.isfinite(valor):
        raise ValueError(f"número no finito: {texto}")
    return valor


def _rechazar_constante(texto: str) -> Any:
    raise ValueError(f"constante no válida en JSON: {texto}")


class _CuerpoDemasiadoGrande(Exception):
    """El cuerpo de la petición supera IG_MAX_REQUEST_BYTES."""


async def _leer_cuerpo(request: Request, limite: int) -> bytes:
    """Cuerpo completo, cortando en cuanto supera ``limite`` bytes.

    ``Content-Length`` decide antes de leer nada; un cuerpo ``chunked`` (o uno
    que no coincide con lo anunciado) se cuenta mientras llega.
    """
    anunciado = request.headers.get("content-length", "")
    if anunciado.isdecimal() and int(anunciado) > limite:
        raise _CuerpoDemasiadoGrande
    trozos: list[bytes] = []
    recibidos = 0
    async for trozo in request.stream():
        recibidos += len(trozo)
        if recibidos > limite:
            raise _CuerpoDemasiadoGrande
        trozos.append(trozo)
    return b"".join(trozos)


async def _leer_json(request: Request) -> Any:
    """Cuerpo JSON estricto: rechaza NaN/Infinity y números que desbordan a inf
    (``1e400``). Reenviarlos rompía la serialización hacia el backend (500).
    Lanza ``_CuerpoDemasiadoGrande`` si supera IG_MAX_REQUEST_BYTES."""
    limite = _gateway(request).settings.max_request_bytes
    return json.loads(
        await _leer_cuerpo(request, limite),
        parse_float=_float_finito,
        parse_constant=_rechazar_constante,
    )


async def _leer_payload(request: Request) -> dict[str, Any] | JSONResponse:
    """Payload de un endpoint /v1: objeto JSON o la respuesta de error (400/413).

    Un cuerpo JSON válido que no es un objeto (``[]``, ``"hola"``) o unos
    ``messages`` que no son una lista de objetos llegaban al gateway, que hacía
    ``payload.get(...)``/``mensaje.get(...)`` y respondía 500.
    """
    try:
        payload = await _leer_json(request)
    except _CuerpoDemasiadoGrande:
        limite = _gateway(request).settings.max_request_bytes
        return _error(
            413,
            f"El cuerpo de la petición supera el máximo de {limite} bytes.",
            "invalid_request_error",
            "request_too_large",
            {"Connection": "close"},
        )
    except ValueError:  # incluye json.JSONDecodeError
        return _error(400, "Cuerpo JSON inválido.", "invalid_request_error", "invalid_json")
    if not isinstance(payload, dict):
        return _error(
            400, "El cuerpo debe ser un objeto JSON.", "invalid_request_error", "invalid_body"
        )
    mensajes = payload.get("messages")
    if mensajes is not None and not (
        isinstance(mensajes, list) and all(isinstance(m, dict) for m in mensajes)
    ):
        return _error(
            400,
            "'messages' debe ser una lista de objetos.",
            "invalid_request_error",
            "invalid_messages",
        )
    return payload


@router.post("/v1/chat/completions")
async def post_chat_completions(request: Request):
    """Chat completions OpenAI-compatible (SSE si stream=true)."""
    payload = await _leer_payload(request)
    if isinstance(payload, Response):
        return payload
    return await _gateway(request).chat(payload, request.state.auth)


@router.post("/v1/embeddings")
async def post_embeddings(request: Request):
    """Embeddings OpenAI-compatible."""
    payload = await _leer_payload(request)
    if isinstance(payload, Response):
        return payload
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


def _consultar_resumen_uso(session_factory, key_id: int) -> dict[str, Any]:
    from inferagate.db import key_usage_summary

    with session_factory() as session:
        return key_usage_summary(session, key_id)


@router.get("/v1/usage")
async def get_usage(request: Request):
    """Autoservicio de cuota y consumo mensual para la API key autenticada."""
    gw = _gateway(request)
    auth: AuthContext = request.state.auth
    # La lectura que el middleware acaba de tomar bajo el candado de la clave
    # (la misma que decidió el corte); releerla solo duplicaba la consulta.
    lectura = auth.budget_snapshot
    if lectura is None:
        lectura = await gw.budget.snapshot(auth.key_id)
    # anyio 4.17 tipa `*args: *PosArgsT`; mypy infiere mal un callback de
    # aridad 2. partial enlaza los argumentos y deja un callable sin args extra.
    resumen = await to_thread.run_sync(
        functools.partial(_consultar_resumen_uso, gw.session_factory, auth.key_id)
    )
    presupuesto = auth.budget_eur
    gastado = lectura.total_eur
    return {
        "object": "usage_summary",
        "key_name": auth.name,
        "monthly_budget_eur": presupuesto,
        "persisted_eur": round(lectura.persisted_eur, 6),
        "in_flight_eur": round(lectura.in_flight_eur, 6),
        "spent_eur": round(gastado, 6),
        "remaining_eur": round(max(0.0, presupuesto - gastado), 6) if presupuesto > 0 else None,
        "budget_ratio": round((gastado / presupuesto) if presupuesto > 0 else 0.0, 4),
        "exhausted": bool(presupuesto > 0 and gastado >= presupuesto),
        **resumen,
    }
