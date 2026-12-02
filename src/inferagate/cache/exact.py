"""Caché exacta de respuestas de chat en Redis.

Clave: SHA-256 de (ámbito de la API key + modelo_real + messages normalizados +
parámetros relevantes). La normalización garantiza que el orden de los
parámetros y el whitespace accesorio no fragmenten la caché; el ámbito la aísla
por clave, de modo que ninguna recibe respuestas generadas para otra ni puede
sondear qué pidió otra.

Política de cacheo (configurable): solo peticiones no-stream con
temperature <= `cache_max_temperature` (por defecto 0.2) y n == 1. Peticiones
"creativas" (temperatura alta) o en streaming no se cachean.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from typing import Any

from inferagate.settings import Settings
from inferagate.telemetry.metrics import CACHE_EVENTS, CACHE_SAVED_EUR

logger = logging.getLogger("inferagate.cache")

# Parámetros que NO cambian el contenido de la respuesta y por tanto se excluyen
# de la clave. Todo lo demás entra: con una lista de inclusión, cualquier
# parámetro no previsto (``max_completion_tokens``, ``logprobs``,
# ``modalities``/``audio``, ``reasoning_effort``, ``logit_bias``...) quedaba
# fuera y dos peticiones distintas compartían entrada; p. ej. una que pedía
# logprobs o salida de audio recibía la respuesta cacheada de otra sin ellos.
# Un parámetro desconocido ahora solo fragmenta la caché, nunca la confunde.
IGNORED_PARAMS = frozenset(
    {
        "model",  # la clave usa el modelo real del backend, no el alias
        "messages",  # entra normalizado aparte
        "stream",
        "stream_options",
        "user",
        "metadata",
        "store",
    }
)

_WS = re.compile(r"\s+")


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Se conserva role+content; el whitespace se colapsa solo para la clave."""
    normalizados = []
    for msg in messages:
        contenido = msg.get("content") or ""
        if isinstance(contenido, list):  # partes multimodales: solo texto
            contenido = " ".join(
                str(p.get("text", "")) for p in contenido if isinstance(p, dict)
            )
        normalizados.append(
            {"role": str(msg.get("role", "")), "content": _WS.sub(" ", str(contenido)).strip()}
        )
    return normalizados


def relevant_params(payload: dict[str, Any]) -> dict[str, Any]:
    """Parámetros que definen la clave, en orden determinista (``None`` = ausente)."""
    return {
        k: payload[k]
        for k in sorted(payload)
        if k not in IGNORED_PARAMS and payload[k] is not None
    }


def build_key(model_real: str, payload: dict[str, Any], scope: str | None = None) -> str:
    """Clave canónica sha256 para la petición contra un modelo real concreto.

    `scope` es el ámbito de la clave llamante (`AuthContext.cache_scope`). None
    es un ámbito anónimo, distinto del de cualquier clave, para llamadas sin
    autenticar; el gateway siempre pasa el de la clave porque /v1/* la exige.
    """
    material = {
        "scope": scope,
        "model": model_real,
        "messages": normalize_messages(payload.get("messages", [])),
        "params": relevant_params(payload),
    }
    canonico = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    # surrogatepass: un surrogate suelto en el prompt lanzaba aquí (un 500 antes de llamar
    # al backend); las claves del resto de textos no cambian.
    return "igcache:" + hashlib.sha256(canonico.encode("utf-8", "surrogatepass")).hexdigest()


def should_cache(payload: dict[str, Any], settings: Settings) -> bool:
    """Política de cacheo: determinista (T baja), no-stream, una sola respuesta."""
    # Both caches normalize text only; multimodal parts and tool metadata
    # must reach the provider instead of colliding with a different request.
    if any(not isinstance(message.get("content"), str)
           or set(message) - {"role", "content"}
           for message in payload.get("messages", [])):
        return False
    if not settings.cache_enabled:
        return False
    if payload.get("stream"):
        return False
    # ``null`` es «el valor por defecto» en la API de OpenAI. Un valor que no es
    # numérico (``"alta"``) lanzaba aquí un 500: no se cachea y el backend
    # responde lo que corresponda.
    temperatura = payload.get("temperature")
    n = payload.get("n")
    try:
        temperatura = 1.0 if temperatura is None else float(temperatura)
        n = 1 if n is None else int(n)
    except (TypeError, ValueError, OverflowError):
        return False
    if not temperatura <= settings.cache_max_temperature:  # también NaN
        return False
    return n == 1


def valid_entry(entry: Any) -> bool:
    """Validate persisted cache data before response and usage accounting."""
    if not isinstance(entry, dict) or not isinstance(entry.get("response"), dict):
        return False
    for field in ("tokens_in", "tokens_out"):
        value = entry.get(field, 0)
        if type(value) is not int or not 0 <= value <= 2**63 - 1:
            return False
    cost = entry.get("cost_eur", 0.0)
    try:
        return type(cost) in (int, float) and math.isfinite(cost) and cost >= 0
    except OverflowError:
        return False


class ExactCache:
    """Fachada async sobre Redis con degradación elegante si no está disponible.

    `redis_client` debe exponer get/set async (redis.asyncio o un doble en tests).
    """

    def __init__(self, redis_client, ttl_seconds: int = 3600) -> None:
        self._redis = redis_client
        self._ttl = ttl_seconds

    async def get(self, key: str) -> dict[str, Any] | None:
        if self._redis is None:
            return None
        try:
            crudo = await self._redis.get(key)
        except Exception as exc:  # Redis caído no debe tumbar el gateway
            logger.warning("caché exacta inaccesible", extra={"error": str(exc)})
            CACHE_EVENTS.labels(cache="exact", result="error").inc()
            return None
        if not crudo:
            CACHE_EVENTS.labels(cache="exact", result="miss").inc()
            return None
        try:
            entrada = json.loads(crudo)
            if not valid_entry(entrada):
                raise ValueError("Invalid cache response or usage fields")
        except (ValueError, TypeError) as exc:  # entrada corrupta → como si fuese miss
            logger.warning(
                "entrada de caché exacta corrupta, se descarta", extra={"error": str(exc)}
            )
            CACHE_EVENTS.labels(cache="exact", result="error").inc()
            return None
        CACHE_EVENTS.labels(cache="exact", result="hit").inc()
        return entrada

    async def set(self, key: str, entry: dict[str, Any]) -> None:
        if self._redis is None:
            return
        try:
            await self._redis.set(key, json.dumps(entry, ensure_ascii=False), ex=self._ttl)
        except Exception as exc:
            logger.warning("no se pudo escribir en caché exacta", extra={"error": str(exc)})
            CACHE_EVENTS.labels(cache="exact", result="error").inc()

    @staticmethod
    def record_savings(eur: float) -> None:
        """Acumula el ahorro estimado (coste que habría tenido la petición)."""
        if eur > 0:
            CACHE_SAVED_EUR.inc(eur)
