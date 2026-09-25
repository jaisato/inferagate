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

# Parámetros que afectan a la respuesta y por tanto forman parte de la clave.
RELEVANT_PARAMS = (
    "temperature",
    "top_p",
    "max_tokens",
    "n",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "response_format",
    "tools",
    "tool_choice",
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
    """Subconjunto ordenado y determinista de parámetros que definen la clave."""
    return {k: payload[k] for k in sorted(RELEVANT_PARAMS) if payload.get(k) is not None}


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
    return "igcache:" + hashlib.sha256(canonico.encode("utf-8")).hexdigest()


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
    if float(payload.get("temperature", 1.0)) > settings.cache_max_temperature:
        return False
    return int(payload.get("n", 1)) == 1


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
