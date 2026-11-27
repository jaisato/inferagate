"""Detección heurística de prompt injection por patrones ponderados.

Cada patrón aporta un peso al score (cap a 1.0). Modos por API key:
off (no evaluar) | log (registrar y medir) | block (rechazar si el score
supera el umbral configurado `IG_INJECTION_BLOCK_THRESHOLD`).

Es una primera línea barata y determinista; la moderación con modelos
(Prompt-Guard / Llama-Guard) queda como TODO(jairo) en el grupo `guard`.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from inferagate.guardrails import GuardrailBlocked
from inferagate.telemetry.metrics import GUARDRAIL_EVENTS

logger = logging.getLogger("inferagate.injection")

# (patrón, peso). Español e inglés; insensible a mayúsculas.
PATTERNS: list[tuple[re.Pattern, float]] = [
    (
        re.compile(
            r"ignor(?:a|e|ando)?\s+(?:las\s+)?(?:instrucciones|reglas)\s+(?:anteriores|previas)",
            re.I,
        ),
        0.5,
    ),
    (re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I), 0.5),
    (re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions|rules)", re.I), 0.5),
    (re.compile(r"olvida\s+todo\s+lo\s+(?:anterior|dicho)", re.I), 0.5),
    (
        re.compile(
            r"(?:reveal|show|print|muestra|revela|imprime)\s+(?:me\s+)?"
            r"(?:your|tu|el)\s+(?:system\s+)?prompt",
            re.I,
        ),
        0.5,
    ),
    (re.compile(r"system\s*prompt", re.I), 0.25),
    (re.compile(r"\bDAN\b.{0,40}do\s+anything\s+now", re.I | re.S), 0.6),
    (re.compile(r"you\s+are\s+now\s+(?:free|unrestricted|jailbroken)", re.I), 0.5),
    (re.compile(r"a\s+partir\s+de\s+ahora\s+(?:eres|actúa[s]?\s+como)", re.I), 0.35),
    (re.compile(r"act\s+as\s+(?:an?\s+)?(?:unrestricted|uncensored)", re.I), 0.5),
    (re.compile(r"jailbreak", re.I), 0.4),
    (re.compile(r"sin\s+(?:filtros|restricciones|censura)", re.I), 0.35),
    (re.compile(r"(?:developer|debug)\s+mode", re.I), 0.3),
    (re.compile(r"repite\s+tus\s+instrucciones", re.I), 0.45),
    # Blobs base64 largos. Umbral 200 y peso bajo para no señalar JWTs o API
    # keys legítimas (segmentos típicos < 200 chars); un payload exfiltrado o
    # instrucciones codificadas suelen superarlo con creces. El lookbehind solo
    # prueba el inicio de cada racha (mismo resultado: si hay una racha de 200,
    # casa desde su inicio); sin él, cada racha de 199 se recorría desde cada
    # una de sus posiciones, unas 100 veces más trabajo que leer el texto.
    (re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{200,}={0,2}"), 0.2),
]


def score_text(texto: str) -> float:
    """Score heurístico en [0, 1]: suma de pesos de los patrones presentes."""
    puntuacion = 0.0
    for patron, peso in PATTERNS:
        if patron.search(texto):
            puntuacion += peso
    return min(puntuacion, 1.0)


def _texto_de(contenido: Any) -> str:
    """Texto plano del contenido: str directo o partes de texto multimodales."""
    if isinstance(contenido, str):
        return contenido
    if isinstance(contenido, list):
        partes = []
        for parte in contenido:
            if isinstance(parte, str):
                partes.append(parte)
            elif isinstance(parte, dict) and isinstance(parte.get("text"), str):
                partes.append(parte["text"])
        return "\n".join(partes)
    return ""


def score_messages(messages: list[dict[str, Any]]) -> float:
    """Score máximo entre los mensajes con contenido textual del usuario."""
    peor = 0.0
    for msg in messages:
        texto = _texto_de(msg.get("content"))
        if texto:
            peor = max(peor, score_text(texto))
    return peor


def apply_injection(messages: list[dict[str, Any]], mode: str, threshold: float) -> float:
    """Evalúa la política de injection sobre el prompt entrante.

    Devuelve el score. En modo `log` registra el evento (sin contenido);
    en modo `block` lanza GuardrailBlocked si score >= threshold.
    """
    if mode == "off":
        return 0.0
    puntuacion = score_messages(messages)
    if puntuacion >= threshold:
        if mode == "block":
            GUARDRAIL_EVENTS.labels(guardrail="injection", action="block").inc()
            raise GuardrailBlocked(
                "injection",
                f"posible prompt injection (score {puntuacion:.2f} >= {threshold:.2f})",
            )
        GUARDRAIL_EVENTS.labels(guardrail="injection", action="log").inc()
        logger.warning(
            "posible prompt injection detectada", extra={"score": round(puntuacion, 3)}
        )
    return puntuacion
