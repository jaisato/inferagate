"""Detección y enmascarado de PII con expresiones regulares.

Cobertura: emails, teléfonos españoles, DNI/NIE (con validación de la letra de
control módulo 23 para reducir falsos positivos) e IBAN español (con checksum
mod-97). Modos por API key: off (no hacer nada) | mask (sustituir por
marcadores) | block (rechazar).

Se procesa tanto el contenido `str` como el multimodal (lista de partes): las
partes de texto se enmascaran y el resto (imágenes, etc.) pasa intacto.

El orden de aplicación importa: IBAN → email → DNI/NIE → teléfono, para que las
secuencias de dígitos de un IBAN ya enmascarado no disparen la regla de
teléfono.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from inferagate.guardrails import GuardrailBlocked
from inferagate.telemetry.metrics import GUARDRAIL_EVENTS

LETRAS_NIF = "TRWAGMYFPDXBNJZSQVHLCKE"

RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# IBAN español: ES + 2 dígitos de control + 20 dígitos, con separadores
# espacio/guion en cualquier agrupación; la validez la decide el mod-97.
RE_IBAN = re.compile(r"\bES\d{2}(?:[ -]{0,2}\d){20}\b")
# DNI: 8 dígitos + letra de control. NIE: X/Y/Z + 7 dígitos + letra.
# Separadores tolerantes ("12345678  Z", "12345678 - Z"); el módulo 23 filtra.
RE_DNI = re.compile(r"(?<![A-Za-z0-9])(\d{8})[ -]{0,3}([A-HJ-NP-TV-Za-hj-np-tv-z])(?![A-Za-z0-9])")
RE_NIE = re.compile(
    r"(?<![A-Za-z0-9])([XYZxyz])[ -]{0,3}(\d{7})[ -]{0,3}([A-Za-z])(?![A-Za-z0-9])"
)
# Teléfono ES: opcional +34/0034, 9 dígitos empezando por 6/7/8/9,
# con separadores espacio/punto/guion opcionales.
# Exactamente 9 dígitos (primer dígito 6-9), cada uno con separador opcional:
# cubre 612345678, 612 34 56 78, 612-345-678, +34 912 345 678, etc.
RE_TELEFONO = re.compile(r"(?<![\d\w])(?:(?:\+34|0034)[ .-]?)?[6789](?:[ .-]?\d){8}(?![\d\w])")


def letra_nif(numero: int) -> str:
    """Letra de control oficial (módulo 23) para DNI/NIE."""
    return LETRAS_NIF[numero % 23]


def dni_valido(numero: str, letra: str) -> bool:
    return letra_nif(int(numero)) == letra.upper()


def nie_valido(prefijo: str, numero: str, letra: str) -> bool:
    equivalencia = {"X": "0", "Y": "1", "Z": "2"}
    completo = equivalencia[prefijo.upper()] + numero
    return letra_nif(int(completo)) == letra.upper()


def iban_valido(iban: str) -> bool:
    """Checksum mod-97 (ISO 13616) sobre el IBAN sin separadores."""
    limpio = re.sub(r"[ -]", "", iban).upper()
    reordenado = limpio[4:] + limpio[:4]
    digitos = "".join(str(int(c, 36)) for c in reordenado)  # letras → 10..35
    return int(digitos) % 97 == 1


@dataclass
class PIIResult:
    """Resultado del análisis: texto enmascarado y conteo por categoría."""

    text: str
    findings: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.findings.values())


def _contar(resultado: PIIResult, categoria: str, n: int) -> None:
    if n:
        resultado.findings[categoria] = resultado.findings.get(categoria, 0) + n


def mask_text(texto: str) -> PIIResult:
    """Enmascara toda la PII detectada y devuelve los hallazgos por categoría."""
    resultado = PIIResult(text=texto)

    def _sub_iban(m: re.Match) -> str:
        if iban_valido(m.group(0)):
            _contar(resultado, "iban", 1)
            return "[IBAN]"
        return m.group(0)

    resultado.text = RE_IBAN.sub(_sub_iban, resultado.text)

    resultado.text, n = RE_EMAIL.subn("[EMAIL]", resultado.text)
    _contar(resultado, "email", n)

    def _sub_nie(m: re.Match) -> str:
        if nie_valido(m.group(1), m.group(2), m.group(3)):
            _contar(resultado, "nie", 1)
            return "[NIE]"
        return m.group(0)

    resultado.text = RE_NIE.sub(_sub_nie, resultado.text)

    def _sub_dni(m: re.Match) -> str:
        if dni_valido(m.group(1), m.group(2)):
            _contar(resultado, "dni", 1)
            return "[DNI]"
        return m.group(0)

    resultado.text = RE_DNI.sub(_sub_dni, resultado.text)

    resultado.text, n = RE_TELEFONO.subn("[TELEFONO]", resultado.text)
    _contar(resultado, "telefono", n)

    return resultado


def _mask_content(contenido: Any) -> tuple[Any, int]:
    """Enmascara contenido textual: str directo o partes de texto multimodales.

    Las partes que no son texto (imágenes, audio…) pasan intactas.
    """
    if isinstance(contenido, str):
        res = mask_text(contenido)
        return (res.text if res.total else contenido), res.total
    if isinstance(contenido, list):
        total = 0
        partes: list[Any] = []
        for parte in contenido:
            if isinstance(parte, str):
                res = mask_text(parte)
                total += res.total
                partes.append(res.text if res.total else parte)
            elif isinstance(parte, dict) and isinstance(parte.get("text"), str):
                res = mask_text(parte["text"])
                total += res.total
                partes.append({**parte, "text": res.text} if res.total else parte)
            else:
                partes.append(parte)
        return (partes if total else contenido), total
    return contenido, 0


def apply_pii(messages: list[dict[str, Any]], mode: str) -> tuple[list[dict[str, Any]], int]:
    """Aplica la política PII a los mensajes entrantes.

    - off   → sin cambios.
    - mask  → contenido enmascarado antes de llegar al backend.
    - block → GuardrailBlocked si hay cualquier hallazgo.

    Devuelve (mensajes resultantes, nº de hallazgos).
    """
    if mode == "off":
        return messages, 0

    total = 0
    salida: list[dict[str, Any]] = []
    for msg in messages:
        contenido, hallazgos = _mask_content(msg.get("content"))
        total += hallazgos
        salida.append({**msg, "content": contenido} if hallazgos else msg)

    if total == 0:
        return messages, 0

    if mode == "block":
        GUARDRAIL_EVENTS.labels(guardrail="pii", action="block").inc()
        raise GuardrailBlocked(
            "pii", f"la petición contiene {total} dato(s) personales y la clave exige bloqueo"
        )

    GUARDRAIL_EVENTS.labels(guardrail="pii", action="mask").inc()
    return salida, total


# TODO(jairo): moderación de contenido con Llama-Guard-3-1B (CPU, grupo `guard`,
# import lazy de transformers/torch) como tercera capa tras PII e injection.
