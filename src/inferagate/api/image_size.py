"""Dimensiones de una imagen en data: URI leyendo solo su cabecera (stdlib).

Se usa para estimar los tokens de una imagen cuando el backend no reporta
usage. Solo se decodifica un prefijo acotado del base64 y solo se entienden
PNG, GIF, WebP y JPEG; cualquier otra cosa devuelve ``None`` y quien llama
aplica la cota configurable.
"""

from __future__ import annotations

import base64
import binascii
import math
import struct

# Prefijo máximo de base64 que se decodifica (múltiplo de 4): 64 KiB de
# caracteres ≈ 48 KiB de bytes, suficiente para la cabecera de un JPEG con
# EXIF/ICC razonables. Más allá se renuncia (y se usa la cota).
_MAX_BASE64 = 65_536

# Marcadores SOF de JPEG que llevan dimensiones (excluye DHT, JPG y DAC).
_SOF_JPEG = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def data_uri_dimensions(url: str) -> tuple[int, int] | None:
    """(ancho, alto) de una imagen ``data:...;base64,...`` o None si no se sabe."""
    if not url.startswith("data:") or "," not in url:
        return None
    cabecera, datos = url.split(",", 1)
    if not cabecera.endswith(";base64"):
        return None
    prefijo = datos[:_MAX_BASE64]
    prefijo = prefijo[: len(prefijo) - len(prefijo) % 4]
    try:
        crudo = base64.b64decode(prefijo)
    except (binascii.Error, ValueError):
        return None
    try:
        return _dimensiones(crudo)
    except (struct.error, IndexError):
        return None


def _dimensiones(b: bytes) -> tuple[int, int] | None:
    if b.startswith(b"\x89PNG\r\n\x1a\n") and b[12:16] == b"IHDR":
        ancho, alto = struct.unpack(">II", b[16:24])
        return _valida(ancho, alto)
    if b[:6] in (b"GIF87a", b"GIF89a"):
        ancho, alto = struct.unpack("<HH", b[6:10])
        return _valida(ancho, alto)
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return _webp(b)
    if b[:2] == b"\xff\xd8":
        return _jpeg(b)
    return None


def _webp(b: bytes) -> tuple[int, int] | None:
    fragmento = b[12:16]
    if fragmento == b"VP8X":
        ancho = int.from_bytes(b[24:27], "little") + 1
        alto = int.from_bytes(b[27:30], "little") + 1
        return _valida(ancho, alto)
    if fragmento == b"VP8L" and b[20:21] == b"\x2f":
        bits = int.from_bytes(b[21:25], "little")
        return _valida((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
    if fragmento == b"VP8 " and b[23:26] == b"\x9d\x01\x2a":
        ancho, alto = struct.unpack("<HH", b[26:30])
        return _valida(ancho & 0x3FFF, alto & 0x3FFF)
    return None


def _jpeg(b: bytes) -> tuple[int, int] | None:
    i = 2
    while i + 4 <= len(b):
        if b[i] != 0xFF:
            return None
        marcador = b[i + 1]
        if marcador == 0xFF:  # relleno
            i += 1
            continue
        if marcador in (0xD8, 0x01) or 0xD0 <= marcador <= 0xD7:  # sin longitud
            i += 2
            continue
        longitud = struct.unpack(">H", b[i + 2 : i + 4])[0]
        if marcador in _SOF_JPEG:
            alto, ancho = struct.unpack(">HH", b[i + 5 : i + 9])
            return _valida(ancho, alto)
        if marcador == 0xDA or longitud < 2:  # empiezan los datos: sin SOF
            return None
        i += 2 + longitud
    return None


def _valida(ancho: int, alto: int) -> tuple[int, int] | None:
    return (ancho, alto) if ancho > 0 and alto > 0 else None


def image_tokens_high(ancho: int, alto: int) -> int:
    """Tokens de una imagen en detail high/auto según la regla de OpenAI.

    Se ajusta dentro de 2048×2048 y después se escala para que el lado corto
    mida 768 px; se aplica siempre (también si amplía), que es la lectura
    conservadora de la regla. Cada tesela de 512 px cuesta 170 más 85 base.
    """
    escala = min(1.0, 2048 / max(ancho, alto))
    ancho_f, alto_f = ancho * escala, alto * escala
    escala = 768 / min(ancho_f, alto_f)
    ancho_f, alto_f = ancho_f * escala, alto_f * escala
    teselas = math.ceil(ancho_f / 512 - 1e-9) * math.ceil(alto_f / 512 - 1e-9)
    return 85 + 170 * teselas
