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


# Regla de teselas de OpenAI (detail high/auto).
TESELA_PX = 512
LADO_MAX_PX = 2048
LADO_CORTO_PX = 768
TOKENS_BASE = 85
TOKENS_POR_TESELA = 170

# Máximo demostrado de la regla, para imágenes de tamaño desconocido:
# - si tras ajustar a 2048² el lado corto es ≤ 768, no se reescala: largo ≤ 2048
#   (≤ 4 teselas) y corto ≤ 768 (≤ 2 teselas);
# - si es > 768, se reduce a 768 y el largo solo encoge (sigue ≤ 2048).
# En ambos casos ≤ 4 × 2 = 8 teselas, con igualdad en p. ej. 2048×768.
MAX_TOKENS_IMAGEN_HIGH = TOKENS_BASE + TOKENS_POR_TESELA * (
    math.ceil(LADO_MAX_PX / TESELA_PX) * math.ceil(LADO_CORTO_PX / TESELA_PX)
)


def image_tokens_high(ancho: int, alto: int) -> int:
    """Tokens de una imagen en detail high/auto según la regla de OpenAI.

    Se reduce para caber en 2048×2048 y, si el lado corto sigue midiendo más
    de 768 px, se reduce hasta 768. Ambos pasos solo reducen, como en los
    ejemplos documentados (512×512 = 1 tesela = 255 tokens): leerlo como una
    ampliación no tiene máximo (una imagen 8:1 daría 24 teselas y una más
    alargada, más) y no coincide con esos ejemplos. Cada tesela de 512 px
    cuesta 170, más 85 de base; nunca supera :data:`MAX_TOKENS_IMAGEN_HIGH`.
    """
    escala = min(1.0, LADO_MAX_PX / max(ancho, alto))
    ancho_f, alto_f = ancho * escala, alto * escala
    corto = min(ancho_f, alto_f)
    if corto > LADO_CORTO_PX:
        escala = LADO_CORTO_PX / corto
        ancho_f, alto_f = ancho_f * escala, alto_f * escala
    teselas = math.ceil(ancho_f / TESELA_PX - 1e-9) * math.ceil(alto_f / TESELA_PX - 1e-9)
    return TOKENS_BASE + TOKENS_POR_TESELA * max(1, teselas)
