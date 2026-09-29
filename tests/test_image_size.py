"""Dimensiones de imagen desde la cabecera de una data: URI y tokens por teselas."""

import base64
import struct

import pytest

from inferagate.api.image_size import (
    MAX_TOKENS_IMAGEN_HIGH,
    data_uri_dimensions,
    image_tokens_high,
)


def _uri(crudo: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(crudo + b"\x00" * 64).decode()


def _png(ancho: int, alto: int) -> bytes:
    return (
        b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", ancho, alto)
    )


def _jpeg(ancho: int, alto: int) -> bytes:
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9
    sof = b"\xff\xc0" + struct.pack(">HBHH", 17, 8, alto, ancho) + b"\x00" * 10
    return b"\xff\xd8" + app0 + sof


def _webp_vp8x(ancho: int, alto: int) -> bytes:
    cuerpo = b"WEBPVP8X" + struct.pack("<I", 10) + b"\x00" * 4
    cuerpo += (ancho - 1).to_bytes(3, "little") + (alto - 1).to_bytes(3, "little")
    return b"RIFF" + struct.pack("<I", len(cuerpo)) + cuerpo


def _webp_vp8l(ancho: int, alto: int) -> bytes:
    bits = (ancho - 1) | ((alto - 1) << 14)
    cuerpo = b"WEBPVP8L" + struct.pack("<I", 5) + b"\x2f" + struct.pack("<I", bits)
    return b"RIFF" + struct.pack("<I", len(cuerpo)) + cuerpo


def _webp_vp8(ancho: int, alto: int) -> bytes:
    cuerpo = b"WEBPVP8 " + struct.pack("<I", 10) + b"\x00" * 3 + b"\x9d\x01\x2a"
    cuerpo += struct.pack("<HH", ancho, alto)
    return b"RIFF" + struct.pack("<I", len(cuerpo)) + cuerpo


@pytest.mark.parametrize(
    "crudo",
    [
        _png(4096, 1024),
        b"GIF89a" + struct.pack("<HH", 4096, 1024),
        _jpeg(4096, 1024),
        _webp_vp8x(4096, 1024),
        _webp_vp8l(4096, 1024),
        _webp_vp8(4096, 1024),
    ],
    ids=["png", "gif", "jpeg", "webp-vp8x", "webp-vp8l", "webp-vp8"],
)
def test_lee_dimensiones_de_la_cabecera(crudo):
    assert data_uri_dimensions(_uri(crudo)) == (4096, 1024)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/a.png",
        "data:image/png,sin-base64",
        _uri(b"no es una imagen"),
        "data:image/png;base64,@@@@",
        _uri(b"\xff\xd8\xff\xda\x00\x02"),  # JPEG sin SOF
    ],
)
def test_sin_dimensiones_devuelve_none(url):
    assert data_uri_dimensions(url) is None


@pytest.mark.parametrize(
    ("ancho", "alto", "tokens"),
    [
        (4096, 1024, 765),  # 2048×512: lado corto < 768, no se amplía → 4 × 1
        (4096, 512, 765),  # 8:1 → 2048×256 → 4 × 1 (no 24 teselas)
        (1024, 1024, 765),  # 768×768: 2 × 2
        (2048, 768, 1445),  # 4 × 2: el máximo
        (4096, 8192, 1105),  # ejemplo documentado: 768×1536 → 2 × 3
        (512, 512, 255),  # ejemplo documentado: 1 tesela, sin ampliar
        (100, 100, 255),
    ],
)
def test_tokens_por_teselas(ancho, alto, tokens):
    assert image_tokens_high(ancho, alto) == tokens


def test_ninguna_proporcion_supera_el_maximo_demostrado():
    """Barrido de tamaños y proporciones extremas (hasta 1:100000): la regla nunca
    supera MAX_TOKENS_IMAGEN_HIGH (8 teselas = 1445), que sí se alcanza."""
    assert MAX_TOKENS_IMAGEN_HIGH == 85 + 170 * 8 == 1445
    lados = [1, 2, 3, 100, 511, 512, 513, 767, 768, 769, 1000, 1024, 1025, 1536,
             1537, 2047, 2048, 2049, 3000, 4096, 5000, 8192, 20_000, 100_000]
    vistos = {image_tokens_high(a, b) for a in lados for b in lados}
    assert max(vistos) == MAX_TOKENS_IMAGEN_HIGH
    for proporcion in (2, 3, 4, 8, 16, 100, 1000):
        for corto in (1, 64, 256, 512, 768, 1024, 2048):
            assert image_tokens_high(corto * proporcion, corto) <= MAX_TOKENS_IMAGEN_HIGH
            assert image_tokens_high(corto, corto * proporcion) <= MAX_TOKENS_IMAGEN_HIGH
