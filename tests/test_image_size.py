"""Dimensiones de imagen desde la cabecera de una data: URI y tokens por teselas."""

import base64
import struct

import pytest

from inferagate.api.image_size import data_uri_dimensions, image_tokens_high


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
        (4096, 1024, 2125),  # 2048×512 → 3072×768: 6 × 2 teselas
        (1024, 1024, 765),  # 768×768: 2 × 2
        (2048, 768, 1445),  # 2048×768: 4 × 2
        (100, 100, 765),  # se amplía a 768×768 (lectura conservadora)
    ],
)
def test_tokens_por_teselas(ancho, alto, tokens):
    assert image_tokens_high(ancho, alto) == tokens
