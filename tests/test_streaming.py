"""Passthrough SSE en streaming: chunks fieles, [DONE] y fallback temprano."""

import json

import pytest
import respx
from httpx import Response

from inferagate.db import Usage
from tests.conftest import crear_clave

SSE_CHUNKS = (
    b'data: {"id":"c1","object":"chat.completion.chunk","model":"model-a",'
    b'"choices":[{"index":0,"delta":{"role":"assistant","content":"Hola"}}]}\n\n'
    b'data: {"id":"c1","object":"chat.completion.chunk","model":"model-a",'
    b'"choices":[{"index":0,"delta":{"content":" mundo"}}]}\n\n'
    b'data: {"id":"c1","object":"chat.completion.chunk","model":"model-a",'
    b'"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
    b'"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9}}\n\n'
    b"data: [DONE]\n\n"
)


@pytest.fixture
def clave(app):
    return crear_clave(app, name="stream")


def _peticion(**extra):
    base = {
        "model": "fast",
        "messages": [{"role": "user", "content": "Saluda"}],
        "stream": True,
    }
    base.update(extra)
    return base


def _datos_sse(texto: str) -> list[str]:
    return [
        linea[5:].strip()
        for linea in texto.splitlines()
        if linea.startswith("data:")
    ]


async def test_streaming_passthrough_fiel(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=SSE_CHUNKS, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    datos = _datos_sse(r.text)
    assert datos[-1] == "[DONE]"
    contenidos = []
    for d in datos[:-1]:
        chunk = json.loads(d)
        for eleccion in chunk.get("choices", []):
            c = (eleccion.get("delta") or {}).get("content")
            if c:
                contenidos.append(c)
    assert "".join(contenidos) == "Hola mundo"


async def test_streaming_registra_usage_del_ultimo_chunk(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=SSE_CHUNKS, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila is not None
    assert fila.tokens_in == 7
    assert fila.tokens_out == 2
    assert fila.backend == "backend-a"


async def test_streaming_fallback_si_primer_backend_cae(app, client, clave):
    cuerpo_b = SSE_CHUNKS.replace(b"model-a", b"model-b")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(500, text="down")
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=cuerpo_b, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    assert r.headers["x-inferagate-backend"] == "backend-b"
    assert _datos_sse(r.text)[-1] == "[DONE]"


async def test_streaming_con_usage_nulo_estima_en_vez_de_romper(app, client, clave):
    """`"usage": {"prompt_tokens": null}` hacía un int(None) en el `finally`."""
    chunks = SSE_CHUNKS.replace(
        b'"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9}',
        b'"usage":{"prompt_tokens":null,"completion_tokens":null}',
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, content=chunks, headers={"content-type": "text/event-stream"})
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila is not None
    assert fila.tokens_in > 0 and fila.tokens_out > 0
