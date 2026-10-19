"""Cuerpos que no son un objeto JSON, `messages` mal formados y cuerpos enormes.

Antes, un JSON válido que no era un objeto (``[]``, ``"hola"``) o unos
``messages`` que no eran una lista de objetos llegaban al gateway y acababan en
un 500 (``AttributeError``); y el cuerpo se leía entero sin límite de tamaño.
"""

from __future__ import annotations

import pytest
import respx
from httpx import Response

from tests.conftest import chat_response, crear_clave

RUTAS = ["/v1/chat/completions", "/v1/embeddings"]


def _cabeceras(clave: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {clave}", "content-type": "application/json"}


@pytest.mark.parametrize("ruta", RUTAS)
@pytest.mark.parametrize("cuerpo", ["[]", '"hola"', "42", "null"])
async def test_cuerpo_que_no_es_objeto_da_400(app, client, ruta, cuerpo):
    clave = crear_clave(app)
    with respx.mock(assert_all_called=False) as mock:
        backend = mock.post(url__regex=r".*").mock(return_value=Response(200, json={}))
        r = await client.post(ruta, content=cuerpo.encode(), headers=_cabeceras(clave))
    assert r.status_code == 400, r.text
    assert r.json()["error"]["code"] == "invalid_body"
    assert not backend.called


@pytest.mark.parametrize(
    "mensajes", ['"hola"', "[1]", '[{"role": "user", "content": "x"}, "y"]', "{}"]
)
async def test_messages_mal_formados_da_400(app, client, mensajes):
    clave = crear_clave(app)
    cuerpo = '{"model": "fast", "messages": ' + mensajes + "}"
    with respx.mock(assert_all_called=False) as mock:
        backend = mock.post(url__regex=r".*").mock(return_value=Response(200, json={}))
        r = await client.post(
            "/v1/chat/completions", content=cuerpo.encode(), headers=_cabeceras(clave)
        )
    assert r.status_code == 400, r.text
    assert r.json()["error"]["code"] == "invalid_messages"
    assert not backend.called


@pytest.mark.parametrize("ruta", RUTAS)
async def test_cuerpo_demasiado_grande_da_413_sin_llamar_al_backend(app, client, ruta, monkeypatch):
    monkeypatch.setattr(app.state.gateway.settings, "max_request_bytes", 2048)
    clave = crear_clave(app)
    cuerpo = '{"model": "fast", "messages": [{"role": "user", "content": "' + "x" * 4096 + '"}]}'
    with respx.mock(assert_all_called=False) as mock:
        backend = mock.post(url__regex=r".*").mock(return_value=Response(200, json={}))
        r = await client.post(ruta, content=cuerpo.encode(), headers=_cabeceras(clave))
    assert r.status_code == 413, r.text
    assert r.json()["error"]["code"] == "request_too_large"
    assert not backend.called


async def test_cuerpo_chunked_demasiado_grande_da_413(app, client, monkeypatch):
    monkeypatch.setattr(app.state.gateway.settings, "max_request_bytes", 2048)
    clave = crear_clave(app)

    async def trozos():
        yield b'{"model": "fast", "messages": [{"role": "user", "content": "'
        for _ in range(8):
            yield b"x" * 1024
        yield b'"}]}'

    r = await client.post("/v1/chat/completions", content=trozos(), headers=_cabeceras(clave))
    assert r.status_code == 413, r.text


async def test_cuerpo_bajo_el_limite_sigue_funcionando(app, client, monkeypatch):
    monkeypatch.setattr(app.state.gateway.settings, "max_request_bytes", 4096)
    clave = crear_clave(app)
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions",
            json={"model": "fast", "messages": [{"role": "user", "content": "hola"}]},
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200, r.text
