"""Errores del streaming a nivel gateway: 4xx en el arranque, 502 y 503."""

from __future__ import annotations

import respx
from httpx import Response

from inferagate.routing.breaker import BreakerPermit
from tests.conftest import crear_clave


def _peticion() -> dict:
    return {"model": "fast", "messages": [{"role": "user", "content": "hola"}], "stream": True}


async def test_stream_4xx_during_setup_returns_json_error(app, client):
    clave = crear_clave(app, name="stream-4xx")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(404, json={"error": {"message": "modelo retirado"}})
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("application/json")  # JSON, no SSE
    assert r.json()["error"]["message"] == "modelo retirado"


async def test_stream_all_backends_fail_returns_502(app, client):
    clave = crear_clave(app, name="stream-502")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(500, text="a caída")
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(500, text="b caída")
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "all_backends_failed"


async def test_stream_all_breakers_open_returns_503(app, client):
    clave = crear_clave(app, name="stream-503")
    for nombre in ("backend-a", "backend-b"):
        breaker = app.state.gateway.breakers.get(nombre)
        for _ in range(3):  # umbral de la config de test: 3 fallos consecutivos
            breaker.record_failure(BreakerPermit(nombre))
    r = await client.post(
        "/v1/chat/completions", json=_peticion(),
        headers={"Authorization": f"Bearer {clave}"},
    )
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "no_backend_available"
