"""Un 401 del backend rechaza la credencial del gateway, no la del cliente.

Antes se reenviaba tal cual al cliente (como cualquier 4xx): el cliente veía
«API key inválida» con su clave de InferaGate correcta, el cuerpo podía llevar
parte de la clave del proveedor, el breaker contaba un éxito y el alias dejaba
de funcionar entero aunque el siguiente backend de la cadena estuviera sano.
"""

import pytest
import respx
from httpx import Response

from inferagate.routing.breaker import BreakerState
from tests.conftest import chat_response, crear_clave
from tests.test_streaming import SSE_CHUNKS

# Lo que responde OpenAI ante una clave revocada: repite parte de la clave.
CUERPO_401 = {
    "error": {
        "message": "Incorrect API key provided: sk-proj-****************abcd.",
        "type": "invalid_request_error",
        "code": "invalid_api_key",
    }
}


@pytest.fixture
def clave(app):
    return crear_clave(app, name="credenciales")


def _headers(clave):
    return {"Authorization": f"Bearer {clave}"}


def _chat(model="fast", **extra):
    return {"model": model, "messages": [{"role": "user", "content": "Hola"}], **extra}


async def test_401_del_backend_hace_fallback_sin_reintentos(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        ruta_a = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(401, json=CUERPO_401)
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(model="model-b"))
        )
        r = await client.post("/v1/chat/completions", json=_chat(), headers=_headers(clave))
    assert r.status_code == 200
    assert r.headers["x-inferagate-backend"] == "backend-b"
    # retry_max_attempts=1 en los tests: un 5xx se habría intentado dos veces
    assert ruta_a.call_count == 1


async def test_401_en_el_unico_backend_es_502_sin_el_cuerpo_del_proveedor(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-solo.test/v1/chat/completions").mock(
            return_value=Response(401, json=CUERPO_401)
        )
        r = await client.post("/v1/chat/completions", json=_chat("solo"), headers=_headers(clave))
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "all_backends_failed"
    assert "sk-" not in r.text and "abcd" not in r.text


async def test_401_del_backend_cuenta_como_fallo_en_su_breaker(app, client, clave):
    umbral = app.state.gateway.settings.breaker_failure_threshold
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-solo.test/v1/chat/completions").mock(
            return_value=Response(401, json=CUERPO_401)
        )
        for _ in range(umbral):
            r = await client.post(
                "/v1/chat/completions", json=_chat("solo"), headers=_headers(clave)
            )
            assert r.status_code == 502
        assert app.state.gateway.breakers.get("backend-solo").state is BreakerState.OPEN
        r = await client.post("/v1/chat/completions", json=_chat("solo"), headers=_headers(clave))
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "no_backend_available"
    assert ruta.call_count == umbral


async def test_401_en_streaming_hace_fallback(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(401, json=CUERPO_401)
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(
                200,
                content=SSE_CHUNKS.replace(b"model-a", b"model-b"),
                headers={"content-type": "text/event-stream"},
            )
        )
        r = await client.post(
            "/v1/chat/completions", json=_chat(stream=True), headers=_headers(clave)
        )
    assert r.status_code == 200
    assert r.headers["x-inferagate-backend"] == "backend-b"
    assert "sk-" not in r.text


async def test_401_en_embeddings_es_502_sin_el_cuerpo_del_proveedor(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-emb.test/v1/embeddings").mock(
            return_value=Response(401, json=CUERPO_401)
        )
        r = await client.post(
            "/v1/embeddings", json={"model": "embed", "input": "hola"}, headers=_headers(clave)
        )
    assert r.status_code == 502
    assert "sk-" not in r.text


async def test_los_demas_4xx_se_siguen_reenviando(app, client, clave):
    """403/404/422 pueden depender de la petición (moderación, modelo): sin cambios."""
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(403, json={"error": {"message": "flagged by moderation"}})
        )
        ruta_b = mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(model="model-b"))
        )
        r = await client.post("/v1/chat/completions", json=_chat(), headers=_headers(clave))
    assert r.status_code == 403
    assert not ruta_b.called
