"""Pool de conexiones del gateway agotado: saturación propia, no fallo del backend.

El cliente httpx es uno para todos los backends (100 conexiones por defecto) y
cada stream ocupa una mientras dura. Con el pool lleno, la espera de conexión
vence con httpx.PoolTimeout, que es un TransportError: antes se reintentaba,
contaba como fallo en el breaker del backend (sano) y saltaba al siguiente, que
espera el mismo pool. Unas decenas de streams largos abrían así los breakers de
todos los backends.
"""

import httpx
import pytest
import respx
from httpx import Response

from inferagate.app import create_app
from inferagate.routing.breaker import BreakerPermit, BreakerState, CircuitBreaker
from tests.conftest import chat_response, crear_clave


@pytest.fixture
def clave(app):
    return crear_clave(app, name="pool")


def _headers(clave):
    return {"Authorization": f"Bearer {clave}"}


def _chat(**extra):
    return {"model": "fast", "messages": [{"role": "user", "content": "Hola"}], **extra}


async def test_pool_agotado_es_503_sin_reintentos_ni_fallback(app, client, clave):
    with respx.mock(assert_all_called=False) as mock:
        ruta_a = mock.post("http://backend-a.test/v1/chat/completions").mock(
            side_effect=httpx.PoolTimeout("sin conexiones libres")
        )
        ruta_b = mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(model="model-b"))
        )
        r = await client.post("/v1/chat/completions", json=_chat(), headers=_headers(clave))
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "gateway_overloaded"
    assert r.headers["retry-after"] == "1"
    assert ruta_a.call_count == 1  # retry_max_attempts=1: un TransportError se reintentaba
    assert not ruta_b.called  # usaría el mismo pool


async def test_pool_agotado_no_abre_el_breaker_del_backend(app, client, clave):
    umbral = app.state.gateway.settings.breaker_failure_threshold
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            side_effect=httpx.PoolTimeout("sin conexiones libres")
        )
        for _ in range(umbral + 2):
            r = await client.post("/v1/chat/completions", json=_chat(), headers=_headers(clave))
            assert r.status_code == 503
    assert app.state.gateway.breakers.get("backend-a").state is BreakerState.CLOSED


async def test_pool_agotado_en_streaming_y_embeddings(app, client, clave):
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            side_effect=httpx.PoolTimeout("sin conexiones libres")
        )
        mock.post("http://backend-emb.test/v1/embeddings").mock(
            side_effect=httpx.PoolTimeout("sin conexiones libres")
        )
        stream = await client.post(
            "/v1/chat/completions", json=_chat(stream=True), headers=_headers(clave)
        )
        emb = await client.post(
            "/v1/embeddings", json={"model": "embed", "input": "hola"}, headers=_headers(clave)
        )
    assert stream.status_code == emb.status_code == 503
    assert stream.json()["error"]["code"] == emb.json()["error"]["code"] == "gateway_overloaded"


def test_release_libera_la_sonda_sin_veredicto():
    reloj = [0.0]
    breaker = CircuitBreaker("b", failure_threshold=1, cooldown_seconds=10, clock=lambda: reloj[0])
    breaker.record_failure(breaker.allow_request())
    assert breaker.state is BreakerState.OPEN
    reloj[0] = 11.0
    sonda = breaker.allow_request()
    assert sonda is not None and sonda.is_probe
    assert breaker.allow_request() is None  # una sola sonda a la vez
    breaker.release(sonda)
    assert breaker.state is BreakerState.HALF_OPEN  # ni cierra ni reabre
    otra = breaker.allow_request()
    assert otra is not None and otra.is_probe  # la plaza quedó libre
    breaker.abandon(sonda)  # resuelta: abandon ya no cuenta fallo
    assert breaker.state is BreakerState.HALF_OPEN
    breaker.release(BreakerPermit("b"))  # permiso normal: inocuo


def test_el_pool_del_cliente_http_se_configura(test_settings, dummy_redis, monkeypatch):
    creados = []
    original = httpx.AsyncClient

    def espia(*args, **kwargs):
        creados.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", espia)
    ajustes = test_settings.model_copy(
        update={"http_max_connections": 250, "http_max_keepalive_connections": 40}
    )
    create_app(ajustes, redis_client=dummy_redis)
    limites = creados[-1]["limits"]
    assert (limites.max_connections, limites.max_keepalive_connections) == (250, 40)
