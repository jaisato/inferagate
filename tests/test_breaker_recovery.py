"""Recuperación del breaker cuando la sonda no llega a emitir veredicto.

Antes, `_probe_in_flight` solo se liberaba en record_success/record_failure:
si la sonda moría con una excepción no capturada o su stream nunca se
iteraba, el backend quedaba rechazado hasta el reinicio. Ahora la sonda
caduca por tiempo y todo permiso que sale de su `try/finally` sin veredicto
se registra como fallo (`abandon`)."""

from __future__ import annotations

import pytest
import respx
from httpx import Response

from inferagate.api.streaming import GuardedStreamResponse
from inferagate.auth.middleware import AuthContext
from inferagate.routing.breaker import BreakerPermit, BreakerRegistry, BreakerState, CircuitBreaker
from tests.conftest import chat_response, crear_clave
from tests.test_breaker import RelojFalso
from tests.test_streaming import SSE_CHUNKS


def _breaker(
    umbral: int = 1, cooldown: float = 10.0, probe_timeout: float | None = 5.0
) -> tuple[CircuitBreaker, RelojFalso]:
    reloj = RelojFalso()
    return (
        CircuitBreaker(
            "bk-rec",
            failure_threshold=umbral,
            cooldown_seconds=cooldown,
            probe_timeout_seconds=probe_timeout,
            clock=reloj,
        ),
        reloj,
    )


def _half_open(br: CircuitBreaker, reloj: RelojFalso) -> None:
    br.record_failure(BreakerPermit(br.name))
    reloj.avanzar(br.cooldown_seconds + 0.1)
    assert br.state is BreakerState.HALF_OPEN


# ------------------------------------------------------------- unidad: caducidad


def test_probe_expires_and_breaker_reopens():
    br, reloj = _breaker(probe_timeout=5.0)
    _half_open(br, reloj)
    sonda = br.allow_request()
    assert sonda is not None and sonda.is_probe

    reloj.avanzar(4.9)
    assert br.allow_request() is None  # la sonda sigue en vuelo
    assert br.state is BreakerState.HALF_OPEN
    reloj.avanzar(0.2)
    assert br.state is BreakerState.OPEN  # sonda caducada: cuenta como fallo

    br.record_success(sonda)  # veredicto tardío de la sonda caducada: se ignora
    assert br.state is BreakerState.OPEN

    reloj.avanzar(10.1)  # nuevo cooldown → nueva sonda
    nueva = br.allow_request()
    assert nueva is not None and nueva.is_probe and nueva.probe_id != sonda.probe_id
    br.record_success(nueva)
    assert br.state is BreakerState.CLOSED


def test_expired_probe_cannot_reopen_the_next_recovery():
    br, reloj = _breaker(probe_timeout=5.0)
    _half_open(br, reloj)
    vieja = br.allow_request()
    assert vieja is not None
    reloj.avanzar(5.1)  # caduca → open
    reloj.avanzar(10.1)  # → half-open otra vez
    nueva = br.allow_request()
    assert nueva is not None and nueva.is_probe
    br.record_failure(vieja)  # fallo tardío de la sonda caducada: rezagado
    assert br.state is BreakerState.HALF_OPEN
    br.record_success(nueva)
    assert br.state is BreakerState.CLOSED


def test_probe_without_timeout_never_expires():
    br, reloj = _breaker(probe_timeout=None)
    _half_open(br, reloj)
    sonda = br.allow_request()
    assert sonda is not None
    reloj.avanzar(10_000)
    assert br.state is BreakerState.HALF_OPEN
    br.record_success(sonda)
    assert br.state is BreakerState.CLOSED


def test_allow_request_after_expiry_respects_the_new_cooldown():
    br, reloj = _breaker(cooldown=10.0, probe_timeout=5.0)
    _half_open(br, reloj)
    assert br.allow_request() is not None
    reloj.avanzar(5.1)
    assert br.allow_request() is None  # reabierto: cooldown desde la caducidad
    reloj.avanzar(9.8)
    assert br.allow_request() is None
    reloj.avanzar(0.3)
    assert br.allow_request() is not None


# -------------------------------------------------------------- unidad: abandon


def test_abandon_unresolved_probe_reopens_breaker():
    br, reloj = _breaker()
    _half_open(br, reloj)
    sonda = br.allow_request()
    assert sonda is not None and not sonda.resolved
    br.abandon(sonda)  # salió del try/finally sin success/failure
    assert sonda.resolved
    assert br.state is BreakerState.OPEN
    reloj.avanzar(10.1)
    assert br.allow_request() is not None  # la plaza de sonda quedó libre


def test_abandon_is_noop_after_a_verdict():
    br, reloj = _breaker()
    _half_open(br, reloj)
    sonda = br.allow_request()
    assert sonda is not None
    br.record_success(sonda)
    assert br.state is BreakerState.CLOSED
    br.abandon(sonda)  # el finally llega tras el veredicto: no cambia nada
    assert br.state is BreakerState.CLOSED


def test_abandon_counts_as_failure_when_closed():
    br, _ = _breaker(umbral=2)
    permiso = br.allow_request()
    assert permiso is not None
    br.abandon(permiso)
    assert br.state is BreakerState.CLOSED  # 1 de 2
    otro = br.allow_request()
    assert otro is not None
    br.abandon(otro)
    assert br.state is BreakerState.OPEN


# ---------------------------------------------------------- integración gateway


def _registro_half_open(app, backend: str = "backend-a") -> tuple[BreakerRegistry, RelojFalso]:
    """Sustituye el registro del gateway por uno con reloj falso y el breaker
    del backend en half-open (sonda disponible)."""
    reloj = RelojFalso()
    registro = BreakerRegistry(
        failure_threshold=1, cooldown_seconds=10.0, probe_timeout_seconds=5.0, clock=reloj
    )
    gw = app.state.gateway
    gw.breakers = gw.executor.breakers = registro
    br = registro.get(backend)
    br.record_failure(BreakerPermit(backend))
    reloj.avanzar(10.1)
    assert br.state is BreakerState.HALF_OPEN
    return registro, reloj


def _peticion(**extra) -> dict:
    base = {"model": "fast", "messages": [{"role": "user", "content": "hola"}]}
    base.update(extra)
    return base


async def test_probe_dying_with_uncaught_exception_does_not_wedge_breaker(app, client):
    clave = crear_clave(app, name="sonda-excepcion")
    registro, reloj = _registro_half_open(app)
    br = registro.get("backend-a")

    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            side_effect=RuntimeError("bug inesperado en el camino de la sonda")
        )
        with pytest.raises(RuntimeError):
            await client.post(
                "/v1/chat/completions", json=_peticion(),
                headers={"Authorization": f"Bearer {clave}"},
            )

    # La sonda no quedó "en vuelo" para siempre: el fallo reabrió el breaker…
    assert br.state is BreakerState.OPEN
    # …y tras el cooldown vuelve a haber sonda disponible.
    reloj.avanzar(10.1)
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    assert r.headers["x-inferagate-backend"] == "backend-a"
    assert br.state is BreakerState.CLOSED


async def test_stream_probe_never_iterated_releases_probe_slot(app):
    """Si el cliente se va antes de que Starlette itere el SSE, el `finally`
    del generador nunca corre; el cierre garantizado abandona el permiso."""
    registro, reloj = _registro_half_open(app)
    br = registro.get("backend-a")
    auth = AuthContext(key_id=1, name="k", pii_mode="off", injection_mode="log",
                       budget_ratio=0.0, budget_eur=1.0)

    async def receive():
        return {"type": "http.disconnect"}

    async def send_roto(message):
        raise ConnectionError("cliente desconectado")

    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=SSE_CHUNKS, headers={"content-type": "text/event-stream"}
            )
        )
        respuesta = await app.state.gateway.chat(_peticion(stream=True), auth)
        assert isinstance(respuesta, GuardedStreamResponse)
        assert br.state is BreakerState.HALF_OPEN  # sonda en vuelo, sin veredicto
        with pytest.raises(ConnectionError):  # scope ASGI mínimo: sse-starlette lee `method`
            await respuesta({"type": "http", "method": "POST"}, receive, send_roto)

    assert br.state is BreakerState.OPEN  # permiso abandonado → fallo → plaza libre
    assert app.state.budget.in_flight(1) == 0.0  # y la reserva liberada
    reloj.avanzar(10.1)
    assert br.allow_request() is not None


async def test_stream_probe_success_closes_breaker_end_to_end(app, client):
    clave = crear_clave(app, name="sonda-stream")
    registro, _ = _registro_half_open(app)
    br = registro.get("backend-a")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=SSE_CHUNKS, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(stream=True),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    assert br.state is BreakerState.CLOSED


async def test_probe_hung_past_timeout_lets_traffic_recover(app, client):
    """Una sonda colgada (sin veredicto) deja de bloquear al backend al caducar."""
    clave = crear_clave(app, name="sonda-colgada")
    registro, reloj = _registro_half_open(app)
    br = registro.get("backend-a")
    colgada = br.allow_request()  # simula la sonda que nunca vuelve
    assert colgada is not None and colgada.is_probe

    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(model="model-b"))
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.headers["x-inferagate-backend"] == "backend-b"  # a: sonda ocupada

    reloj.avanzar(5.1)  # caduca la sonda → open; luego cooldown → nueva sonda
    reloj.avanzar(10.1)
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.headers["x-inferagate-backend"] == "backend-a"
    assert br.state is BreakerState.CLOSED
