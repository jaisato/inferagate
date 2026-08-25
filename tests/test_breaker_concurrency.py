"""Concurrencia del circuit breaker: éxitos rezagados, sonda única y gauge.

Un éxito de una petición que arrancó antes de abrirse el breaker no debe
cerrarlo: la recuperación pasa siempre por la sonda de half-open.
"""

from __future__ import annotations

from prometheus_client import REGISTRY

from inferagate.routing.breaker import BreakerState, CircuitBreaker
from tests.test_breaker import RelojFalso


def _breaker(
    nombre: str = "bk-conc", umbral: int = 1, cooldown: float = 10.0
) -> tuple[CircuitBreaker, RelojFalso]:
    reloj = RelojFalso()
    return (
        CircuitBreaker(nombre, failure_threshold=umbral, cooldown_seconds=cooldown, clock=reloj),
        reloj,
    )


def test_late_success_while_open_does_not_close_breaker():
    br, _ = _breaker()
    br.record_failure()  # abre
    assert br.state is BreakerState.OPEN
    br.record_success()  # petición rezagada que arrancó antes de abrir
    assert br.state is BreakerState.OPEN
    assert not br.allow_request()


def test_half_open_allows_single_probe_only():
    br, reloj = _breaker()
    br.record_failure()
    reloj.avanzar(10.1)
    assert br.state is BreakerState.HALF_OPEN
    br.record_success()  # rezagado: sin sonda en vuelo no cierra
    assert br.state is BreakerState.HALF_OPEN
    assert br.allow_request()  # la única sonda
    assert not br.allow_request()  # concurrentes rechazadas
    assert not br.allow_request()


def test_probe_success_closes_breaker():
    br, reloj = _breaker()
    br.record_failure()
    reloj.avanzar(10.1)
    assert br.allow_request()  # sonda
    br.record_success()
    assert br.state is BreakerState.CLOSED
    assert br.allow_request()


def test_probe_failure_reopens_breaker():
    br, reloj = _breaker()
    br.record_failure()
    reloj.avanzar(10.1)
    assert br.allow_request()  # sonda
    br.record_failure()
    assert br.state is BreakerState.OPEN
    assert not br.allow_request()
    reloj.avanzar(10.1)  # nuevo cooldown → nueva sonda disponible
    assert br.allow_request()


def _gauge(nombre: str) -> float | None:
    return REGISTRY.get_sample_value("inferagate_breaker_state", {"backend": nombre})


def test_breaker_metrics_updated_on_state_change():
    nombre = "bk-gauge"
    br, reloj = _breaker(nombre=nombre)
    assert _gauge(nombre) == 0.0  # closed al crearse
    br.record_failure()
    assert _gauge(nombre) == 2.0  # open
    reloj.avanzar(10.1)
    assert br.state is BreakerState.HALF_OPEN
    assert _gauge(nombre) == 1.0  # half-open
    assert br.allow_request()
    br.record_success()
    assert _gauge(nombre) == 0.0  # closed de nuevo
