"""Concurrencia del circuit breaker: permisos de sonda, éxitos y fallos
rezagados, y gauge Prometheus.

En half-open solo el permiso de la sonda decide (cerrar si acierta, reabrir si
falla); los permisos rezagados de peticiones antiguas nunca alteran la
recuperación.
"""

from __future__ import annotations

from prometheus_client import REGISTRY

from inferagate.routing.breaker import BreakerPermit, BreakerState, CircuitBreaker
from tests.test_breaker import RelojFalso


def _breaker(
    nombre: str = "bk-conc", umbral: int = 1, cooldown: float = 10.0
) -> tuple[CircuitBreaker, RelojFalso]:
    reloj = RelojFalso()
    return (
        CircuitBreaker(nombre, failure_threshold=umbral, cooldown_seconds=cooldown, clock=reloj),
        reloj,
    )


def _rezagado(br: CircuitBreaker) -> BreakerPermit:
    """Permiso no-sonda, como el de una petición emitida antes de abrir."""
    return BreakerPermit(br.name, is_probe=False)


def test_late_success_while_open_does_not_close_breaker():
    br, _ = _breaker()
    br.record_failure(_rezagado(br))  # abre
    assert br.state is BreakerState.OPEN
    br.record_success(_rezagado(br))  # petición rezagada que arrancó antes de abrir
    assert br.state is BreakerState.OPEN
    assert br.allow_request() is None


def test_half_open_allows_single_probe_only():
    br, reloj = _breaker()
    br.record_failure(_rezagado(br))
    reloj.avanzar(10.1)
    assert br.state is BreakerState.HALF_OPEN
    sonda = br.allow_request()  # la única sonda
    assert sonda is not None and sonda.is_probe
    assert br.allow_request() is None  # concurrentes rechazadas
    assert br.allow_request() is None


def test_probe_success_closes_breaker():
    br, reloj = _breaker()
    br.record_failure(_rezagado(br))
    reloj.avanzar(10.1)
    sonda = br.allow_request()
    assert sonda is not None
    br.record_success(sonda)
    assert br.state is BreakerState.CLOSED
    assert br.allow_request()


def test_probe_failure_reopens_breaker():
    br, reloj = _breaker()
    br.record_failure(_rezagado(br))
    reloj.avanzar(10.1)
    sonda = br.allow_request()
    assert sonda is not None
    br.record_failure(sonda)
    assert br.state is BreakerState.OPEN
    assert br.allow_request() is None
    reloj.avanzar(10.1)  # nuevo cooldown → nueva sonda disponible
    assert br.allow_request()


def test_stale_success_with_probe_in_flight_does_not_close():
    br, reloj = _breaker()
    br.record_failure(_rezagado(br))
    reloj.avanzar(10.1)
    sonda = br.allow_request()  # sonda en vuelo
    assert sonda is not None and sonda.is_probe
    br.record_success(_rezagado(br))  # éxito rezagado mientras la sonda vuela
    assert br.state is BreakerState.HALF_OPEN  # ya no cierra el breaker
    br.record_success(sonda)  # la sonda sí decide
    assert br.state is BreakerState.CLOSED


def test_stale_failure_in_half_open_does_not_reopen():
    br, reloj = _breaker()
    br.record_failure(_rezagado(br))
    reloj.avanzar(10.1)
    sonda = br.allow_request()
    assert sonda is not None
    br.record_failure(_rezagado(br))  # fallo rezagado: se ignora
    assert br.state is BreakerState.HALF_OPEN
    br.record_success(sonda)  # la sonda puede seguir cerrando
    assert br.state is BreakerState.CLOSED


def test_probe_permit_failure_reopens():
    br, reloj = _breaker()
    br.record_failure(_rezagado(br))
    reloj.avanzar(10.1)
    sonda = br.allow_request()
    assert sonda is not None and sonda.is_probe
    br.record_failure(sonda)  # solo el fallo de la sonda reabre
    assert br.state is BreakerState.OPEN
    reloj.avanzar(10.1)
    nueva = br.allow_request()
    assert nueva is not None and nueva.is_probe


def _gauge(nombre: str) -> float | None:
    return REGISTRY.get_sample_value("inferagate_breaker_state", {"backend": nombre})


def test_breaker_metrics_updated_on_state_change():
    nombre = "bk-gauge"
    br, reloj = _breaker(nombre=nombre)
    assert _gauge(nombre) == 0.0  # closed al crearse
    br.record_failure(_rezagado(br))
    assert _gauge(nombre) == 2.0  # open
    reloj.avanzar(10.1)
    assert br.state is BreakerState.HALF_OPEN
    assert _gauge(nombre) == 1.0  # half-open
    sonda = br.allow_request()
    assert sonda is not None
    br.record_success(sonda)
    assert _gauge(nombre) == 0.0  # closed de nuevo
