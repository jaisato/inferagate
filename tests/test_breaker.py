"""Transiciones del circuit breaker: closed → open → half-open → closed/open."""

from inferagate.routing.breaker import BreakerState, CircuitBreaker


class RelojFalso:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def avanzar(self, s: float) -> None:
        self.t += s


def _breaker(umbral: int = 3, cooldown: float = 10.0) -> tuple[CircuitBreaker, RelojFalso]:
    reloj = RelojFalso()
    return (
        CircuitBreaker("bk", failure_threshold=umbral, cooldown_seconds=cooldown, clock=reloj),
        reloj,
    )


def test_abre_tras_umbral_de_fallos_consecutivos():
    br, _ = _breaker(umbral=3)
    assert br.state is BreakerState.CLOSED
    br.record_failure()
    br.record_failure()
    assert br.state is BreakerState.CLOSED  # todavía por debajo del umbral
    assert br.allow_request()
    br.record_failure()
    assert br.state is BreakerState.OPEN
    assert not br.allow_request()  # en abierto se rechaza el tráfico


def test_exito_resetea_el_contador_de_fallos():
    br, _ = _breaker(umbral=3)
    br.record_failure()
    br.record_failure()
    br.record_success()  # resetea
    br.record_failure()
    br.record_failure()
    assert br.state is BreakerState.CLOSED


def test_half_open_tras_cooldown_y_cierre_con_exito():
    br, reloj = _breaker(umbral=1, cooldown=10.0)
    br.record_failure()
    assert br.state is BreakerState.OPEN
    reloj.avanzar(9.9)
    assert not br.allow_request()  # aún dentro del cooldown
    reloj.avanzar(0.2)
    assert br.state is BreakerState.HALF_OPEN
    assert br.allow_request()  # la sonda única
    assert not br.allow_request()  # segunda petición concurrente rechazada
    br.record_success()
    assert br.state is BreakerState.CLOSED
    assert br.allow_request()


def test_half_open_con_fallo_reabre():
    br, reloj = _breaker(umbral=1, cooldown=10.0)
    br.record_failure()
    reloj.avanzar(10.1)
    assert br.allow_request()  # sonda en half-open
    br.record_failure()
    assert br.state is BreakerState.OPEN
    assert not br.allow_request()
    reloj.avanzar(10.1)  # el cooldown se reinicia al reabrir
    assert br.state is BreakerState.HALF_OPEN
