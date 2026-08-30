"""Transiciones del circuit breaker: closed → open → half-open → closed/open."""

from inferagate.routing.breaker import BreakerPermit, BreakerState, CircuitBreaker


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


def _no_sonda(br: CircuitBreaker) -> BreakerPermit:
    """Permiso de tráfico normal (no sonda), como el emitido en closed."""
    return BreakerPermit(br.name, is_probe=False)


def test_abre_tras_umbral_de_fallos_consecutivos():
    br, _ = _breaker(umbral=3)
    assert br.state is BreakerState.CLOSED
    br.record_failure(_no_sonda(br))
    br.record_failure(_no_sonda(br))
    assert br.state is BreakerState.CLOSED  # todavía por debajo del umbral
    assert br.allow_request()
    br.record_failure(_no_sonda(br))
    assert br.state is BreakerState.OPEN
    assert br.allow_request() is None  # en abierto se rechaza el tráfico


def test_exito_resetea_el_contador_de_fallos():
    br, _ = _breaker(umbral=3)
    br.record_failure(_no_sonda(br))
    br.record_failure(_no_sonda(br))
    br.record_success(_no_sonda(br))  # resetea
    br.record_failure(_no_sonda(br))
    br.record_failure(_no_sonda(br))
    assert br.state is BreakerState.CLOSED


def test_half_open_tras_cooldown_y_cierre_con_exito():
    br, reloj = _breaker(umbral=1, cooldown=10.0)
    br.record_failure(_no_sonda(br))
    assert br.state is BreakerState.OPEN
    reloj.avanzar(9.9)
    assert br.allow_request() is None  # aún dentro del cooldown
    reloj.avanzar(0.2)
    assert br.state is BreakerState.HALF_OPEN
    sonda = br.allow_request()  # la sonda única
    assert sonda is not None and sonda.is_probe
    assert br.allow_request() is None  # segunda petición concurrente rechazada
    br.record_success(sonda)
    assert br.state is BreakerState.CLOSED
    assert br.allow_request()


def test_half_open_con_fallo_reabre():
    br, reloj = _breaker(umbral=1, cooldown=10.0)
    br.record_failure(_no_sonda(br))
    reloj.avanzar(10.1)
    sonda = br.allow_request()  # sonda en half-open
    assert sonda is not None and sonda.is_probe
    br.record_failure(sonda)
    assert br.state is BreakerState.OPEN
    assert br.allow_request() is None
    reloj.avanzar(10.1)  # el cooldown se reinicia al reabrir
    assert br.state is BreakerState.HALF_OPEN
