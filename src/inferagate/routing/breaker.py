"""Circuit breaker por backend (closed / open / half-open).

- closed: tráfico normal; `failure_threshold` fallos consecutivos → open.
- open: se rechazan peticiones durante `cooldown_seconds`.
- half-open: pasada la ventana se permite UNA sonda; éxito → closed,
  fallo → open de nuevo (reinicia el cooldown).
- `allow_request()` emite un `BreakerPermit` que identifica a la sonda: en
  half-open solo el permiso de la sonda vigente puede cerrar o reabrir el
  breaker; los permisos rezagados de peticiones antiguas se ignoran.
- La sonda caduca: si no ha emitido veredicto en `probe_timeout_seconds`
  (petición colgada, stream nunca iterado, excepción no capturada) cuenta
  como fallo y el breaker vuelve a open, en vez de quedarse rechazando
  tráfico hasta el reinicio. `abandon()` cubre el caso síncrono: un permiso
  que sale de su `try/finally` sin veredicto se registra como fallo.
"""

from __future__ import annotations

import logging
import threading
import time
from enum import Enum

from inferagate.telemetry.metrics import BREAKER_STATE

logger = logging.getLogger("inferagate.breaker")


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


_GAUGE = {BreakerState.CLOSED: 0, BreakerState.HALF_OPEN: 1, BreakerState.OPEN: 2}


class BreakerPermit:
    """Permiso de tráfico emitido por `allow_request()`.

    Identifica si la petición es la sonda de half-open (y cuál: `probe_id`):
    solo la sonda vigente puede cerrar (o reabrir) el breaker durante la
    recuperación. `resolved` marca que ya se emitió un veredicto (éxito o
    fallo), de modo que `abandon()` en un `finally` sea inocuo.
    """

    __slots__ = ("backend", "is_probe", "probe_id", "resolved")

    def __init__(self, backend: str, is_probe: bool = False, probe_id: int = 0) -> None:
        self.backend = backend
        self.is_probe = is_probe
        self.probe_id = probe_id
        self.resolved = False


class CircuitBreaker:
    """Breaker de un backend concreto. Thread-safe (lock interno)."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
        probe_timeout_seconds: float | None = 120.0,
        clock=time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self.probe_timeout_seconds = probe_timeout_seconds  # None: la sonda no caduca
        self._clock = clock
        self._lock = threading.Lock()
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False
        self._probe_id = 0  # nº de la sonda vigente; las anteriores son rezagadas
        self._probe_started_at = 0.0
        self._publicar()

    @property
    def state(self) -> BreakerState:
        with self._lock:
            self._refrescar()
            return self._state

    def allow_request(self) -> BreakerPermit | None:
        """Permiso para enviar tráfico a este backend, o None si se rechaza."""
        with self._lock:
            self._refrescar()
            if self._state is BreakerState.CLOSED:
                return BreakerPermit(self.name)
            if self._state is BreakerState.HALF_OPEN and not self._probe_in_flight:
                self._probe_in_flight = True  # una única sonda concurrente
                self._probe_id += 1
                self._probe_started_at = self._clock()
                return BreakerPermit(self.name, is_probe=True, probe_id=self._probe_id)
            return None

    def _es_sonda_vigente(self, permit: BreakerPermit) -> bool:
        return permit.is_probe and permit.probe_id == self._probe_id and self._probe_in_flight

    def record_success(self, permit: BreakerPermit) -> None:
        with self._lock:
            permit.resolved = True
            self._refrescar()
            if self._state is BreakerState.OPEN:
                # Éxito rezagado (la petición arrancó antes de abrir): no cierra.
                return
            if self._state is BreakerState.HALF_OPEN and not self._es_sonda_vigente(permit):
                # Éxito rezagado durante la recuperación: solo la sonda cierra.
                return
            self._failures = 0
            if permit.is_probe:
                self._probe_in_flight = False
            if self._state is not BreakerState.CLOSED:
                logger.info("breaker cerrado", extra={"backend": self.name})
            self._state = BreakerState.CLOSED
            self._publicar()

    def record_failure(self, permit: BreakerPermit) -> None:
        with self._lock:
            permit.resolved = True
            self._refrescar()
            if self._state is BreakerState.HALF_OPEN:
                if self._es_sonda_vigente(permit):
                    self._probe_in_flight = False
                    self._abrir()  # la sonda falló: reabre y reinicia el cooldown
                # Fallo rezagado durante la recuperación: se ignora.
                return
            if self._state is BreakerState.OPEN:
                # Ya abierto: un fallo rezagado no reinicia el cooldown.
                return
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._abrir()

    def release(self, permit: BreakerPermit) -> None:
        """El permiso sale sin veredicto por un motivo ajeno al backend (el pool
        de conexiones del propio gateway está lleno): ni éxito ni fallo. Si era la
        sonda de half-open, libera su plaza para que otra petición pruebe."""
        with self._lock:
            if permit.resolved:
                return
            permit.resolved = True
            if self._es_sonda_vigente(permit):
                self._probe_in_flight = False

    def abandon(self, permit: BreakerPermit) -> None:
        """El permiso sale de su ámbito sin veredicto (excepción no capturada,
        stream nunca iterado): cuenta como fallo. Inocuo si ya se resolvió."""
        if permit.resolved:
            return
        logger.warning(
            "permiso abandonado sin veredicto, se cuenta como fallo",
            extra={"backend": self.name, "probe": permit.is_probe},
        )
        self.record_failure(permit)

    def _abrir(self, en: float | None = None) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = self._clock() if en is None else en
        self._failures = 0
        self._probe_in_flight = False
        logger.warning("breaker abierto", extra={"backend": self.name})
        self._publicar()

    def _refrescar(self) -> None:
        """Sonda caducada → open (fechado en la caducidad); open → half-open al
        expirar el cooldown. Se evalúa de forma perezosa, al tocar el breaker,
        así que ambas transiciones pueden encadenarse en una misma llamada."""
        ahora = self._clock()
        if (
            self._state is BreakerState.HALF_OPEN
            and self._probe_in_flight
            and self.probe_timeout_seconds is not None
            and ahora - self._probe_started_at >= self.probe_timeout_seconds
        ):
            logger.warning(
                "sonda de half-open caducada sin veredicto, se reabre el breaker",
                extra={"backend": self.name, "timeout_s": self.probe_timeout_seconds},
            )
            # El permiso caducado queda rezagado (ya no decide); el cooldown
            # cuenta desde el instante de la caducidad, no desde esta lectura.
            self._abrir(en=self._probe_started_at + self.probe_timeout_seconds)
        if self._state is BreakerState.OPEN and ahora - self._opened_at >= self.cooldown_seconds:
            self._state = BreakerState.HALF_OPEN
            self._probe_in_flight = False
            self._publicar()

    def _publicar(self) -> None:
        BREAKER_STATE.labels(backend=self.name).set(_GAUGE[self._state])


class BreakerRegistry:
    """Un breaker por nombre de backend, creado bajo demanda."""

    def __init__(
        self,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
        probe_timeout_seconds: float | None = 120.0,
        clock=time.monotonic,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._probe_timeout = probe_timeout_seconds
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {}
        self._lock = threading.Lock()

    def get(self, backend_name: str) -> CircuitBreaker:
        with self._lock:
            if backend_name not in self._breakers:
                self._breakers[backend_name] = CircuitBreaker(
                    backend_name,
                    failure_threshold=self._failure_threshold,
                    cooldown_seconds=self._cooldown,
                    probe_timeout_seconds=self._probe_timeout,
                    clock=self._clock,
                )
            return self._breakers[backend_name]
