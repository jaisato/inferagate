"""Circuit breaker por backend (closed / open / half-open).

- closed: tráfico normal; `failure_threshold` fallos consecutivos → open.
- open: se rechazan peticiones durante `cooldown_seconds`.
- half-open: pasada la ventana se permite UNA sonda; éxito → closed,
  fallo → open de nuevo (reinicia el cooldown).
- `allow_request()` emite un `BreakerPermit` que identifica a la sonda: en
  half-open solo el permiso de la sonda puede cerrar o reabrir el breaker;
  los permisos rezagados de peticiones antiguas se ignoran.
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

    Identifica si la petición es la sonda de half-open: solo la sonda puede
    cerrar (o reabrir) el breaker durante la recuperación.
    """

    __slots__ = ("backend", "is_probe")

    def __init__(self, backend: str, is_probe: bool = False) -> None:
        self.backend = backend
        self.is_probe = is_probe


class CircuitBreaker:
    """Breaker de un backend concreto. Thread-safe (lock interno)."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
        clock=time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False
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
                return BreakerPermit(self.name, is_probe=True)
            return None

    def record_success(self, permit: BreakerPermit) -> None:
        with self._lock:
            self._refrescar()
            if self._state is BreakerState.OPEN:
                # Éxito rezagado (la petición arrancó antes de abrir): no cierra.
                return
            if self._state is BreakerState.HALF_OPEN and not permit.is_probe:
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
            self._refrescar()
            if self._state is BreakerState.HALF_OPEN:
                if permit.is_probe:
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

    def _abrir(self) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = self._clock()
        self._failures = 0
        logger.warning("breaker abierto", extra={"backend": self.name})
        self._publicar()

    def _refrescar(self) -> None:
        """open → half-open cuando expira el cooldown."""
        if (
            self._state is BreakerState.OPEN
            and self._clock() - self._opened_at >= self.cooldown_seconds
        ):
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
        clock=time.monotonic,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._cooldown = cooldown_seconds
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
                    clock=self._clock,
                )
            return self._breakers[backend_name]
