"""Registro de uso por petición: métricas Prometheus, liquidación de la reserva
de presupuesto y fila en la tabla usage (en threadpool, sin bloquear el loop)."""

from __future__ import annotations

from typing import Any

from anyio import to_thread

from inferagate.auth.budget import BudgetLedger, Reservation
from inferagate.auth.middleware import AuthContext
from inferagate.db import Usage
from inferagate.telemetry import metrics


def reported_tokens(uso: Any, campo: str) -> int | None:
    """Tokens que el backend dice haber usado, o None si no los reporta bien.

    ``usage`` ausente, ``null`` o con valores no numéricos/negativos cuenta
    como «no reportado»: quien llama estima en ese caso. Facturar 0 dejaba
    gratis (y fuera del presupuesto) cualquier backend que omitiera usage, y
    un ``int(None)`` reventaba la respuesta tras haber consumido el backend.
    """
    if not isinstance(uso, dict):
        return None
    valor = uso.get(campo)
    if isinstance(valor, bool) or not isinstance(valor, int | float):
        return None
    return int(valor) if valor >= 0 else None


class UsageRecorder:
    """Persiste el uso de cada petición y publica su telemetría asociada."""

    def __init__(self, session_factory, ledger: BudgetLedger) -> None:
        self.session_factory = session_factory
        self.ledger = ledger

    async def record(
        self,
        auth: AuthContext,
        *,
        alias: str,
        backend: str,
        model: str,
        tokens_in: int,
        tokens_out: int,
        cost_eur: float,
        latency_ms: float,
        cached: bool = False,
        ab_group: str | None = None,
        reservation: Reservation | None = None,
    ) -> None:
        """Persiste la fila de uso en threadpool (no bloquea el event loop).

        La reserva (si la hay) se liquida con el coste real antes de escribir;
        mientras la fila no está confirmada, el coste vive como gasto pendiente
        en el ledger para que el corte de presupuesto lo vea aunque la
        escritura tarde.
        """

        def _insertar() -> None:
            with self.session_factory() as session:
                session.add(
                    Usage(
                        key_id=auth.key_id,
                        alias=alias,
                        backend=backend,
                        model=model,
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        cost_eur=cost_eur,
                        latency_ms=latency_ms,
                        cached=cached,
                        ab_group=ab_group,
                    )
                )
                session.commit()

        if reservation is not None and reservation.open:
            reservation.settle(cost_eur)
        else:
            self.ledger.add_pending(auth.key_id, cost_eur)
        try:
            await to_thread.run_sync(_insertar)
        finally:
            self.ledger.discard_pending(auth.key_id, cost_eur)

    @staticmethod
    def observe(
        alias: str,
        backend: str,
        *,
        status: str,
        latency_s: float,
        tokens_in: int,
        tokens_out: int | None,
        cost_eur: float,
    ) -> None:
        """Métricas de una petición resuelta contra un backend.

        `tokens_out=None` omite la dirección de salida (embeddings), igual
        que antes de extraer este bloque.
        """
        metrics.REQUEST_LATENCY.labels(alias=alias, backend=backend).observe(latency_s)
        metrics.REQUESTS_TOTAL.labels(alias=alias, backend=backend, status=status).inc()
        metrics.TOKENS_TOTAL.labels(alias=alias, backend=backend, direction="in").inc(tokens_in)
        if tokens_out is not None:
            metrics.TOKENS_TOTAL.labels(alias=alias, backend=backend, direction="out").inc(
                tokens_out
            )
        metrics.COST_EUR_TOTAL.labels(alias=alias, backend=backend).inc(cost_eur)

    @staticmethod
    def count_error(alias: str, backend: str) -> None:
        """Petición fallida contra un backend (sin latencia: no llegó a completar)."""
        metrics.REQUESTS_TOTAL.labels(alias=alias, backend=backend, status="error").inc()

    @staticmethod
    def count_cached(alias: str, origen: str) -> None:
        """Petición servida desde caché (exact | semantic)."""
        metrics.REQUESTS_TOTAL.labels(
            alias=alias, backend=f"cache-{origen}", status="cached"
        ).inc()
