"""Ledger de presupuesto por API key: reserva en la admisión, liquidación al final.

El gasto de una clave en un instante dado es la suma de tres partes:

- **persistido**: filas de `usage` del mes en curso (BD);
- **pendiente**: coste real ya conocido cuya fila aún no está confirmada en BD;
- **reservado**: estimación de las peticiones en vuelo (aún sin coste real).

`reserve()` comprueba bajo el candado de la clave que
``persistido + pendiente + reservado + estimación <= presupuesto`` y, si cabe,
apunta la reserva. Sin este paso N peticiones simultáneas con saldo para una
pasaban todas: cada una leía el gasto antes de que ninguna hubiera terminado.

Al acabar, `Reservation.settle(coste)` sustituye la estimación por el coste
real (que queda en *pendiente* hasta confirmar la fila) y `release()` libera
una reserva que no llegó a liquidarse (fallo de backends, 4xx reenviado,
abandono del cliente). Ambas son idempotentes: quien tenga la reserva puede
llamar a `release()` en un `finally` sin comprobar nada.

Todo el estado en memoria se muta solo desde el event loop. La lectura de BD
se hace en threadpool bajo el candado y se repite si alguna fila de la clave
se confirmó mientras tanto (`_version`): así ningún coste queda fuera de la
suma en el instante en que una fila pasa de *pendiente* a *persistido*.
"""

from __future__ import annotations

import asyncio
import logging

from anyio import to_thread

from inferagate.db import monthly_spend_eur

logger = logging.getLogger("inferagate.budget")

_EPSILON = 1e-9  # tolerancia de coma flotante al comparar con el presupuesto


class BudgetExceeded(Exception):
    """La estimación de la petición no cabe en el presupuesto restante."""

    def __init__(self, budget_eur: float, spent_eur: float, estimate_eur: float) -> None:
        self.budget_eur = budget_eur
        self.spent_eur = spent_eur
        self.estimate_eur = estimate_eur
        super().__init__(
            f"estimación {estimate_eur:.6f} € no cabe: gastado {spent_eur:.6f} € "
            f"de {budget_eur:.2f} €"
        )

    @property
    def remaining_eur(self) -> float:
        return max(0.0, self.budget_eur - self.spent_eur)


class BudgetSnapshot:
    """Lectura consistente del gasto de una clave, tomada bajo su candado."""

    __slots__ = ("persisted_eur", "in_flight_eur", "version")

    def __init__(self, persisted_eur: float, in_flight_eur: float, version: int) -> None:
        self.persisted_eur = persisted_eur
        self.in_flight_eur = in_flight_eur  # reservado + pendiente en ese instante
        self.version = version  # nº de filas confirmadas hasta la lectura

    @property
    def total_eur(self) -> float:
        return self.persisted_eur + self.in_flight_eur


class Reservation:
    """Estimación apuntada para una petición en vuelo. Se liquida o se libera."""

    __slots__ = ("key_id", "estimate_eur", "_ledger", "_open")

    def __init__(self, ledger: BudgetLedger, key_id: int, estimate_eur: float) -> None:
        self.key_id = key_id
        self.estimate_eur = estimate_eur
        self._ledger = ledger
        self._open = True

    @property
    def open(self) -> bool:
        return self._open

    def settle(self, cost_eur: float) -> None:
        """Sustituye la estimación por el coste real (pasa a gasto pendiente)."""
        if not self._open:
            return
        self._open = False
        self._ledger._reserved_sub(self.key_id, self.estimate_eur)
        self._ledger.add_pending(self.key_id, cost_eur)

    def release(self) -> None:
        """Libera la estimación sin coste (la petición no llegó a facturarse)."""
        if not self._open:
            return
        self._open = False
        self._ledger._reserved_sub(self.key_id, self.estimate_eur)


class BudgetLedger:
    """Gasto en vuelo por clave + lectura serializada del gasto persistido.

    Compartido por el middleware de auth (corte duro y cabecera de aviso),
    el gateway (reservas) y el registro de uso (liquidación).
    """

    def __init__(self, session_factory) -> None:
        self.session_factory = session_factory
        # Candados por key_id: solo las claves válidas reservan memoria (dict
        # acotado por el número real de claves; un token inválido no crea nada).
        self._locks: dict[int, asyncio.Lock] = {}
        self._reserved: dict[int, float] = {}
        self._pending: dict[int, float] = {}
        self._version: dict[int, int] = {}

    # ------------------------------------------------------------- consultas

    def lock(self, key_id: int) -> asyncio.Lock:
        return self._locks.setdefault(key_id, asyncio.Lock())

    def reserved(self, key_id: int) -> float:
        return self._reserved.get(key_id, 0.0)

    def pending(self, key_id: int) -> float:
        return self._pending.get(key_id, 0.0)

    def in_flight(self, key_id: int) -> float:
        """Gasto aún no persistido: reservas de peticiones en vuelo + pendiente."""
        return self.reserved(key_id) + self.pending(key_id)

    async def snapshot(self, key_id: int) -> BudgetSnapshot:
        """Gasto persistido + en vuelo, leído bajo el candado de la clave."""
        async with self.lock(key_id):
            return await self._snapshot_locked(key_id)

    async def _snapshot_locked(self, key_id: int) -> BudgetSnapshot:
        while True:
            version = self._version.get(key_id, 0)
            persistido = await to_thread.run_sync(self._gasto_mensual, key_id)
            if self._version.get(key_id, 0) == version:
                return BudgetSnapshot(persistido, self.in_flight(key_id), version)
            # Alguna fila se confirmó durante la lectura: su coste ya salió de
            # `pending` y puede no estar en la suma leída. Se relee.

    def _gasto_mensual(self, key_id: int) -> float:
        with self.session_factory() as session:
            return monthly_spend_eur(session, key_id)

    # --------------------------------------------------------------- reservas

    async def reserve(
        self,
        key_id: int,
        budget_eur: float,
        estimate_eur: float,
        snapshot: BudgetSnapshot | None = None,
    ) -> Reservation:
        """Apunta `estimate_eur` si cabe en el presupuesto; si no, BudgetExceeded.

        `snapshot` (la lectura hecha en la admisión) evita releer la BD cuando
        ninguna fila de la clave se ha confirmado desde entonces: en ese caso
        cualquier coste posterior sigue en `pending` o `reserved`.
        `budget_eur <= 0` significa sin límite.
        """
        estimate_eur = max(0.0, estimate_eur)
        async with self.lock(key_id):
            if snapshot is None or self._version.get(key_id, 0) != snapshot.version:
                snapshot = await self._snapshot_locked(key_id)
            gastado = snapshot.persisted_eur + self.in_flight(key_id)
            if budget_eur > 0 and gastado + estimate_eur > budget_eur + _EPSILON:
                raise BudgetExceeded(budget_eur, gastado, estimate_eur)
            if estimate_eur > 0:
                self._reserved[key_id] = self.reserved(key_id) + estimate_eur
            return Reservation(self, key_id, estimate_eur)

    def _reserved_sub(self, key_id: int, estimate_eur: float) -> None:
        if estimate_eur <= 0.0:
            return
        restante = self.reserved(key_id) - estimate_eur
        if restante <= _EPSILON:
            self._reserved.pop(key_id, None)
        else:
            self._reserved[key_id] = restante

    # -------------------------------------------------------------- pendiente

    def add_pending(self, key_id: int, cost_eur: float) -> None:
        """Coste real conocido cuya fila de uso aún no está confirmada."""
        if cost_eur <= 0.0:
            return
        self._pending[key_id] = self.pending(key_id) + cost_eur

    def discard_pending(self, key_id: int, cost_eur: float) -> None:
        """La fila ya está en BD: el coste sale de pendiente y entra en persistido."""
        if cost_eur <= 0.0:
            return
        restante = self.pending(key_id) - cost_eur
        if restante <= _EPSILON:
            self._pending.pop(key_id, None)
        else:
            self._pending[key_id] = restante
        self._version[key_id] = self._version.get(key_id, 0) + 1
