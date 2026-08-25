"""Middleware ASGI de autenticación Bearer + presupuesto mensual.

- Sin cabecera o clave desconocida/deshabilitada → 401.
- Gasto mensual >= 100 % del presupuesto → 429 (corte duro).
- Gasto mensual >= 80 % (configurable) → cabecera de aviso (corte suave):
  ``X-InferaGate-Budget-Warning: <porcentaje>``.

Es un middleware ASGI puro (no BaseHTTPMiddleware) para no interferir con las
respuestas SSE en streaming. El acceso a BD (síncrono) se hace en threadpool.

El corte duro compara el gasto persistido más el gasto pendiente (coste ya
calculado pero aún no escrito en BD, ver `PendingSpend`); la comprobación se
serializa por clave para cerrar la ventana TOCTOU entre check y registro.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging

from anyio import to_thread

from inferagate.db import ApiKey, monthly_spend_eur

logger = logging.getLogger("inferagate.auth")

_RUTAS_PROTEGIDAS = ("/v1/",)


class PendingSpend:
    """Gasto por clave ya calculado pero aún no persistido en la tabla usage.

    El gateway lo apunta en cuanto conoce el coste de una petición y lo retira
    tras confirmar la fila en BD. Solo se muta desde el event loop.
    """

    def __init__(self) -> None:
        self._por_clave: dict[int, float] = {}

    def add(self, key_id: int, cost_eur: float) -> None:
        if cost_eur <= 0.0:
            return
        self._por_clave[key_id] = self._por_clave.get(key_id, 0.0) + cost_eur

    def discard(self, key_id: int, cost_eur: float) -> None:
        if cost_eur <= 0.0:
            return
        restante = self._por_clave.get(key_id, 0.0) - cost_eur
        if restante <= 1e-12:
            self._por_clave.pop(key_id, None)
        else:
            self._por_clave[key_id] = restante

    def get(self, key_id: int) -> float:
        return self._por_clave.get(key_id, 0.0)


def hash_key(clave: str) -> str:
    """SHA-256 hex de la API key (lo único que se persiste)."""
    return hashlib.sha256(clave.encode("utf-8")).hexdigest()


def _error_openai(mensaje: str, tipo: str, codigo: str) -> bytes:
    return json.dumps(
        {"error": {"message": mensaje, "type": tipo, "code": codigo}}
    ).encode("utf-8")


class AuthContext:
    """Datos de la clave autenticada que viajan en scope['state']."""

    __slots__ = ("key_id", "name", "pii_mode", "injection_mode", "budget_ratio")

    def __init__(
        self, key_id: int, name: str, pii_mode: str, injection_mode: str, budget_ratio: float
    ) -> None:
        self.key_id = key_id
        self.name = name
        self.pii_mode = pii_mode
        self.injection_mode = injection_mode
        self.budget_ratio = budget_ratio  # gasto_mes / presupuesto (0.0 si sin límite)


class AuthMiddleware:
    """Protege /v1/* con Bearer API key y aplica el presupuesto mensual."""

    def __init__(
        self,
        app,
        session_factory,
        warning_ratio: float = 0.8,
        pending_spend: PendingSpend | None = None,
    ) -> None:
        self.app = app
        self.session_factory = session_factory
        self.warning_ratio = warning_ratio
        self.pending_spend = pending_spend if pending_spend is not None else PendingSpend()
        self._locks: dict[str, asyncio.Lock] = {}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith(_RUTAS_PROTEGIDAS):
            return await self.app(scope, receive, send)

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        auth = headers.get("authorization", "")
        if not auth.startswith("Bearer ") or not auth[7:].strip():
            return await self._responder(
                send, 401, _error_openai(
                    "Falta la cabecera Authorization: Bearer <api-key>.",
                    "invalid_request_error", "missing_api_key",
                ),
            )

        clave = auth[7:].strip()
        key_hash = hash_key(clave)
        # Serializa la comprobación por clave: el check lee BD + gasto pendiente
        # de forma consistente frente a otras peticiones de la misma clave.
        lock = self._locks.setdefault(key_hash, asyncio.Lock())
        async with lock:
            resultado = await to_thread.run_sync(self._verificar, key_hash)
            if resultado is None:
                return await self._responder(
                    send, 401, _error_openai(
                        "API key inválida o deshabilitada.",
                        "invalid_request_error", "invalid_api_key",
                    ),
                )
            ctx, gasto, presupuesto = resultado
            gasto_total = gasto + self.pending_spend.get(ctx.key_id)
            ctx.budget_ratio = (gasto_total / presupuesto) if presupuesto > 0 else 0.0
            agotado = presupuesto > 0 and gasto_total >= presupuesto

        if agotado:
            logger.warning("presupuesto mensual agotado", extra={"key": ctx.name})
            return await self._responder(
                send, 429, _error_openai(
                    "Presupuesto mensual agotado para esta API key.",
                    "insufficient_quota", "budget_exhausted",
                ),
            )

        estado = scope.setdefault("state", {})
        estado["auth"] = ctx

        avisar = ctx.budget_ratio >= self.warning_ratio

        async def send_con_aviso(message):
            if avisar and message["type"] == "http.response.start":
                cabeceras = list(message.get("headers", []))
                cabeceras.append(
                    (b"x-inferagate-budget-warning", f"{ctx.budget_ratio:.0%}".encode("latin-1"))
                )
                message = {**message, "headers": cabeceras}
            await send(message)

        return await self.app(scope, receive, send_con_aviso)

    def _verificar(self, key_hash: str) -> tuple[AuthContext, float, float] | None:
        """Busca la clave y devuelve (ctx, gasto persistido, presupuesto). None → 401.

        El ratio y el corte se calculan en el event loop, donde se suma el
        gasto pendiente aún no persistido.
        """
        with self.session_factory() as session:
            registro = (
                session.query(ApiKey).filter(ApiKey.key_hash == key_hash).one_or_none()
            )
            if registro is None or registro.disabled:
                return None
            gasto = monthly_spend_eur(session, registro.id)
            presupuesto = registro.monthly_budget_eur or 0.0
            ctx = AuthContext(
                key_id=registro.id,
                name=registro.name,
                pii_mode=registro.pii_mode,
                injection_mode=registro.injection_mode,
                budget_ratio=0.0,
            )
            return ctx, gasto, presupuesto

    @staticmethod
    async def _responder(send, status: int, cuerpo: bytes) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": cuerpo})
