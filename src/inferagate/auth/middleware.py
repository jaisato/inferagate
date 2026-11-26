"""Middleware ASGI de autenticación Bearer + presupuesto mensual.

- Sin cabecera o clave desconocida/deshabilitada → 401.
- Gasto mensual >= 100 % del presupuesto → 429 (corte duro).
- Gasto mensual >= 80 % (configurable) → cabecera de aviso (corte suave):
  ``X-InferaGate-Budget-Warning: <porcentaje>``.

Es un middleware ASGI puro (no BaseHTTPMiddleware) para no interferir con las
respuestas SSE en streaming. El acceso a BD (síncrono) se hace en threadpool.

El corte duro compara el gasto persistido más el gasto en vuelo (reservas y
coste aún no escrito en BD, ver `BudgetLedger`), leídos bajo el candado de la
clave. La lectura viaja en `AuthContext.budget_snapshot` para que el gateway
reserve el coste estimado de la petición sin releer la BD si nada cambió.
"""

from __future__ import annotations

import hashlib
import json
import logging

from anyio import to_thread

from inferagate.auth.budget import BudgetLedger, BudgetSnapshot
from inferagate.db import ApiKey
from inferagate.telemetry import metrics

logger = logging.getLogger("inferagate.auth")

_RUTAS_PROTEGIDAS = ("/v1/",)
# /v1/usage permite consultar el propio saldo incluso cuando el presupuesto ya está agotado.
_RUTAS_EXENTAS_CORTE = ("/v1/usage",)


def _ruta(scope) -> str:
    """Ruta sin el ``root_path``: la misma con la que enruta Starlette.

    Uvicorn con ``--root-path /prefijo`` (despliegue detrás de un proxy bajo un
    subpath) antepone el prefijo a ``scope["path"]`` y Starlette lo quita al
    enrutar. Comparar la ruta completa con ``/v1/`` dejaba todo /v1/* fuera del
    middleware: ``/v1/models`` respondía sin clave y el resto daba 500 (sin
    contexto de autenticación en ``request.state``).
    """
    ruta: str = scope["path"]
    raiz: str = scope.get("root_path", "")
    if raiz and ruta.startswith(raiz) and ruta[len(raiz) : len(raiz) + 1] in ("", "/"):
        return ruta[len(raiz) :]
    return ruta


def hash_key(clave: str) -> str:
    """SHA-256 hex de la API key (lo único que se persiste)."""
    return hashlib.sha256(clave.encode("utf-8")).hexdigest()


def _error_openai(mensaje: str, tipo: str, codigo: str) -> bytes:
    return json.dumps(
        {"error": {"message": mensaje, "type": tipo, "code": codigo}}
    ).encode("utf-8")


class AuthContext:
    """Datos de la clave autenticada que viajan en scope['state']."""

    __slots__ = (
        "key_id",
        "name",
        "pii_mode",
        "injection_mode",
        "budget_ratio",
        "budget_eur",
        "budget_snapshot",
    )

    def __init__(
        self,
        key_id: int,
        name: str,
        pii_mode: str,
        injection_mode: str,
        budget_ratio: float,
        budget_eur: float = 0.0,
        budget_snapshot: BudgetSnapshot | None = None,
    ) -> None:
        self.key_id = key_id
        self.name = name
        self.pii_mode = pii_mode
        self.injection_mode = injection_mode
        self.budget_ratio = budget_ratio  # gasto_mes / presupuesto (0.0 si sin límite)
        self.budget_eur = budget_eur  # presupuesto mensual (<= 0: sin límite)
        self.budget_snapshot = budget_snapshot  # lectura del gasto en la admisión

    @property
    def cache_scope(self) -> str:
        """Ámbito de las cachés de respuestas: cada clave solo ve sus entradas."""
        return f"key:{self.key_id}"


class AuthMiddleware:
    """Protege /v1/* con Bearer API key y aplica el presupuesto mensual."""

    def __init__(
        self,
        app,
        session_factory,
        warning_ratio: float = 0.8,
        ledger: BudgetLedger | None = None,
    ) -> None:
        self.app = app
        self.session_factory = session_factory
        self.warning_ratio = warning_ratio
        self.ledger = ledger if ledger is not None else BudgetLedger(session_factory)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not _ruta(scope).startswith(_RUTAS_PROTEGIDAS):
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
        # Paso 1, sin candado: resolver la clave. Un token inválido responde
        # 401 sin reservar memoria alguna.
        cargada = await to_thread.run_sync(self._cargar_clave, hash_key(clave))
        if cargada is None:
            return await self._responder(
                send, 401, _error_openai(
                    "API key inválida o deshabilitada.",
                    "invalid_request_error", "invalid_api_key",
                ),
            )
        ctx, presupuesto = cargada

        # Paso 2, bajo candado por key_id: gasto persistido + en vuelo leídos
        # de forma consistente frente a otras peticiones de la misma clave.
        lectura = await self.ledger.snapshot(ctx.key_id)
        ctx.budget_eur = presupuesto
        ctx.budget_snapshot = lectura
        ctx.budget_ratio = (lectura.total_eur / presupuesto) if presupuesto > 0 else 0.0
        agotado = presupuesto > 0 and lectura.total_eur >= presupuesto

        if agotado and _ruta(scope) not in _RUTAS_EXENTAS_CORTE:
            logger.warning("presupuesto mensual agotado", extra={"key": ctx.name})
            metrics.BUDGET_REJECTIONS.labels(reason="exhausted").inc()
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

    def _cargar_clave(self, key_hash: str) -> tuple[AuthContext, float] | None:
        """Busca la clave y devuelve (ctx, presupuesto). None → 401."""
        with self.session_factory() as session:
            registro = (
                session.query(ApiKey).filter(ApiKey.key_hash == key_hash).one_or_none()
            )
            if registro is None or registro.disabled:
                return None
            ctx = AuthContext(
                key_id=registro.id,
                name=registro.name,
                pii_mode=registro.pii_mode,
                injection_mode=registro.injection_mode,
                budget_ratio=0.0,
            )
            return ctx, registro.monthly_budget_eur or 0.0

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
