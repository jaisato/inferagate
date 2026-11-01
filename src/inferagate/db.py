"""Capa de persistencia SQLAlchemy: API keys y registro de uso.

Se usa el engine síncrono (SQLite en dev/tests, PostgreSQL en producción);
las consultas desde el camino async se ejecutan en threadpool.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    case,
    create_engine,
    func,
    inspect,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

logger = logging.getLogger("inferagate.db")


def _utcnow_naive() -> datetime:
    """UTC naive: se almacena sin tzinfo para comparar de forma homogénea."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class ApiKey(Base):
    """API key del gateway. Solo se guarda el hash SHA-256, nunca la clave."""

    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(120))
    monthly_budget_eur: Mapped[float] = mapped_column(Float, default=10.0)
    disabled: Mapped[bool] = mapped_column(Boolean, default=False)
    # Guardarraíles configurables por clave: off | mask | block (PII)
    # y off | log | block (prompt injection).
    pii_mode: Mapped[str] = mapped_column(String(8), default="mask")
    injection_mode: Mapped[str] = mapped_column(String(8), default="log")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow_naive)


class Usage(Base):
    """Registro de uso por petición: tokens, coste, backend, latencia."""

    __tablename__ = "usage"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key_id: Mapped[int] = mapped_column(ForeignKey("api_keys.id"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime, default=_utcnow_naive, index=True)
    alias: Mapped[str] = mapped_column(String(64))
    backend: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(128))
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_eur: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    # Etiqueta A/B ("A" | "B" | None); se explota con ab_summary() y el CLI
    # scripts/ab_report.py.
    ab_group: Mapped[str | None] = mapped_column(String(4), nullable=True)

    # Índice compuesto para las consultas de gasto mensual por clave.
    __table_args__ = (Index("ix_usage_key_ts", "key_id", "ts"),)


def make_engine(database_url: str):
    """Crea el engine. Para SQLite se permite uso multi-hilo (threadpool)."""
    kwargs = {}
    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(database_url, **kwargs)


def make_session_factory(engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def init_db(engine) -> None:
    """Crea las tablas si no existen (`create_all`). Solo para tests y dev con
    `IG_DB_AUTO_CREATE=true`: el esquema real se gestiona con Alembic."""
    Base.metadata.create_all(engine)


class SchemaNotReadyError(RuntimeError):
    """La BD no tiene el esquema del gateway: faltan las migraciones."""


def ensure_schema(engine, auto_create: bool = False) -> None:
    """Garantiza que el esquema existe antes de servir tráfico.

    - `auto_create=True` (tests / dev): `create_all`, como antes.
    - En cualquier otro caso Alembic es la única fuente del esquema: si
      faltan las tablas se falla en el arranque con un mensaje accionable en
      vez de crear tablas sin `alembic_version` (lo que después hace fallar
      `alembic upgrade head` con "table already exists").
    """
    if auto_create:
        init_db(engine)
        return
    inspector = inspect(engine)
    faltan = [t for t in ("api_keys", "usage") if not inspector.has_table(t)]
    if faltan:
        raise SchemaNotReadyError(
            f"faltan las tablas {faltan} en {engine.url.render_as_string(hide_password=True)}: "
            "aplica las migraciones con `alembic upgrade head` (o `make migrate`). "
            "Solo en desarrollo puedes usar IG_DB_AUTO_CREATE=true."
        )
    if not inspector.has_table("alembic_version"):
        logger.warning(
            "la BD tiene las tablas pero no alembic_version (creada con create_all): "
            "ejecuta `alembic stamp head` para que las próximas migraciones apliquen"
        )


def month_start(now: datetime | None = None) -> datetime:
    """Inicio del mes natural en UTC (ventana del presupuesto mensual)."""
    now = now or datetime.now(timezone.utc)
    return datetime(now.year, now.month, 1, tzinfo=timezone.utc)


def monthly_spend_eur(session: Session, key_id: int) -> float:
    """Gasto acumulado del mes en curso para una API key."""
    inicio = month_start().replace(tzinfo=None)  # columnas naive en SQLite
    total = session.execute(
        select(func.coalesce(func.sum(Usage.cost_eur), 0.0)).where(
            Usage.key_id == key_id, Usage.ts >= inicio
        )
    ).scalar_one()
    return float(total)


def key_usage_summary(session: Session, key_id: int) -> dict[str, object]:
    """Resumen de consumo del mes en curso para una API key (peticiones, caché y desglose).

    Se agrega en SQL (una fila por alias, servida por el índice
    ``ix_usage_key_ts``) en vez de traer todas las filas del mes y sumarlas en
    Python: ``/v1/usage`` es la única ruta ``/v1/*`` que sigue respondiendo
    con el presupuesto agotado y no tiene límite de peticiones por clave, así
    que una clave con mucho histórico podía provocar lecturas masivas en
    bucle. El coste de cada alias se redondea una sola vez sobre la suma, no
    fila a fila (el redondeo acumulado se desviaba del total). El desglose se
    ordena por alias en Python para no depender de la colación de la base de
    datos.
    """
    inicio_utc = month_start()
    inicio = inicio_utc.replace(tzinfo=None)
    filas = session.execute(
        select(
            Usage.alias,
            func.count(),
            func.coalesce(func.sum(case((Usage.cached.is_(True), 1), else_=0)), 0),
            func.coalesce(func.sum(Usage.tokens_in), 0),
            func.coalesce(func.sum(Usage.tokens_out), 0),
            func.coalesce(func.sum(Usage.cost_eur), 0.0),
        )
        .where(Usage.key_id == key_id, Usage.ts >= inicio)
        .group_by(Usage.alias)
    ).all()

    total_reqs = 0
    cached_reqs = 0
    tokens_in = 0
    tokens_out = 0
    por_alias: dict[str, dict[str, int | float]] = {}
    for alias, peticiones, cacheadas, t_in, t_out, coste in filas:
        por_alias[alias] = {
            "requests": int(peticiones),
            "cached_requests": int(cacheadas or 0),
            "tokens_in": int(t_in or 0),
            "tokens_out": int(t_out or 0),
            "cost_eur": round(float(coste or 0.0), 6),
        }
        total_reqs += int(peticiones)
        cached_reqs += int(cacheadas or 0)
        tokens_in += int(t_in or 0)
        tokens_out += int(t_out or 0)

    return {
        "period_start": inicio_utc.date().isoformat(),
        "requests": total_reqs,
        "cached_requests": cached_reqs,
        "cached_ratio": round(cached_reqs / total_reqs, 4) if total_reqs else 0.0,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "by_alias": dict(sorted(por_alias.items())),
    }


def ab_summary(
    session: Session, alias: str, start: datetime, end: datetime
) -> dict[str, dict[str, float]]:
    """Agregados por grupo A/B de un alias en [start, end).

    Por grupo: peticiones, latencia media y p95 (ms), tokens de entrada y
    salida, coste (€) y ratio de aciertos de caché. Las filas sin grupo se
    ignoran. El p95 se calcula en Python (portable entre SQLite y PostgreSQL).
    """
    filas = session.execute(
        select(
            Usage.ab_group,
            Usage.latency_ms,
            Usage.tokens_in,
            Usage.tokens_out,
            Usage.cost_eur,
            Usage.cached,
        ).where(
            Usage.alias == alias,
            Usage.ab_group.is_not(None),
            Usage.ts >= start,
            Usage.ts < end,
        )
    ).all()

    por_grupo: dict[str, list[tuple[float, int, int, float, bool]]] = {}
    for grupo, latencia, tokens_in, tokens_out, coste, cached in filas:
        if grupo is None:  # la consulta ya los excluye; aquí se hace explícito para mypy
            continue
        por_grupo.setdefault(grupo, []).append((latencia, tokens_in, tokens_out, coste, cached))

    resumen: dict[str, dict[str, float]] = {}
    for grupo, datos in sorted(por_grupo.items()):
        n = len(datos)
        latencias = sorted(d[0] for d in datos)
        p95 = latencias[min(n - 1, max(0, math.ceil(0.95 * n) - 1))]
        resumen[grupo] = {
            "requests": float(n),
            "avg_latency_ms": sum(latencias) / n,
            "p95_latency_ms": p95,
            "tokens_in": float(sum(d[1] for d in datos)),
            "tokens_out": float(sum(d[2] for d in datos)),
            "cost_eur": sum(d[3] for d in datos),
            "cached_ratio": sum(1 for d in datos if d[4]) / n,
        }
    return resumen
