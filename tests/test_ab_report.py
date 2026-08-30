"""Informe A/B: agregados por grupo, render markdown y migraciones Alembic."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config

from inferagate.db import (
    ApiKey,
    Usage,
    ab_summary,
    init_db,
    make_engine,
    make_session_factory,
)

_RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_RAIZ / "scripts"))
import ab_report  # noqa: E402  (import del CLI tras ajustar sys.path)


def _factory(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path}/ab.db")
    init_db(engine)
    return make_session_factory(engine)


def _fila(key_id: int, grupo: str | None, latencia: float, *, alias: str = "fast",
          tokens_in: int = 10, tokens_out: int = 5, coste: float = 0.001,
          cached: bool = False) -> Usage:
    return Usage(key_id=key_id, alias=alias, backend="backend-a", model="model-a",
                 tokens_in=tokens_in, tokens_out=tokens_out, cost_eur=coste,
                 latency_ms=latencia, cached=cached, ab_group=grupo)


def _ventana() -> tuple[datetime, datetime]:
    ahora = datetime.now(timezone.utc).replace(tzinfo=None)
    return ahora - timedelta(days=1), ahora + timedelta(days=1)


def test_ab_summary_aggregates_by_group(tmp_path):
    factory = _factory(tmp_path)
    with factory() as session:
        session.add(ApiKey(key_hash="hash-ab-1", name="clave-ab"))
        session.commit()
        key_id = session.query(ApiKey).one().id
        session.add_all([
            _fila(key_id, "A", 100.0, cached=True),
            _fila(key_id, "A", 200.0),
            _fila(key_id, "B", 300.0, coste=0.002, tokens_in=40),
        ])
        session.commit()
        inicio, fin = _ventana()
        resumen = ab_summary(session, "fast", inicio, fin)

    assert resumen["A"]["requests"] == 2
    assert resumen["A"]["avg_latency_ms"] == 150.0
    assert resumen["A"]["p95_latency_ms"] == 200.0
    assert resumen["A"]["tokens_in"] == 20
    assert resumen["A"]["cached_ratio"] == 0.5
    assert resumen["B"]["requests"] == 1
    assert resumen["B"]["tokens_in"] == 40
    assert abs(resumen["B"]["cost_eur"] - 0.002) < 1e-9


def test_ab_summary_ignores_rows_without_group(tmp_path):
    factory = _factory(tmp_path)
    with factory() as session:
        session.add(ApiKey(key_hash="hash-ab-2", name="clave-ab"))
        session.commit()
        key_id = session.query(ApiKey).one().id
        session.add_all([
            _fila(key_id, "A", 100.0),
            _fila(key_id, None, 999.0),          # sin grupo: fuera del informe
            _fila(key_id, "A", 100.0, alias="otro"),  # otro alias: fuera
        ])
        session.commit()
        inicio, fin = _ventana()
        resumen = ab_summary(session, "fast", inicio, fin)

    assert set(resumen) == {"A"}
    assert resumen["A"]["requests"] == 1


def test_ab_report_renders_markdown_table():
    metricas = {
        "requests": 2.0, "avg_latency_ms": 150.0, "p95_latency_ms": 200.0,
        "tokens_in": 20.0, "tokens_out": 10.0, "cost_eur": 0.0015, "cached_ratio": 0.5,
    }
    resumen = {"A": metricas, "B": {**metricas, "requests": 1.0}}
    texto = ab_report.render_markdown("cheap", "2026-08", resumen)
    assert "# Informe A/B · alias `cheap` · 2026-08" in texto
    assert "| Métrica | A | B |" in texto
    assert "| Peticiones | 2 | 1 |" in texto
    assert "| Latencia p95 (ms) | 200.0 | 200.0 |" in texto
    assert "| Ratio caché | 50% | 50% |" in texto
    # Sin datos: mensaje claro en lugar de tabla vacía.
    assert "Sin datos A/B" in ab_report.render_markdown("cheap", "2026-08", {})


def test_migrations_upgrade_head_creates_schema_and_index(tmp_path, monkeypatch):
    monkeypatch.setenv("IG_DATABASE_URL", f"sqlite:///{tmp_path}/mig.db")
    cfg = Config(str(_RAIZ / "alembic.ini"))
    cfg.set_main_option("script_location", str(_RAIZ / "alembic"))
    command.upgrade(cfg, "head")

    engine = make_engine(f"sqlite:///{tmp_path}/mig.db")
    inspector = sa.inspect(engine)
    assert {"api_keys", "usage"}.issubset(set(inspector.get_table_names()))
    indices = {ix["name"] for ix in inspector.get_indexes("usage")}
    assert "ix_usage_key_ts" in indices
