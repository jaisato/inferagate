"""`key_usage_summary` agrega en SQL y debe devolver lo mismo que la suma fila a fila en Python."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import event

from inferagate.db import ApiKey, Usage, key_usage_summary, month_start
from tests.conftest import crear_clave

# (alias, tokens_in, tokens_out, cost_eur, cached): varios alias, con y sin caché,
# costes que no son exactos en binario y un alias no ASCII (el orden del
# desglose lo decide Python, no la colación de la base de datos).
MUESTRA = [
    ("fast", 100, 50, 0.0005, False),
    ("fast", 0, 0, 0.0, True),
    ("fast", 1234, 567, 0.001234, False),
    ("smart", 500, 200, 1.8, False),
    ("smart", 0, 0, 0.0, True),
    ("smart", 0, 0, 0.0, True),
    ("embed", 3000, 0, 0.0003, False),
    ("ñandú", 7, 3, 0.1 + 0.2, False),
    ("Zeta", 1, 1, 0.000001, True),
]


def _resumen_en_python(filas):
    """Implementación anterior (todas las filas en memoria): el contrato a conservar.

    Única diferencia admitida: aquí el coste por alias se redondeaba fila a
    fila; la agregación SQL lo redondea una sola vez sobre la suma (por eso
    se compara con tolerancia de 1e-6).
    """
    total_reqs = len(filas)
    cached_reqs = sum(1 for f in filas if f[4])
    tokens_in = sum(int(f[1]) for f in filas)
    tokens_out = sum(int(f[2]) for f in filas)
    por_alias: dict[str, dict[str, int | float]] = {}
    for alias, t_in, t_out, coste, cached in filas:
        item = por_alias.setdefault(
            alias,
            {"requests": 0, "cached_requests": 0, "tokens_in": 0, "tokens_out": 0, "cost_eur": 0.0},
        )
        item["requests"] = int(item["requests"]) + 1
        if cached:
            item["cached_requests"] = int(item["cached_requests"]) + 1
        item["tokens_in"] = int(item["tokens_in"]) + int(t_in)
        item["tokens_out"] = int(item["tokens_out"]) + int(t_out)
        item["cost_eur"] = round(float(item["cost_eur"]) + float(coste), 6)
    return {
        "requests": total_reqs,
        "cached_requests": cached_reqs,
        "cached_ratio": round(cached_reqs / total_reqs, 4) if total_reqs else 0.0,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "by_alias": dict(sorted(por_alias.items())),
    }


def _key_id(app, name: str) -> int:
    with app.state.session_factory() as session:
        return session.query(ApiKey).filter(ApiKey.name == name).one().id


def _insertar(app, key_id: int, filas, ts=None) -> None:
    with app.state.session_factory() as session:
        for alias, t_in, t_out, coste, cached in filas:
            extra = {"ts": ts} if ts is not None else {}
            session.add(
                Usage(
                    key_id=key_id, alias=alias, backend="backend-x", model="model-x",
                    tokens_in=t_in, tokens_out=t_out, cost_eur=coste, latency_ms=1.0,
                    cached=cached, **extra,
                )
            )
        session.commit()


def _resumen(app, key_id: int) -> dict:
    with app.state.session_factory() as session:
        return key_usage_summary(session, key_id)


def test_la_agregacion_sql_coincide_con_la_suma_en_python(app):
    crear_clave(app, name="agregada")
    crear_clave(app, name="vecina")
    key_id = _key_id(app, "agregada")
    _insertar(app, key_id, MUESTRA)
    # Ruido que no debe contarse: otra clave y un evento del mes anterior.
    _insertar(app, _key_id(app, "vecina"), [("fast", 999, 999, 9.0, False)])
    justo_antes_del_mes = month_start().replace(tzinfo=None) - timedelta(seconds=1)
    _insertar(app, key_id, [("fast", 999, 999, 9.0, True)], ts=justo_antes_del_mes)

    obtenido = _resumen(app, key_id)
    esperado = _resumen_en_python(MUESTRA)

    assert obtenido["period_start"] == month_start().date().isoformat()
    for campo in ("requests", "cached_requests", "cached_ratio", "tokens_in", "tokens_out"):
        assert obtenido[campo] == esperado[campo], campo
    assert list(obtenido["by_alias"]) == list(esperado["by_alias"]) == ["Zeta", "embed", "fast", "smart", "ñandú"]
    for alias, item in esperado["by_alias"].items():
        for campo in ("requests", "cached_requests", "tokens_in", "tokens_out"):
            assert obtenido["by_alias"][alias][campo] == item[campo], (alias, campo)
        assert obtenido["by_alias"][alias]["cost_eur"] == pytest.approx(item["cost_eur"], abs=1e-6)
    assert obtenido["by_alias"]["smart"] == {
        "requests": 3, "cached_requests": 2, "tokens_in": 500, "tokens_out": 200, "cost_eur": 1.8,
    }


def test_sin_filas_devuelve_ceros_y_desglose_vacio(app):
    crear_clave(app, name="vacia")
    assert _resumen(app, _key_id(app, "vacia")) == {
        "period_start": month_start().date().isoformat(),
        "requests": 0,
        "cached_requests": 0,
        "cached_ratio": 0.0,
        "tokens_in": 0,
        "tokens_out": 0,
        "by_alias": {},
    } == {"period_start": month_start().date().isoformat(), **_resumen_en_python([])}


def test_agrega_en_sql_sin_traer_las_filas(app):
    """Una única consulta con GROUP BY: la BD devuelve una fila por alias, no por evento."""
    crear_clave(app, name="pesada")
    key_id = _key_id(app, "pesada")
    _insertar(app, key_id, MUESTRA * 20)

    sentencias: list[str] = []

    def _captura(conn, cursor, statement, parameters, context, executemany):
        sentencias.append(statement)

    with app.state.session_factory() as session:
        engine = session.get_bind()
        event.listen(engine, "before_cursor_execute", _captura)
        try:
            resumen = key_usage_summary(session, key_id)
        finally:
            event.remove(engine, "before_cursor_execute", _captura)

    consultas = [s for s in sentencias if "FROM usage" in s]
    assert len(consultas) == 1
    assert "GROUP BY usage.alias" in consultas[0]
    assert "count(*)" in consultas[0].lower()
    assert resumen["requests"] == len(MUESTRA) * 20
    assert resumen["by_alias"]["fast"]["requests"] == 60
