"""Casos límite del presupuesto mensual: cortes exactos, frontera de mes,
ventana TOCTOU (gasto pendiente) y aviso de precios a cero en el arranque."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import respx
import yaml
from httpx import Response

from inferagate.config import load_prices_config
from inferagate.db import ApiKey, Usage
from tests.conftest import chat_response, crear_clave


def _key_id(app, name: str) -> int:
    with app.state.session_factory() as session:
        return session.query(ApiKey).filter(ApiKey.name == name).one().id


def _gastar(app, key_id: int, cost_eur: float, ts: datetime | None = None) -> None:
    """Inserta una fila de uso con el coste (y timestamp opcional) indicados."""
    with app.state.session_factory() as session:
        fila = Usage(key_id=key_id, alias="fast", backend="backend-a", model="model-a",
                     tokens_in=10, tokens_out=10, cost_eur=cost_eur, latency_ms=100.0)
        if ts is not None:
            fila.ts = ts
        session.add(fila)
        session.commit()


async def test_budget_exactly_100_percent_returns_429(app, client):
    clave = crear_clave(app, name="justa", budget=10.0)
    _gastar(app, _key_id(app, "justa"), 10.0)
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "budget_exhausted"


async def test_budget_99_percent_allows_request(app, client):
    clave = crear_clave(app, name="al-99", budget=10.0)
    _gastar(app, _key_id(app, "al-99"), 9.9)
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 200


async def test_budget_warning_at_exactly_80_percent(app, client):
    clave = crear_clave(app, name="al-80", budget=10.0)
    _gastar(app, _key_id(app, "al-80"), 8.0)
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 200
    assert r.headers.get("x-inferagate-budget-warning") == "80%"


async def test_budget_check_respects_month_boundary(app, client):
    clave = crear_clave(app, name="mes-pasado", budget=1.0)
    mes_anterior = (
        datetime.now(timezone.utc).replace(tzinfo=None).replace(day=1) - timedelta(days=1)
    )
    _gastar(app, _key_id(app, "mes-pasado"), 5.0, ts=mes_anterior)
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 200
    assert "x-inferagate-budget-warning" not in r.headers


async def test_concurrent_requests_do_not_exceed_budget(app, client):
    """El gasto pendiente (calculado pero aún no persistido) cuenta en el corte.

    Reproduce la ventana TOCTOU: una petición en vuelo ya conoce su coste pero
    la fila de uso todavía no está en BD; la siguiente petición debe ver ese
    coste igualmente y recibir 429.
    """
    clave = crear_clave(app, name="en-vuelo", budget=1.0)
    key_id = _key_id(app, "en-vuelo")

    app.state.pending_spend.add(key_id, 1.0)
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 429

    app.state.pending_spend.discard(key_id, 1.0)
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 200

    # Tras una petición real, el ledger queda equilibrado (add + discard).
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions",
            json={"model": "fast", "messages": [{"role": "user", "content": "hola"}]},
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    assert app.state.pending_spend.get(key_id) == 0.0


async def test_zero_price_default_warns_at_startup(tmp_path, caplog):
    con_aviso = tmp_path / "prices_cero.yaml"
    con_aviso.write_text(
        yaml.safe_dump({"default": {"input_eur_per_million": 0.0, "output_eur_per_million": 0.0}}),
        encoding="utf-8",
    )
    sin_aviso = tmp_path / "prices_ok.yaml"
    sin_aviso.write_text(
        yaml.safe_dump({"default": {"input_eur_per_million": 1.0, "output_eur_per_million": 2.0}}),
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING, logger="inferagate.config"):
        load_prices_config(con_aviso)
    assert any("precio por defecto a 0" in m for m in caplog.messages)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="inferagate.config"):
        load_prices_config(sin_aviso)
    assert caplog.messages == []
