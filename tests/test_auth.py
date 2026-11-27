"""Autenticación Bearer y presupuesto mensual (corte suave y duro)."""

import respx
from httpx import Response

from inferagate.db import Usage
from tests.conftest import chat_response, crear_clave


async def test_sin_api_key_devuelve_401(client):
    r = await client.post("/v1/chat/completions", json={"model": "fast", "messages": []})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "missing_api_key"


async def test_api_key_invalida_devuelve_401(client):
    r = await client.post(
        "/v1/chat/completions",
        json={"model": "fast", "messages": []},
        headers={"Authorization": "Bearer ig-no-existe"},
    )
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


async def test_api_key_deshabilitada_devuelve_401(app, client):
    clave = crear_clave(app, name="apagada", disabled=True)
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 401


async def test_presupuesto_agotado_devuelve_429(app, client):
    clave = crear_clave(app, name="pobre", budget=1.0)
    with app.state.session_factory() as session:
        from inferagate.db import ApiKey

        key_id = session.query(ApiKey).filter(ApiKey.name == "pobre").one().id
        session.add(Usage(key_id=key_id, alias="fast", backend="backend-a",
                          model="model-a", tokens_in=10, tokens_out=10,
                          cost_eur=1.5, latency_ms=100.0))
        session.commit()
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "budget_exhausted"


async def test_aviso_al_80_por_ciento_en_cabecera(app, client):
    clave = crear_clave(app, name="casi", budget=10.0)
    with app.state.session_factory() as session:
        from inferagate.db import ApiKey

        key_id = session.query(ApiKey).filter(ApiKey.name == "casi").one().id
        session.add(Usage(key_id=key_id, alias="fast", backend="backend-a",
                          model="model-a", tokens_in=10, tokens_out=10,
                          cost_eur=8.5, latency_ms=100.0))
        session.commit()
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
    assert r.headers.get("x-inferagate-budget-warning") == "85%"


async def test_health_y_metrics_no_requieren_clave(client):
    assert (await client.get("/health")).status_code == 200
    assert (await client.get("/metrics")).status_code == 200


async def test_usage_endpoint_devuelve_saldo_desglose_y_funciona_con_presupuesto_agotado(
    app, client
):
    clave = crear_clave(app, name="equipo-datos", budget=2.0)
    with app.state.session_factory() as session:
        from inferagate.db import ApiKey

        key_id = session.query(ApiKey).filter(ApiKey.name == "equipo-datos").one().id
        session.add_all(
            [
                Usage(
                    key_id=key_id,
                    alias="fast",
                    backend="backend-a",
                    model="model-a",
                    tokens_in=100,
                    tokens_out=50,
                    cost_eur=0.5,
                    latency_ms=80.0,
                    cached=False,
                ),
                Usage(
                    key_id=key_id,
                    alias="fast",
                    backend="cache:exact",
                    model="model-a",
                    tokens_in=0,
                    tokens_out=0,
                    cost_eur=0.0,
                    latency_ms=2.0,
                    cached=True,
                ),
            ]
        )
        session.commit()

    r = await client.get("/v1/usage", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "usage_summary"
    assert body["key_name"] == "equipo-datos"
    assert body["monthly_budget_eur"] == 2.0
    assert body["spent_eur"] == 0.5
    assert body["remaining_eur"] == 1.5
    assert body["exhausted"] is False
    assert body["requests"] == 2
    assert body["cached_requests"] == 1
    assert body["cached_ratio"] == 0.5
    assert body["tokens_in"] == 100
    assert body["tokens_out"] == 50
    assert body["by_alias"]["fast"]["requests"] == 2
    assert body["by_alias"]["fast"]["cached_requests"] == 1

    # Aunque supere el presupuesto y /v1/models devuelva 429, /v1/usage sigue accesible
    with app.state.session_factory() as session:
        session.add(
            Usage(
                key_id=key_id,
                alias="smart",
                backend="backend-b",
                model="model-b",
                tokens_in=500,
                tokens_out=200,
                cost_eur=1.8,
                latency_ms=150.0,
                cached=False,
            )
        )
        session.commit()

    assert (await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})).status_code == 429
    r_agotado = await client.get("/v1/usage", headers={"Authorization": f"Bearer {clave}"})
    assert r_agotado.status_code == 200
    agotado = r_agotado.json()
    assert agotado["exhausted"] is True
    assert agotado["remaining_eur"] == 0.0
    assert agotado["spent_eur"] == 2.3
    assert set(agotado["by_alias"]) == {"fast", "smart"}


async def test_usage_endpoint_agrega_solo_el_mes_y_la_clave_propios(app, client):
    """Agregado en BD: filas de otras claves o del mes anterior no cuentan, y el
    coste por alias se redondea sobre la suma (no fila a fila)."""
    from datetime import timedelta

    from inferagate.db import ApiKey, month_start

    clave = crear_clave(app, name="propia", budget=0.0)
    crear_clave(app, name="ajena", budget=0.0)
    mes_anterior = month_start().replace(tzinfo=None) - timedelta(days=1)
    with app.state.session_factory() as session:
        ids = {k.name: k.id for k in session.query(ApiKey).all()}

        def fila(key_id, alias, coste, cached=False, ts=None):
            extra = {"ts": ts} if ts is not None else {}
            return Usage(
                key_id=key_id, alias=alias, backend="b", model="m", tokens_in=3,
                tokens_out=2, cost_eur=coste, latency_ms=1.0, cached=cached, **extra,
            )

        session.add_all(
            [fila(ids["propia"], "fast", 0.0000004) for _ in range(10)]
            + [fila(ids["propia"], "smart", 0.25, cached=True)]
            + [fila(ids["ajena"], "fast", 9.0)]
            + [fila(ids["propia"], "fast", 7.0, ts=mes_anterior)]
        )
        session.commit()

    r = await client.get("/v1/usage", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 200
    body = r.json()
    assert body["remaining_eur"] is None  # sin límite
    assert body["requests"] == 11
    assert body["cached_requests"] == 1
    assert body["tokens_in"] == 33
    assert body["tokens_out"] == 22
    assert list(body["by_alias"]) == ["fast", "smart"]
    # 10 × 0,0000004 = 0,000004: redondeando fila a fila daba 0.
    assert body["by_alias"]["fast"] == {
        "requests": 10, "cached_requests": 0, "tokens_in": 30, "tokens_out": 20,
        "cost_eur": 0.000004,
    }
    assert body["by_alias"]["smart"]["cached_requests"] == 1


async def test_v1_exige_clave_tambien_con_root_path(app):
    """Con `uvicorn --root-path /gw`, `scope["path"]` lleva el prefijo y
    Starlette lo quita al enrutar: el middleware tiene que comparar igual."""
    from httpx import ASGITransport, AsyncClient

    clave = crear_clave(app, name="con-prefijo")
    transport = ASGITransport(app=app, root_path="/gw")
    async with AsyncClient(transport=transport, base_url="http://gateway.test") as c:
        assert (await c.get("/gw/v1/models")).status_code == 401
        r = await c.post("/gw/v1/chat/completions", json={"model": "fast", "messages": []})
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "missing_api_key"
        r = await c.get("/gw/v1/models", headers={"Authorization": f"Bearer {clave}"})
        assert r.status_code == 200
        assert (await c.get("/gw/health")).status_code == 200  # fuera de /v1, sin clave
