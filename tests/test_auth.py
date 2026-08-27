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
