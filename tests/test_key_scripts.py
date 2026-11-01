"""CLI de gestión de claves: crear, listar, actualizar y deshabilitar sin SQL."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from inferagate.auth.middleware import hash_key
from inferagate.db import ApiKey, Usage, make_engine, make_session_factory
from tests.conftest import crear_clave

_RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_RAIZ / "scripts"))
import list_keys  # noqa: E402  (import del CLI tras ajustar sys.path)
import update_key as update_key_cli  # noqa: E402
from create_key import create_key  # noqa: E402


def _key_id(app, name: str) -> int:
    with app.state.session_factory() as session:
        return session.query(ApiKey).filter(ApiKey.name == name).one().id


def test_list_keys_shows_spend_and_ratio(app, test_settings):
    crear_clave(app, name="listada", budget=10.0)
    key_id = _key_id(app, "listada")
    with app.state.session_factory() as session:
        session.add(Usage(key_id=key_id, alias="fast", backend="backend-a",
                          model="model-a", tokens_in=10, tokens_out=10,
                          cost_eur=2.5, latency_ms=100.0))
        session.commit()

    texto = list_keys.render_keys(settings=test_settings, show_spend=True)
    assert "listada" in texto
    assert "10.00" in texto  # presupuesto
    assert "2.5000" in texto  # gasto del mes
    assert "25%" in texto  # ratio
    assert "activa" in texto

    # Sin --show-spend no se consultan ni muestran gasto/ratio.
    sin_gasto = list_keys.render_keys(settings=test_settings, show_spend=False)
    assert "gasto mes" not in sin_gasto


def test_update_key_changes_budget_and_modes(app, test_settings):
    crear_clave(app, name="mutable", budget=10.0)
    key_id = _key_id(app, "mutable")

    update_key_cli.update_key(
        key_id, budget=25.0, pii_mode="block", injection_mode="block", settings=test_settings
    )

    with app.state.session_factory() as session:
        registro = session.get(ApiKey, key_id)
    assert registro.monthly_budget_eur == 25.0
    assert registro.pii_mode == "block"
    assert registro.injection_mode == "block"
    assert registro.disabled is False


async def test_disable_key_via_cli_blocks_requests(app, client, test_settings):
    clave = crear_clave(app, name="apagable")
    cabeceras = {"Authorization": f"Bearer {clave}"}
    assert (await client.get("/v1/models", headers=cabeceras)).status_code == 200

    update_key_cli.update_key(_key_id(app, "apagable"), disabled=True, settings=test_settings)

    r = await client.get("/v1/models", headers=cabeceras)
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


def test_create_key_stores_hash_and_modes(test_settings):
    clave = create_key("creada-cli", 7.5, "block", "block", settings=test_settings)
    assert clave.startswith("ig-")

    factory = make_session_factory(make_engine(test_settings.database_url))
    with factory() as session:
        registro = session.query(ApiKey).filter(ApiKey.name == "creada-cli").one()
    assert registro.key_hash == hash_key(clave)
    assert registro.monthly_budget_eur == 7.5
    assert registro.pii_mode == "block"
    assert registro.injection_mode == "block"


def test_update_key_unknown_id_fails_cleanly(test_settings):
    create_key("existente", 5.0, settings=test_settings)  # inicializa la BD
    with pytest.raises(ValueError, match="no existe"):
        update_key_cli.update_key(9999, budget=1.0, settings=test_settings)


def test_seed_demo_prints_usage_and_chat_examples(test_settings, monkeypatch, capsys):
    import seed_demo

    monkeypatch.setattr(seed_demo, "Settings", lambda: test_settings)
    monkeypatch.setattr(sys, "argv", ["seed_demo.py", "--base-url", "http://gw.local"])

    seed_demo.main()

    out = capsys.readouterr().out
    assert "http://gw.local/v1/usage" in out
    assert "http://gw.local/v1/chat/completions" in out
