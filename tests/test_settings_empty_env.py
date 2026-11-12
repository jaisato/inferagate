"""Ajustes definidos vacíos (`IG_X=`): cuáles valen su valor por defecto y cuáles no.

`compose.yaml` le pasa al gateway los ajustes de `.env` tal cual, así que uno que se
deja vacío llega como cadena vacía. Una cadena vacía no es un número ni un booleano
y el gateway no arrancaba. En esos ajustes vacío vale ahora lo mismo que no ponerlo.
En los de texto la cadena vacía es un valor y se deja como estaba.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
import yaml
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from inferagate.app import create_app
from inferagate.settings import Settings

RAIZ = Path(__file__).resolve().parents[1]
DE_TEXTO = sorted(n for n, campo in Settings.model_fields.items() if campo.annotation is str)
NO_DE_TEXTO = sorted(set(Settings.model_fields) - set(DE_TEXTO))


def _variable(campo: str) -> str:
    return f"IG_{campo.upper()}"


@pytest.fixture(autouse=True)
def _sin_ajustes_en_el_entorno(monkeypatch):
    for nombre in [n for n in os.environ if n.startswith("IG_")]:
        monkeypatch.delenv(nombre)


def test_hay_ajustes_de_cada_tipo():
    """Lo que se prueba abajo cubre los cuatro tipos que no son texto."""
    tipos = {Settings.model_fields[campo].annotation for campo in NO_DE_TEXTO}
    assert {bool, int, float} <= tipos
    assert any(re.match(r"typing\.Literal\[", str(tipo)) for tipo in tipos)
    assert "redis_url" in DE_TEXTO and "database_url" in DE_TEXTO


@pytest.mark.parametrize("campo", NO_DE_TEXTO)
def test_un_ajuste_que_no_es_de_texto_definido_vacio_vale_su_valor_por_defecto(campo, monkeypatch):
    por_defecto = Settings(_env_file=None)
    monkeypatch.setenv(_variable(campo), "")

    assert Settings(_env_file=None) == por_defecto


def test_todos_los_ajustes_que_pasa_compose_definidos_vacios(monkeypatch):
    """Un `.env` con todas las variables del stack sin rellenar: el gateway arrancaba
    solo si ninguna era un número o un booleano."""
    compose = yaml.safe_load((RAIZ / "compose.yaml").read_text(encoding="utf-8"))
    sin_valor = [
        nombre
        for nombre, valor in compose["services"]["gateway"]["environment"].items()
        if nombre.startswith("IG_") and valor is None
    ]
    assert len(sin_valor) > 20
    por_defecto = Settings(_env_file=None)
    for nombre in sin_valor:
        monkeypatch.setenv(nombre, "")

    ajustes = Settings(_env_file=None)

    for campo in NO_DE_TEXTO:
        assert getattr(ajustes, campo) == getattr(por_defecto, campo), campo


def test_tambien_si_estan_vacios_en_el_fichero_env(tmp_path):
    """Sin Docker los ajustes se leen de `.env`, no del entorno."""
    fichero = tmp_path / ".env"
    fichero.write_text("".join(f"{_variable(c)}=\n" for c in NO_DE_TEXTO), encoding="utf-8")

    assert Settings(_env_file=fichero) == Settings(_env_file=None)


@pytest.mark.parametrize("campo", DE_TEXTO)
def test_un_ajuste_de_texto_definido_vacio_se_queda_vacio(campo, monkeypatch):
    """En un texto la cadena vacía es un valor, y no se cambia por el de por defecto:
    `IG_REDIS_URL=` arranca sin Redis, e `IG_DATABASE_URL=` no arranca, que es mejor
    que usar SQLite sin avisar."""
    monkeypatch.setenv(_variable(campo), "")

    assert getattr(Settings(_env_file=None), campo) == ""


@pytest.mark.parametrize(
    ("variable", "valor"),
    [
        ("IG_CACHE_TTL_SECONDS", "una hora"),
        ("IG_DEBUG", "quizá"),
        ("IG_BUDGET_INJECTED_LIMIT_PARAM", "max"),
        ("IG_HTTP_MAX_CONNECTIONS", "0"),
        ("IG_PII_DEFAULT_MODE", "log"),
        ("IG_INJECTION_DEFAULT_MODE", "mask"),
    ],
)
def test_un_valor_que_no_vale_sigue_sin_dejar_arrancar(variable, valor, monkeypatch):
    monkeypatch.setenv(variable, valor)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_validar_algo_que_no_es_un_diccionario_sigue_siendo_un_error_de_validacion():
    with pytest.raises(ValidationError):
        Settings.model_validate("IG_DEBUG=")


async def test_el_gateway_arranca_con_los_ajustes_vacios(test_settings, dummy_redis, monkeypatch):
    # Lo imprescindible para arrancar en un test (base de datos y configuración)...
    monkeypatch.setenv("IG_DATABASE_URL", test_settings.database_url)
    monkeypatch.setenv("IG_DB_AUTO_CREATE", "true")
    monkeypatch.setenv("IG_MODELS_CONFIG_PATH", test_settings.models_config_path)
    monkeypatch.setenv("IG_PRICES_CONFIG_PATH", test_settings.prices_config_path)
    # ... y todo lo demás que no es texto, vacío
    for campo in NO_DE_TEXTO:
        if campo != "db_auto_create":
            monkeypatch.setenv(_variable(campo), "")

    app = create_app(Settings(_env_file=None), redis_client=dummy_redis)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://gateway.test") as c:
        respuesta = await c.get("/health")
    assert respuesta.status_code == 200
    assert app.state.settings.cache_ttl_seconds == 3600
