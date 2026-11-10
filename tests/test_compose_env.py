"""Ajustes del gateway que tienen que llegar al contenedor de compose.

El contenedor no lee `.env`: compose lo usa solo para interpolar `compose.yaml`,
y la imagen no lo copia. Un ajuste documentado en `.env.example` que falte en el
`environment` del gateway no hace nada en el stack desplegado.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from inferagate.settings import Settings

RAIZ = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("campo", ["http_max_connections", "http_max_keepalive_connections"])
def test_compose_forwards_the_pool_setting_to_the_gateway(campo):
    compose = yaml.safe_load((RAIZ / "compose.yaml").read_text(encoding="utf-8"))
    variable = f"IG_{campo.upper()}"
    por_defecto = Settings.model_fields[campo].default

    # Sin la variable en .env, el contenedor se queda con el valor de Settings.
    esperado = f"${{{variable}:-{por_defecto}}}"
    assert compose["services"]["gateway"]["environment"].get(variable) == esperado


@pytest.mark.parametrize("campo", ["http_max_connections", "http_max_keepalive_connections"])
def test_env_example_documents_the_pool_setting(campo):
    lineas = (RAIZ / ".env.example").read_text(encoding="utf-8").splitlines()
    por_defecto = Settings.model_fields[campo].default

    assert f"IG_{campo.upper()}={por_defecto}" in lineas
