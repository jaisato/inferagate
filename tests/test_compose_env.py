"""Ajustes del gateway que tienen que llegar al contenedor de compose.

El contenedor no lee `.env`: compose lo usa para interpolar `compose.yaml` y la
imagen no lo copia. Un ajuste documentado en `.env.example` solo hace algo en el
stack desplegado si el `environment` del gateway lo pasa.

`compose.yaml` los pasa sin valor (`IG_X:`): Compose le da al contenedor el del
entorno o el de `.env` si la variable está definida y, si no lo está, no llega y
manda el valor por defecto de `Settings`. Así los valores por defecto están en un
solo sitio. No se usa `env_file`, que metería en el gateway las contraseñas de
Postgres, Redis y Grafana.

Lo mismo vale para las variables que no lee `Settings` sino el entrypoint de la
imagen (`IG_RUN_MIGRATIONS`): se pasan igual, y aquí se declaran aparte.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

from inferagate.settings import Settings

RAIZ = Path(__file__).resolve().parents[1]

# Las fija compose.yaml porque dentro del stack valen otra cosa que en
# .env.example, donde están las de ejecutar el gateway sin Docker.
FIJADAS_POR_COMPOSE = {
    "IG_DATABASE_URL": "PostgreSQL del stack, con la contraseña de .env",
    "IG_REDIS_URL": "Redis del stack, con la contraseña de .env",
    "IG_QDRANT_URL": "Qdrant del stack (perfil semantic)",
    "IG_MODELS_CONFIG_PATH": "ruta dentro de la imagen (volumen ./config)",
    "IG_PRICES_CONFIG_PATH": "ruta dentro de la imagen (volumen ./config)",
}

# Variables IG_ de .env.example que no se pasan al gateway, con su motivo.
NO_SE_PASAN = {
    "IG_BIND_ADDRESS": "la usa compose.yaml para publicar el puerto 8000 en el host; "
    "el gateway no la lee",
}

# Variables IG_ que se pasan al contenedor y no son un ajuste de Settings: las lee
# scripts/entrypoint.sh antes de arrancar el gateway. Sin pasarlas, ponerlas en .env
# no hacía nada en el stack.
LEE_EL_ENTRYPOINT = {
    "IG_RUN_MIGRATIONS": "`false` salta `alembic upgrade head` (migra otro proceso, o "
    "hay varias réplicas)",
}


def _entorno_del_gateway() -> dict[str, object]:
    compose = yaml.safe_load((RAIZ / "compose.yaml").read_text(encoding="utf-8"))
    entorno = compose["services"]["gateway"]["environment"]
    assert isinstance(entorno, dict), "el environment del gateway debe ser un mapa"
    return {nombre: valor for nombre, valor in entorno.items() if nombre.startswith("IG_")}


def _sin_valor() -> set[str]:
    return {nombre for nombre, valor in _entorno_del_gateway().items() if valor is None}


def _env_example() -> str:
    return (RAIZ / ".env.example").read_text(encoding="utf-8")


def _campo(variable: str) -> str:
    return variable.removeprefix("IG_").lower()


def test_cada_ajuste_documentado_llega_al_gateway_o_tiene_su_excepcion():
    # Documentada: aparece como `IG_X=` en .env.example, también en un comentario
    documentadas = set(re.findall(r"\b(IG_[A-Z0-9_]+)=", _env_example()))
    pasadas = set(_entorno_del_gateway())

    sin_pasar = documentadas - pasadas - set(NO_SE_PASAN)
    assert not sin_pasar, (
        f"compose.yaml no pasa al gateway {sorted(sin_pasar)}: en el stack desplegado no "
        "harían nada. Añádelas a su `environment` (sin valor) o a NO_SE_PASAN con el motivo"
    )
    # La lista de excepciones no se queda vieja
    assert set(NO_SE_PASAN) <= documentadas - pasadas


def test_todo_lo_que_se_pasa_lo_lee_settings_o_el_entrypoint():
    desconocidas = sorted(
        variable
        for variable in _entorno_del_gateway()
        if _campo(variable) not in Settings.model_fields and variable not in LEE_EL_ENTRYPOINT
    )
    assert not desconocidas, (
        f"compose.yaml pasa variables que no lee nadie: {desconocidas}. O son un campo de "
        "Settings o van en LEE_EL_ENTRYPOINT"
    )


def test_las_variables_del_entrypoint_llegan_al_contenedor_y_el_entrypoint_las_lee():
    entrypoint = (RAIZ / "scripts" / "entrypoint.sh").read_text(encoding="utf-8")
    codigo = "\n".join(
        linea for linea in entrypoint.splitlines() if not linea.lstrip().startswith("#")
    )

    for variable in LEE_EL_ENTRYPOINT:
        assert variable in _sin_valor(), f"compose.yaml no pasa {variable} al gateway"
        assert f"${{{variable}" in codigo, f"scripts/entrypoint.sh no lee {variable}"
        # Si fuese un campo de Settings no haría falta declararla aquí
        assert _campo(variable) not in Settings.model_fields


def test_los_ajustes_se_pasan_sin_valor_y_sin_repetir_el_de_settings():
    """Un solo mecanismo: nada de `${IG_X:-valor}`, que duplica el valor por defecto."""
    entorno = _entorno_del_gateway()
    con_valor = {nombre for nombre, valor in entorno.items() if valor is not None}

    assert con_valor == set(FIJADAS_POR_COMPOSE)


def test_copiar_env_example_a_env_no_cambia_ningun_ajuste(monkeypatch):
    """`cp .env.example .env` es el primer paso del README, y ahora esos valores llegan
    al gateway: tienen que ser los que Settings trae por defecto."""
    for nombre in [n for n in os.environ if n.startswith("IG_")]:
        monkeypatch.delenv(nombre)
    por_defecto = Settings(_env_file=None)

    ejemplo = dict(re.findall(r"^(IG_[A-Z0-9_]+)=(.*)$", _env_example(), flags=re.MULTILINE))
    pasadas = _sin_valor() - set(LEE_EL_ENTRYPOINT)  # los ajustes de Settings
    assert pasadas <= set(ejemplo)
    for nombre in pasadas:
        monkeypatch.setenv(nombre, ejemplo[nombre].strip())

    assert Settings(_env_file=None) == por_defecto


def test_la_imagen_no_fija_ningun_ajuste_que_compose_pasa_sin_valor():
    """Una variable sin valor que no está definida se QUITA del contenedor, también si
    la traía la imagen con ENV: se perdería el valor del Dockerfile."""
    dockerfile = (RAIZ / "Dockerfile").read_text(encoding="utf-8")
    sin_comentarios = "\n".join(
        linea for linea in dockerfile.splitlines() if not linea.lstrip().startswith("#")
    )
    de_la_imagen = set(re.findall(r"\b(IG_[A-Z0-9_]+)=", sin_comentarios))

    assert de_la_imagen  # el Dockerfile fija las rutas de configuración
    assert not de_la_imagen & _sin_valor()
