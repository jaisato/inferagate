"""Los scripts que el README manda ejecutar dentro del contenedor están en la imagen.

El README crea las claves con `docker compose exec gateway python
scripts/create_key.py`, pero el Dockerfile solo copiaba `scripts/entrypoint.sh`: dentro
del contenedor no había `/app/scripts` y la orden fallaba con «No such file or
directory». Este test lee las órdenes del README y lo que el Dockerfile copia a
`/app/scripts/`, sin construir la imagen.
"""

from __future__ import annotations

import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def _scripts_que_el_readme_ejecuta_en_el_contenedor() -> set[str]:
    readme = (RAIZ / "README.md").read_text(encoding="utf-8")
    ordenes = re.findall(
        r"docker compose exec (?:-T )?gateway python (scripts/[\w./-]+\.py)", readme
    )
    return set(ordenes)


def _ficheros_que_la_imagen_lleva_en_scripts() -> set[str]:
    """Lo que copian a `/app/scripts/` los COPY de la etapa final del Dockerfile."""
    dockerfile = (RAIZ / "Dockerfile").read_text(encoding="utf-8")
    etapa_final = dockerfile[dockerfile.rindex("\nFROM ") :]
    assert re.search(r"^WORKDIR /app$", etapa_final, flags=re.MULTILINE)

    copiados: set[str] = set()
    for linea in etapa_final.splitlines():
        if not linea.startswith("COPY ") or "--from=" in linea:
            continue
        *origenes, destino = [parte for parte in linea.split()[1:] if not parte.startswith("--")]
        if destino not in ("./scripts/", "scripts/", "/app/scripts/"):
            continue
        for origen in origenes:
            copiados |= {str(f.relative_to(RAIZ)) for f in RAIZ.glob(origen) if f.is_file()}
    return copiados


def test_los_scripts_que_el_readme_ejecuta_en_el_contenedor_estan_en_la_imagen():
    en_el_readme = _scripts_que_el_readme_ejecuta_en_el_contenedor()
    assert "scripts/create_key.py" in en_el_readme  # la orden de crear una clave sigue ahí

    en_la_imagen = _ficheros_que_la_imagen_lleva_en_scripts()

    assert en_el_readme <= en_la_imagen, (
        f"el README manda ejecutar en el contenedor {sorted(en_el_readme - en_la_imagen)}, "
        "que el Dockerfile no copia a /app/scripts/"
    )


def test_a_scripts_de_la_imagen_solo_van_los_py_y_el_entrypoint_sigue_en_su_sitio():
    en_la_imagen = _ficheros_que_la_imagen_lleva_en_scripts()

    # Todos los CLI de scripts/ (crear, listar y cambiar claves van juntos), y nada más:
    # ni el entrypoint, que tiene su sitio, ni __pycache__
    assert en_la_imagen == {str(f.relative_to(RAIZ)) for f in (RAIZ / "scripts").glob("*.py")}

    dockerfile = (RAIZ / "Dockerfile").read_text(encoding="utf-8")
    assert "scripts/entrypoint.sh /app/entrypoint.sh" in dockerfile
    assert 'ENTRYPOINT ["/app/entrypoint.sh"]' in dockerfile
