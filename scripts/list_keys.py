#!/usr/bin/env python3
"""CLI para listar las API keys de InferaGate.

Con `--show-spend` añade el gasto del mes en curso y el ratio sobre el
presupuesto (consulta la tabla usage). Ejemplos:

    python scripts/list_keys.py
    python scripts/list_keys.py --show-spend
"""

from __future__ import annotations

import argparse

from inferagate.db import (
    ApiKey,
    ensure_schema,
    make_engine,
    make_session_factory,
    monthly_spend_eur,
)
from inferagate.settings import Settings


def render_keys(settings: Settings | None = None, show_spend: bool = False) -> str:
    """Tabla markdown con las claves; con show_spend añade gasto mensual y ratio."""
    settings = settings or Settings()
    engine = make_engine(settings.database_url)
    ensure_schema(engine, auto_create=settings.db_auto_create)
    session_factory = make_session_factory(engine)

    with session_factory() as session:
        claves = session.query(ApiKey).order_by(ApiKey.id).all()
        if not claves:
            return "No hay API keys registradas."

        cabecera = ["id", "nombre", "presupuesto €"]
        if show_spend:
            cabecera += ["gasto mes €", "ratio"]
        cabecera += ["estado", "creada"]

        filas = []
        for clave in claves:
            fila = [str(clave.id), clave.name, f"{clave.monthly_budget_eur:.2f}"]
            if show_spend:
                gasto = monthly_spend_eur(session, clave.id)
                presupuesto = clave.monthly_budget_eur or 0.0
                ratio = (gasto / presupuesto) if presupuesto > 0 else 0.0
                fila += [f"{gasto:.4f}", f"{ratio:.0%}"]
            fila += [
                "deshabilitada" if clave.disabled else "activa",
                clave.created_at.strftime("%Y-%m-%d"),
            ]
            filas.append(fila)

    lineas = [
        "| " + " | ".join(cabecera) + " |",
        "|---" * len(cabecera) + "|",
    ]
    lineas += ["| " + " | ".join(fila) + " |" for fila in filas]
    return "\n".join(lineas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Listar las API keys de InferaGate")
    parser.add_argument(
        "--show-spend", action="store_true",
        help="Añade el gasto del mes en curso y el ratio sobre el presupuesto",
    )
    args = parser.parse_args()
    print(render_keys(show_spend=args.show_spend))


if __name__ == "__main__":
    main()
