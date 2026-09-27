#!/usr/bin/env python3
"""CLI para actualizar o deshabilitar una API key de InferaGate.

Ejemplos:

    python scripts/update_key.py --key-id 3 --budget 50
    python scripts/update_key.py --key-id 3 --pii-mode block --injection-mode block
    python scripts/update_key.py --key-id 3 --disable
"""

from __future__ import annotations

import argparse

from inferagate.db import ApiKey, ensure_schema, make_engine, make_session_factory
from inferagate.settings import Settings


def update_key(
    key_id: int,
    *,
    budget: float | None = None,
    pii_mode: str | None = None,
    injection_mode: str | None = None,
    disabled: bool | None = None,
    settings: Settings | None = None,
) -> ApiKey:
    """Actualiza los campos indicados y devuelve el registro.

    Lanza ValueError si la clave no existe.
    """
    settings = settings or Settings()
    engine = make_engine(settings.database_url)
    ensure_schema(engine, auto_create=settings.db_auto_create)
    session_factory = make_session_factory(engine)

    with session_factory() as session:
        registro = session.get(ApiKey, key_id)
        if registro is None:
            raise ValueError(f"no existe ninguna API key con id {key_id}")
        if budget is not None:
            registro.monthly_budget_eur = budget
        if pii_mode is not None:
            registro.pii_mode = pii_mode
        if injection_mode is not None:
            registro.injection_mode = injection_mode
        if disabled is not None:
            registro.disabled = disabled
        session.commit()
        return registro


def main() -> None:
    parser = argparse.ArgumentParser(description="Actualizar una API key de InferaGate")
    parser.add_argument("--key-id", type=int, required=True, help="Id de la clave (list_keys.py)")
    parser.add_argument("--budget", type=float, default=None, help="Nuevo presupuesto €/mes")
    parser.add_argument("--pii-mode", choices=["off", "mask", "block"], default=None)
    parser.add_argument("--injection-mode", choices=["off", "log", "block"], default=None)
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument("--disable", action="store_true", help="Deshabilita la clave (401)")
    grupo.add_argument("--enable", action="store_true", help="Rehabilita la clave")
    args = parser.parse_args()

    disabled = True if args.disable else (False if args.enable else None)
    if all(v is None for v in (args.budget, args.pii_mode, args.injection_mode, disabled)):
        parser.error(
            "nada que actualizar: indica --budget, --pii-mode, --injection-mode, "
            "--disable o --enable"
        )

    try:
        registro = update_key(
            args.key_id,
            budget=args.budget,
            pii_mode=args.pii_mode,
            injection_mode=args.injection_mode,
            disabled=disabled,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    print(
        f"API key {registro.id} actualizada: nombre={registro.name} "
        f"presupuesto={registro.monthly_budget_eur:.2f} €/mes "
        f"pii={registro.pii_mode} injection={registro.injection_mode} "
        f"{'DESHABILITADA' if registro.disabled else 'activa'}"
    )


if __name__ == "__main__":
    main()
