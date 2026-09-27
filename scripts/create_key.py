#!/usr/bin/env python3
"""CLI para crear API keys de InferaGate.

La clave en claro se muestra UNA sola vez; en base de datos solo queda el
hash SHA-256. Ejemplos:

    python scripts/create_key.py --name equipo-rag --budget 25
    python scripts/create_key.py --name demo --pii-mode block --injection-mode block
"""

from __future__ import annotations

import argparse
import secrets

from inferagate.auth.middleware import hash_key
from inferagate.db import ApiKey, ensure_schema, make_engine, make_session_factory
from inferagate.settings import Settings


def create_key(
    name: str,
    budget: float,
    pii_mode: str = "mask",
    injection_mode: str = "log",
    settings: Settings | None = None,
) -> str:
    """Crea la clave y devuelve el valor en claro (solo para mostrarlo)."""
    settings = settings or Settings()
    engine = make_engine(settings.database_url)
    ensure_schema(engine, auto_create=settings.db_auto_create)
    session_factory = make_session_factory(engine)

    clave = "ig-" + secrets.token_urlsafe(32)
    with session_factory() as session:
        session.add(
            ApiKey(
                key_hash=hash_key(clave),
                name=name,
                monthly_budget_eur=budget,
                pii_mode=pii_mode,
                injection_mode=injection_mode,
            )
        )
        session.commit()
    return clave


def main() -> None:
    parser = argparse.ArgumentParser(description="Crear una API key de InferaGate")
    parser.add_argument("--name", required=True, help="Nombre identificativo de la clave")
    parser.add_argument(
        "--budget", type=float, default=None,
        help="Presupuesto mensual en € (por defecto IG_DEFAULT_MONTHLY_BUDGET_EUR)",
    )
    parser.add_argument("--pii-mode", choices=["off", "mask", "block"], default="mask")
    parser.add_argument("--injection-mode", choices=["off", "log", "block"], default="log")
    args = parser.parse_args()

    settings = Settings()
    budget = args.budget if args.budget is not None else settings.default_monthly_budget_eur
    clave = create_key(args.name, budget, args.pii_mode, args.injection_mode, settings)

    print("API key creada (guárdala ahora; no se puede recuperar):")
    print(f"  {clave}")
    print(f"  nombre={args.name} presupuesto={budget:.2f} €/mes "
          f"pii={args.pii_mode} injection={args.injection_mode}")


if __name__ == "__main__":
    main()
