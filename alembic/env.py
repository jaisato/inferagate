"""Entorno Alembic: la URL se resuelve desde IG_DATABASE_URL (settings).

El metadata objetivo es el de los modelos del gateway, de modo que
`alembic revision --autogenerate` detecta cambios de esquema y
`alembic check` valida que BD y modelos están alineados.
"""

from __future__ import annotations

from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool

from alembic import context
from inferagate.db import Base
from inferagate.settings import Settings

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _url() -> str:
    """URL de conexión: IG_DATABASE_URL (entorno o .env), como el gateway."""
    return Settings().database_url


def run_migrations_offline() -> None:
    """Modo offline: emite el SQL sin conectar (alembic upgrade --sql)."""
    context.configure(
        url=_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Modo online: conecta y aplica las migraciones."""
    seccion = config.get_section(config.config_ini_section, {}) or {}
    seccion["sqlalchemy.url"] = _url()
    connectable = engine_from_config(seccion, prefix="sqlalchemy.", poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
