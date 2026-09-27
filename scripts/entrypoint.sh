#!/bin/sh
# Entrypoint del contenedor: aplica las migraciones Alembic y arranca el
# comando (por defecto uvicorn). El gateway no crea tablas por sí mismo
# (IG_DB_AUTO_CREATE es solo para dev), así que sin este paso se negaría a
# arrancar sobre una BD vacía.
#
#   IG_RUN_MIGRATIONS=false  → salta `alembic upgrade head` (p. ej. cuando
#                              otro proceso/job ya migra y hay varias réplicas)
set -eu

if [ "${IG_RUN_MIGRATIONS:-true}" = "true" ]; then
    echo "[entrypoint] alembic upgrade head"
    alembic upgrade head
fi

exec "$@"
