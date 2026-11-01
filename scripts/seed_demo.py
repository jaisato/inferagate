#!/usr/bin/env python3
"""Siembra una API key de demo y muestra comandos curl listos para probar.

    python scripts/seed_demo.py [--base-url http://localhost:8000]
"""

from __future__ import annotations

import argparse

from create_key import create_key  # mismo directorio scripts/  # noqa: I001
from inferagate.settings import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Sembrar clave demo de InferaGate")
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()

    settings = Settings()
    clave = create_key("demo", settings.default_monthly_budget_eur, settings=settings)
    base = args.base_url.rstrip("/")

    print("Clave demo creada. Pruebas listas para copiar y pegar:\n")
    print("# 1) Salud del gateway")
    print(f"curl -s {base}/health\n")
    print("# 2) Listar alias disponibles")
    print(f'curl -s {base}/v1/models -H "Authorization: Bearer {clave}"\n')
    print("# 3) Chat (no-stream)")
    print(
        f"""curl -s {base}/v1/chat/completions \\
  -H "Authorization: Bearer {clave}" -H "Content-Type: application/json" \\
  -d '{{"model": "cheap", "messages": [{{"role": "user", "content": "Hola"}}], \
       "temperature": 0}}'\n"""
    )
    print("# 4) Chat (streaming SSE)")
    print(
        f"""curl -N {base}/v1/chat/completions \\
  -H "Authorization: Bearer {clave}" -H "Content-Type: application/json" \\
  -d '{{"model": "cheap", "messages": [{{"role": "user", "content": "Cuenta hasta 5"}}], \
       "stream": true}}'\n"""
    )
    print("# 5) Con el SDK OpenAI de Python (sin cambios de código):")
    print(
        f"""python - <<'PY'
from openai import OpenAI
client = OpenAI(base_url="{base}/v1", api_key="{clave}")
r = client.chat.completions.create(model="cheap",
    messages=[{{"role": "user", "content": "Dame un haiku sobre gateways"}}])
print(r.choices[0].message.content)
PY\n"""
    )
    print("# 6) Consultar cuota mensual, gasto y ahorro de caché (autoservicio)")
    print(f'curl -s {base}/v1/usage -H "Authorization: Bearer {clave}" | jq .')


if __name__ == "__main__":
    main()
