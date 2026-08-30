#!/usr/bin/env python3
"""CLI del informe A/B: compara los grupos de un alias en un mes.

Lee la BD del gateway (IG_DATABASE_URL vía Settings) e imprime una tabla
markdown con peticiones, latencias, tokens, coste y ratio de caché. Ejemplos:

    python scripts/ab_report.py --alias cheap
    python scripts/ab_report.py --alias cheap --month 2026-08
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from inferagate.db import ab_summary, make_engine, make_session_factory
from inferagate.settings import Settings

METRICAS = [
    ("requests", "Peticiones", "{:.0f}"),
    ("avg_latency_ms", "Latencia media (ms)", "{:.1f}"),
    ("p95_latency_ms", "Latencia p95 (ms)", "{:.1f}"),
    ("tokens_in", "Tokens entrada", "{:.0f}"),
    ("tokens_out", "Tokens salida", "{:.0f}"),
    ("cost_eur", "Coste (€)", "{:.4f}"),
    ("cached_ratio", "Ratio caché", "{:.0%}"),
]


def month_window(mes: str | None) -> tuple[datetime, datetime, str]:
    """[inicio, fin) del mes YYYY-MM en UTC naive; por defecto, el mes en curso."""
    if mes:
        inicio = datetime.strptime(mes, "%Y-%m")
    else:
        ahora = datetime.now(timezone.utc).replace(tzinfo=None)
        inicio = datetime(ahora.year, ahora.month, 1)
    if inicio.month == 12:
        fin = datetime(inicio.year + 1, 1, 1)
    else:
        fin = datetime(inicio.year, inicio.month + 1, 1)
    return inicio, fin, inicio.strftime("%Y-%m")


def render_markdown(alias: str, periodo: str, resumen: dict[str, dict[str, float]]) -> str:
    """Tabla markdown comparando los grupos A/B de un alias."""
    if not resumen:
        return f"Sin datos A/B para el alias `{alias}` en {periodo}."
    grupos = sorted(resumen)
    lineas = [
        f"# Informe A/B · alias `{alias}` · {periodo}",
        "",
        "| Métrica | " + " | ".join(grupos) + " |",
        "|---|" + "---|" * len(grupos),
    ]
    for clave, etiqueta, formato in METRICAS:
        valores = " | ".join(formato.format(resumen[g][clave]) for g in grupos)
        lineas.append(f"| {etiqueta} | {valores} |")
    return "\n".join(lineas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Informe A/B de un alias de InferaGate")
    parser.add_argument("--alias", required=True, help="Alias lógico (p. ej. cheap)")
    parser.add_argument("--month", default=None, help="Mes YYYY-MM (por defecto, el actual)")
    args = parser.parse_args()

    inicio, fin, periodo = month_window(args.month)
    session_factory = make_session_factory(make_engine(Settings().database_url))
    with session_factory() as session:
        resumen = ab_summary(session, args.alias, inicio, fin)
    print(render_markdown(args.alias, periodo, resumen))


if __name__ == "__main__":
    main()
