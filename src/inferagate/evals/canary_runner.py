"""Runner de evals canarias contra un alias del gateway.

Lee los prompts dorados de ``evals/golden/*.yaml``, los lanza contra
``/v1/chat/completions`` y evalúa criterios deterministas:

- ``contains``: la respuesta contiene la subcadena (case-insensitive).
- ``regex``: la respuesta casa con la expresión regular.
- ``json_valid``: la respuesta es JSON parseable (tolera fences markdown).
- ``max_latency_ms``: la petición tardó menos del límite.

Genera un informe markdown y devuelve exit code 1 si la tasa de aciertos
queda por debajo del umbral — pensado para lanzarse bajo demanda (``make
canary``, workflow ``canary.yml``) o programado por cron, y detectar
regresiones al cambiar un backend de un alias.

Uso:
    python -m inferagate.evals.canary_runner \
        --base-url https://gateway.example.com --api-key $IG_KEY \
        --alias fast --report informe_canario.md --threshold 0.8
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import yaml

DEFAULT_GOLDEN_DIR = Path(__file__).resolve().parents[3] / "evals" / "golden"


@dataclass
class CriterionResult:
    tipo: str
    ok: bool
    detalle: str = ""


@dataclass
class CanaryResult:
    canary_id: str
    ok: bool
    latency_ms: float
    criterios: list[CriterionResult] = field(default_factory=list)
    error: str = ""


def load_golden(golden_dir: Path) -> list[dict]:
    """Carga y ordena los YAML de prompts canarios."""
    canarios = []
    for ruta in sorted(golden_dir.glob("*.yaml")):
        with open(ruta, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if data:
            data.setdefault("id", ruta.stem)
            canarios.append(data)
    return canarios


def _extraer_texto(respuesta: dict) -> str:
    try:
        content = respuesta["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Respuesta de chat sin contenido válido") from exc
    if content is not None and not isinstance(content, str):
        raise ValueError("El contenido de chat debe ser texto o null")
    return content or ""


def _limpiar_fences(texto: str) -> str:
    """Quita fences markdown (```json ... ```) antes de validar JSON."""
    limpio = texto.strip()
    limpio = re.sub(r"^```[a-zA-Z]*\s*", "", limpio)
    return re.sub(r"\s*```$", "", limpio)


def evaluate_criteria(
    criterios: list[dict], texto: str, latency_ms: float
) -> list[CriterionResult]:
    """Evalúa la lista de criterios de un canario sobre la respuesta."""
    resultados = []
    for criterio in criterios:
        tipo = criterio.get("type", "")
        valor = criterio.get("value")
        if tipo == "contains":
            ok = str(valor).lower() in texto.lower()
            detalle = f"'{valor}' {'presente' if ok else 'ausente'}"
        elif tipo == "regex":
            ok = re.search(str(valor), texto, re.IGNORECASE | re.DOTALL) is not None
            detalle = f"regex {'casa' if ok else 'no casa'}: {valor}"
        elif tipo == "json_valid":
            try:
                json.loads(_limpiar_fences(texto))
                ok, detalle = True, "JSON válido"
            except (json.JSONDecodeError, ValueError):
                ok, detalle = False, "JSON inválido"
        elif tipo == "max_latency_ms":
            ok = valor is not None and latency_ms <= float(valor)
            simbolo = "<=" if ok else ">"
            detalle = f"{latency_ms:.0f} ms {simbolo} {valor} ms"
        else:
            ok, detalle = False, f"criterio desconocido: {tipo}"
        resultados.append(CriterionResult(tipo=tipo, ok=ok, detalle=detalle))
    return resultados


def run_canary(
    client: httpx.Client, base_url: str, api_key: str, alias: str, canario: dict
) -> CanaryResult:
    """Lanza un canario contra el gateway y evalúa sus criterios."""
    mensajes = canario.get("messages") or [
        {"role": "user", "content": canario.get("prompt", "")}
    ]
    payload = {
        "model": canario.get("alias", alias),
        "messages": mensajes,
        "temperature": canario.get("temperature", 0.0),
        "max_tokens": canario.get("max_tokens", 512),
    }
    t0 = time.perf_counter()
    try:
        resp = client.post(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=canario.get("timeout", 90),
        )
        latencia = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            return CanaryResult(
                canary_id=canario["id"], ok=False, latency_ms=latencia,
                error=f"HTTP {resp.status_code}: {resp.text[:200]}",
            )
        texto = _extraer_texto(resp.json())
    except httpx.HTTPError as exc:
        latencia = (time.perf_counter() - t0) * 1000.0
        return CanaryResult(
            canary_id=canario["id"], ok=False, latency_ms=latencia, error=str(exc)
        )
    except ValueError:
        latencia = (time.perf_counter() - t0) * 1000.0
        return CanaryResult(
            canary_id=canario["id"], ok=False, latency_ms=latencia,
            error="Respuesta del gateway inválida: se esperaba JSON de chat con contenido textual",
        )

    criterios = evaluate_criteria(canario.get("criteria", []), texto, latencia)
    return CanaryResult(
        canary_id=canario["id"],
        ok=all(c.ok for c in criterios) and bool(criterios),
        latency_ms=latencia,
        criterios=criterios,
    )


def render_report(resultados: list[CanaryResult], alias: str, threshold: float) -> str:
    """Informe markdown listo para issue de GitHub o artefacto de CI."""
    aciertos = sum(1 for r in resultados if r.ok)
    total = len(resultados)
    tasa = aciertos / total if total else 0.0
    estado = "APROBADO" if tasa >= threshold else "FALLIDO"
    lineas = [
        "# Informe de evals canarias — InferaGate",
        "",
        f"- **Alias evaluado**: `{alias}`",
        f"- **Resultado**: {estado} ({aciertos}/{total} = {tasa:.0%}, umbral {threshold:.0%})",
        f"- **Fecha**: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        "",
        "| Canario | OK | Latencia | Detalle |",
        "|---|:---:|---:|---|",
    ]
    for r in resultados:
        if r.error:
            detalle = f"ERROR: {r.error}"
        else:
            detalle = "; ".join(f"{c.tipo}: {c.detalle}" for c in r.criterios)
        icono = "✅" if r.ok else "❌"
        lineas.append(f"| `{r.canary_id}` | {icono} | {r.latency_ms:.0f} ms | {detalle} |")
    lineas.append("")
    return "\n".join(lineas)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evals canarias contra InferaGate")
    parser.add_argument("--base-url", required=True, help="URL base del gateway")
    parser.add_argument("--api-key", required=True, help="API key del gateway")
    parser.add_argument("--alias", default="fast", help="Alias a evaluar")
    parser.add_argument(
        "--golden-dir", type=Path, default=DEFAULT_GOLDEN_DIR, help="Directorio de golden YAML"
    )
    parser.add_argument("--report", type=Path, default=Path("canary_report.md"))
    parser.add_argument(
        "--threshold", type=float, default=0.8, help="Tasa mínima de aciertos (0-1)"
    )
    args = parser.parse_args(argv)

    canarios = load_golden(args.golden_dir)
    if not canarios:
        print(f"No hay canarios en {args.golden_dir}", file=sys.stderr)
        return 2

    with httpx.Client() as client:
        resultados = [
            run_canary(client, args.base_url, args.api_key, args.alias, c) for c in canarios
        ]

    informe = render_report(resultados, args.alias, args.threshold)
    args.report.write_text(informe, encoding="utf-8")
    print(informe)

    tasa = sum(1 for r in resultados if r.ok) / len(resultados)
    return 0 if tasa >= args.threshold else 1


if __name__ == "__main__":
    raise SystemExit(main())
