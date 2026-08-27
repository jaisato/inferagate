#!/usr/bin/env python3
"""Benchmark de endpoints OpenAI-compatible: TTFT, TPS y latencia total.

Funciona contra cualquier endpoint /v1 (InferaGate, Ollama, vLLM, proveedor
API) con n peticiones y concurrencia configurables. Salida: tabla markdown
con p50/p95 lista para pegar en un informe.

Uso:
    python benchmarks/bench.py --base-url http://localhost:8000 \
        --api-key ig-... --model cheap --n 20 --concurrency 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass

import httpx

PROMPT_DEFECTO = "Explica en unas 120 palabras qué es una pasarela LLM y para qué sirve."


@dataclass
class Muestra:
    ok: bool
    ttft_s: float = 0.0
    total_s: float = 0.0
    tokens_out: int = 0
    error: str = ""

    @property
    def tps(self) -> float:
        """Tokens/segundo de generación (descontando el TTFT)."""
        gen = self.total_s - self.ttft_s
        return self.tokens_out / gen if gen > 0 and self.tokens_out else 0.0


async def una_peticion(
    client: httpx.AsyncClient, base_url: str, api_key: str, model: str,
    prompt: str, max_tokens: int,
) -> Muestra:
    """Petición en streaming midiendo TTFT y acumulando tokens de salida."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,  # a propósito: evita la caché del gateway
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    t0 = time.perf_counter()
    ttft = 0.0
    tokens_out = 0
    chars = 0
    try:
        async with client.stream(
            "POST", f"{base_url.rstrip('/')}/v1/chat/completions",
            json=payload, headers=headers, timeout=180,
        ) as resp:
            if resp.status_code != 200:
                cuerpo = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                return Muestra(ok=False, error=f"HTTP {resp.status_code}: {cuerpo}")
            async for linea in resp.aiter_lines():
                if not linea.startswith("data:"):
                    continue
                dato = linea[5:].strip()
                if dato == "[DONE]":
                    break
                try:
                    chunk = json.loads(dato)
                except json.JSONDecodeError:
                    continue
                if ttft == 0.0:
                    ttft = time.perf_counter() - t0
                if isinstance(chunk.get("usage"), dict):
                    tokens_out = int(chunk["usage"].get("completion_tokens", 0))
                for eleccion in chunk.get("choices") or []:
                    contenido = (eleccion.get("delta") or {}).get("content")
                    if isinstance(contenido, str):
                        chars += len(contenido)
    except httpx.HTTPError as exc:
        return Muestra(ok=False, error=str(exc))

    total = time.perf_counter() - t0
    if tokens_out == 0:  # el backend no reportó usage: estimación ≈4 chars/token
        tokens_out = max(1, chars // 4)
    return Muestra(ok=True, ttft_s=ttft, total_s=total, tokens_out=tokens_out)


def _pct(valores: list[float], q: float) -> float:
    if not valores:
        return 0.0
    ordenados = sorted(valores)
    idx = min(len(ordenados) - 1, round(q * (len(ordenados) - 1)))
    return ordenados[idx]


def render_tabla(muestras: list[Muestra], model: str, concurrencia: int) -> str:
    """Resumen markdown con medias y percentiles."""
    validas = [m for m in muestras if m.ok]
    fallidas = len(muestras) - len(validas)
    ttfts = [m.ttft_s for m in validas]
    totales = [m.total_s for m in validas]
    tps = [m.tps for m in validas if m.tps > 0]
    filas = [
        f"# Benchmark — modelo `{model}` (n={len(muestras)}, concurrencia={concurrencia})",
        "",
        "| Métrica | media | p50 | p95 |",
        "|---|---:|---:|---:|",
    ]
    if validas:
        media_tps = statistics.fmean(tps) if tps else 0.0
        filas += [
            f"| TTFT (s) | {statistics.fmean(ttfts):.3f} "
            f"| {_pct(ttfts, 0.5):.3f} | {_pct(ttfts, 0.95):.3f} |",
            f"| Latencia total (s) | {statistics.fmean(totales):.3f} "
            f"| {_pct(totales, 0.5):.3f} | {_pct(totales, 0.95):.3f} |",
            f"| TPS (tokens/s) | {media_tps:.1f} "
            f"| {_pct(tps, 0.5):.1f} | {_pct(tps, 0.95):.1f} |",
        ]
    filas.append(f"\nPeticiones fallidas: {fallidas}/{len(muestras)}")
    if fallidas:
        errores = {m.error for m in muestras if not m.ok}
        filas.append("Errores: " + "; ".join(sorted(errores)))
    return "\n".join(filas)


async def ejecutar(args) -> str:
    semaforo = asyncio.Semaphore(args.concurrency)

    async with httpx.AsyncClient() as client:

        async def tarea() -> Muestra:
            async with semaforo:
                return await una_peticion(
                    client, args.base_url, args.api_key, args.model,
                    args.prompt, args.max_tokens,
                )

        muestras = await asyncio.gather(*[tarea() for _ in range(args.n)])
    return render_tabla(list(muestras), args.model, args.concurrency)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TTFT/TPS/latencia OpenAI-compatible")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", required=True, help="Alias o modelo real")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--prompt", default=PROMPT_DEFECTO)
    args = parser.parse_args()
    print(asyncio.run(ejecutar(args)))


if __name__ == "__main__":
    main()
