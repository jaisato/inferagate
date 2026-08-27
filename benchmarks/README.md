# Benchmarks de InferaGate

Harness propio (`bench.py`) para medir el rendimiento de cualquier endpoint
OpenAI-compatible: el propio gateway, un backend directo (Ollama/vLLM) o un
proveedor API. Comparar gateway vs backend directo aísla el *overhead* de la
pasarela.

## Metodología

- **TTFT (time to first token)**: tiempo desde el envío hasta el primer chunk
  SSE con contenido. Es la métrica de experiencia percibida en streaming.
- **TPS (tokens por segundo)**: `tokens_out / (latencia_total - TTFT)`, es
  decir, velocidad de *generación* pura, sin contar la espera inicial.
- **Latencia total**: hasta el cierre del stream (`[DONE]`).
- Los tokens de salida se toman del bloque `usage` si el backend lo emite
  (`stream_options.include_usage`); si no, se estiman a ~4 caracteres/token
  (se indica en el informe).
- Cada ejecución hace `n` peticiones con `concurrency` en vuelo mediante un
  semáforo; los percentiles (p50/p95) se calculan sobre las peticiones OK.
- `temperature=0.7` a propósito: así el gateway **no** sirve desde caché y se
  mide el camino completo (la política solo cachea T <= 0.2).

## Uso

```bash
# Contra el gateway (alias lógico)
python benchmarks/bench.py --base-url http://localhost:8000 \
    --api-key ig-xxxx --model cheap --n 20 --concurrency 4

# Contra Ollama directo (para medir el overhead del gateway por diferencia)
python benchmarks/bench.py --base-url http://localhost:11434 \
    --model qwen3:8b --n 20 --concurrency 4
```

## Buenas prácticas de medición

1. **Calentamiento**: descarta la primera tanda (carga del modelo en VRAM).
2. **Aislamiento**: sin otros procesos pesados en GPU/CPU durante la medición.
3. **Repetición**: 3 ejecuciones y se reporta la mediana de los p95.
4. **Mismo prompt y max_tokens** entre sistemas comparados.
5. Anota hardware, cuantización (Q4/Q5/AWQ) y versión del backend en el
   informe: sin ese contexto los números no son comparables.

Los informes generados se versionan en este directorio como
`YYYY-MM-DD-<escenario>.md`.

TODO(jairo): añadir comparativa publicada GGUF Q4 vs Q5 vs AWQ en la GPU de
8 GB (contenido técnico difundible del portfolio).
