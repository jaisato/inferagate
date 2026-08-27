# ADR-0001 — Núcleo propio en FastAPI vs desplegar LiteLLM Proxy

- **Estado**: aceptada
- **Fecha**: 2026-08-01

## Contexto

Existen pasarelas LLM llave en mano muy maduras: **LiteLLM Proxy**, Kong AI
Gateway, Portkey, etc. Ofrecen enrutado multi-proveedor, presupuestos, caché y
observabilidad con solo un fichero de configuración. La pregunta obvia es:
¿por qué construir un núcleo propio?

## Decisión

Implementar el **núcleo propio** (enrutado, fallback, circuit breakers, cachés,
guardarraíles, cuotas y telemetría) sobre FastAPI + httpx, manteniendo el
contrato OpenAI-compatible como interfaz pública.

Para proveedores exóticos no OpenAI-compatible se contempla usar el **SDK de
litellm como capa de adaptadores** (no el proxy completo): TODO(jairo) en
`routing/providers/`.

## Justificación

1. **Valor de portfolio**: el objetivo del proyecto es demostrar criterio de
   plataforma (retries, breakers, semántica de caché, telemetría de coste).
   Desplegar un proxy de terceros demuestra operación, no ingeniería.
2. **Control y extensibilidad**: los guardarraíles por API key (PII/injection
   con modos por clave), el presupuesto en euros con corte suave/duro y la
   caché semántica con verificación de parámetros son requisitos concretos que
   en un producto cerrado se implementan "alrededor"; aquí son primera clase.
3. **Superficie mínima**: el 95 % de los backends objetivo (Ollama, vLLM,
   Groq, Mistral, OpenRouter) ya hablan el dialecto OpenAI. Un passthrough
   httpx cubre el caso con ~200 líneas; no se necesita la matriz de 100+
   proveedores de LiteLLM.

## Comparación honesta

| Criterio | Núcleo propio | LiteLLM Proxy |
|---|---|---|
| Tiempo hasta producción | Semanas | Horas |
| Cobertura de proveedores | OpenAI-compatible (+ SDK litellm futuro) | ~100 proveedores |
| Guardarraíles por API key | A medida (PII ES, injection) | Plugins/limitado |
| Presupuesto € con aviso/corte | Nativo | Sí (budgets) |
| Caché semántica con compatibilidad de params | A medida | Sí (Redis semántico) |
| Aprendizaje demostrable | Máximo | Bajo |

## Consecuencias

- Mantenemos nosotros la paridad con el contrato OpenAI (riesgo: campos nuevos
  → mitigado con passthrough fiel, ver ADR-0002).
- Menos proveedores soportados de serie; aceptable para el alcance del
  portfolio (los 4 proyectos consumidores usan alias del gateway).
