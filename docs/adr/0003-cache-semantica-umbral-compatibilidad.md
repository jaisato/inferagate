# ADR-0003 — Caché semántica: umbral de similitud y compatibilidad de parámetros

- **Estado**: aceptada
- **Fecha**: 2026-08-01

## Contexto

La caché exacta (hash canónico → Redis) solo acierta con peticiones idénticas.
Muchas consultas reales son *paráfrasis* ("¿capital de Francia?" / "dime la
capital francesa"). Una caché semántica embebe la conversación y busca por
similitud en Qdrant, multiplicando el hit-rate y el ahorro en euros.

Riesgo principal: **servir una respuesta incorrecta** por (a) similitud
insuficiente o (b) parámetros de generación incompatibles.

## Decisión

1. **Umbral de similitud coseno 0.95** (configurable con
   `IG_SEMANTIC_CACHE_THRESHOLD`).
2. **Compatibilidad estricta de parámetros**: un hit solo es válido si el
   modelo real y los parámetros relevantes almacenados con la entrada son
   **exactamente iguales** a los de la petición entrante. Relevante es todo
   parámetro salvo los que no cambian el contenido (`stream`,
   `stream_options`, `user`, `metadata`, `store`; `model` y `messages` van
   aparte): una lista de inclusión dejaba fuera `max_completion_tokens`,
   `logprobs`, `modalities`/`audio`, `reasoning_effort`... y dos peticiones
   distintas compartían entrada.
3. Embeddings con **fastembed** y un modelo pequeño multilingüe
   (`intfloat/multilingual-e5-small`, ~120 MB, CPU): latencia de milisegundos
   frente a decenas/cientos de ms del LLM que se ahorra.
4. La misma **política de cacheo** que la caché exacta: solo no-stream con
   `temperature <= 0.2` y `n == 1`. Peticiones creativas no se cachean nunca.
5. Grupo de dependencias opcional (`inferagate[semantic]`) con **import lazy**:
   sin las librerías instaladas el gateway arranca igual y la caché queda
   deshabilitada con un aviso.

## Justificación del umbral

- Con e5-small multilingüe, pares parafrásticos genuinos puntúan típicamente
  ≥ 0.95, mientras que preguntas del mismo tema pero distinta intención caen
  a 0.85–0.93. Un umbral de 0.90 aumenta el hit-rate pero introduce falsos
  positivos visibles en demo; 0.97+ reduce el hit-rate a casi-exactos.
- 0.95 es el equilibrio documentado también por implementaciones de referencia
  (GPTCache y la caché semántica de LiteLLM usan valores por defecto en el
  rango 0.8–0.95; elegimos el extremo conservador porque servir una respuesta
  equivocada cuesta más caro que una llamada extra).
- TODO(jairo): calibrar el umbral con un dataset de paráfrasis ES/EN propio y
  publicar la curva precisión/hit-rate en `benchmarks/`.

## Por qué la compatibilidad es igualdad estricta (y no tolerancia)

`max_tokens` distinto puede truncar; `response_format=json` cambia el contrato;
`temperature` distinta cambia la intención del cliente. La igualdad estricta es
fácil de razonar, determinista y testeable; una matriz de tolerancias sería
opinable y difícil de auditar. El coste (menos hits) se acepta.

## Consecuencias

- Dos índices que mantener (Redis + Qdrant); la escritura semántica se hace
  tras responder y nunca bloquea el camino crítico.
- El ahorro € acumulado se expone en `inferagate_cache_saved_eur_total`
  (el panel de Grafana "Ahorro por caché" es la cifra estrella de la demo).

## Adenda 2026-09-27: caducidad e ids deterministas

La primera versión insertaba un punto nuevo (uuid4) en cada escritura y nada
caducaba, así que la colección crecía sin límite y una respuesta podía servirse
indefinidamente. Decisión:

- Cada punto lleva `expires_at` (epoch; `IG_SEMANTIC_CACHE_TTL_SECONDS`, 1 h por
  defecto) y `lookup()` añade al filtro por ámbito la condición
  `expires_at > ahora`, con índice numérico en el campo.
- El id del punto es `uuid5(namespace, build_key(modelo, payload, ámbito))`, la
  misma clave canónica de la caché exacta: repetir una petición sobrescribe (y
  renueva) su punto en vez de duplicarlo.
- La purga es oportunista: al escribir, como mucho cada 5 min, se borran por
  filtro las caducadas y las entradas legadas sin `expires_at` (que ya no casan
  con ningún lookup). No hay tarea de fondo que mantener.
