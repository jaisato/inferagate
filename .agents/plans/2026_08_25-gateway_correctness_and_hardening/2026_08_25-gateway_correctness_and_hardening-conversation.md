# Sesión: Gateway correctness and hardening

> Registro de la sesión de Claude Code del 2026-08-25 en la que se creó e
> implementó por completo el plan
> [`2026_08_25-gateway_correctness_and_hardening-plan.md`](2026_08_25-gateway_correctness_and_hardening-plan.md).
> Es un resumen estructurado y fiel redactado por el propio agente (Claude
> Fable 5, Claude Code); no es la transcripción literal del IDE.

**Herramienta**: Claude Code · **Modelo**: Claude Fable 5 (reasoning effort: high)
**Usuario**: Jairo Sarabia · **Fecha**: 2026-08-25

---

## 1. Preludio: skills y plugins

- El usuario pidió listar las skills habilitadas. Se identificó que la única
  skill del proyecto es `graft` (índice de código), más las skills personales
  `codely-*` en `~/.agents/skills/` (symlinks desde `~/.claude/skills/`).
- Las cuatro skills de planes de Codely no aparecían en la lista del modelo
  porque llevan `disable-model-invocation: true`: son de invocación exclusiva
  del usuario por diseño (proponer → aprobar → una fase por invocación).
- Se explicaron los dos flujos: plan como archivo local
  (`codely-plan-create-subagents` → `codely-plan_phase-implement`) y plan como
  issues de GitHub (`codely-plan-create-github` →
  `codely-plan_phase-implement-github`).
- Plugins: ninguno instalado; solo el marketplace oficial registrado.

## 2. Creación del plan (`/codely-plan-create-subagents`)

Tarea: «Analiza el proyecto y busca mejoras y correcciones desde todas las
perspectivas: especificaciones y análisis, implementación y lógica, bugs y
correcciones y cobertura de tests».

Se lanzaron 4 subagentes de exploración en paralelo (Haiku), uno por
perspectiva. Hallazgos clave (verificados después sobre el código):

1. **Presupuestos**: carrera TOCTOU en `AuthMiddleware._verificar()` (varias
   peticiones concurrentes pasan el control antes de registrarse gasto) y
   precios por defecto a 0 € en `PricesConfig` que desactivan el corte.
2. **Circuit breaker**: `record_success()` cerraba el breaker desde OPEN,
   saltándose el protocolo de sonda half-open.
3. **Facturación/streaming**: estimación de tokens sobre mensajes ya
   enmascarados por PII; streams truncados sin señal de error; tokenizer
   heurístico `len // 4`.
4. **Tests**: 79 tests en verde pero `cache/semantic.py` con 0 tests y sin
   cobertura de degradación de Redis, límites de presupuesto ni concurrencia
   del breaker.
5. **Spec**: sin type-checker en CI, sin migraciones, `.env.example`
   incompleto.

El usuario eligió **5 fases (muy granular)** y los tres extras de spec
(mypy en CI, Alembic, tiktoken — este último integrado en la Fase 3 por ser
su slice natural). Se hizo `git init` (el directorio no era repo) y se
confirmó el plan: `a78ba4e docs: add gateway correctness and hardening plan`.

## 3. Implementación fase a fase (`/codely-plan_phase-implement`)

Cada fase terminó con `ruff` limpio y la suite completa en verde, y se
confirmó con el mensaje elegido por el usuario.

### Fase 1 · Presupuestos fiables → `7cdfbdb fix: enforce monthly budget against pending spend and warn on zero prices`

- `load_prices_config()` avisa en el arranque si `prices.yaml` está vacío o el
  precio por defecto es 0 € (los modelos listados a 0.0 no avisan).
- Nueva clase `PendingSpend` (ledger en memoria del gasto calculado pero aún
  no persistido) compartida entre middleware y gateway; `_record_usage()` lo
  apunta antes de escribir en BD y lo retira tras el commit (`try/finally`).
- `AuthMiddleware` serializa el check por clave (`asyncio.Lock` por hash) y
  corta sobre `gasto persistido + pendiente`.
- Nueva suite `tests/test_budget_enforcement.py` (6 casos: 100 % exacto,
  99 %, aviso al 80 %, frontera de mes, gasto pendiente bloqueando
  concurrencia, aviso de precios a cero). 79 → 85 tests.
- Límite documentado: peticiones cuyo coste aún no se conoce (en vuelo hacia
  el backend) no pueden anticiparse sin reservas estimadas a priori.

### Fase 2 · Máquina de estados del breaker → `8d549f5 fix: keep an open breaker open when a stale request succeeds`

- `record_success()` refresca el estado y aplica dos guardas: un éxito
  rezagado en OPEN no cierra (la recuperación exige la sonda half-open) y un
  éxito en HALF_OPEN sin sonda en vuelo se ignora.
- Limitación conocida: en half-open con sonda en vuelo, un éxito rezagado es
  indistinguible del de la sonda (la firma no lleva token de petición).
- Nueva suite `tests/test_breaker_concurrency.py` (5 casos, reloj falso,
  verificación de la gauge Prometheus 0→2→1→0). 85 → 90 tests.

### Fase 3 · Facturación honesta y streaming → `66b414f fix: bill streaming from original messages and signal mid-stream failures`

- `estimate_tokens(text, model)`: tiktoken lazy con cache de encoders por
  modelo y fallback a ≈4 chars/token; extra opcional `tokens` en
  `pyproject.toml` (`tiktoken>=0.7`).
- `Gateway.chat()` captura los mensajes originales antes de los guardarraíles;
  la estimación de entrada usa el texto del cliente (no el enmascarado) y la
  de salida el contenido real acumulado del stream.
- Corte a mitad de stream: el cliente recibe un chunk de error OpenAI
  (`code: stream_interrupted`) seguido de `[DONE]` en vez de un truncamiento
  silencioso.
- Nueva suite `tests/test_streaming_edge_cases.py` (5 casos, incluido un
  `AsyncByteStream` que lanza `ReadError` y un módulo tiktoken falso en
  `sys.modules`). 90 → 95 tests.

### Fase 4 · Caché semántica testeada y observable → `392a89a test: cover semantic cache behavior and exact cache degradation paths`

- `CACHE_EVENTS` gana el resultado `error`: la caché semántica lo emite al
  fallar búsqueda o escritura (y el embedding entra en el `try`), y la exacta
  en sus tres vías de fallo.
- Bug extra corregido: `ExactCache.get()` tenía `json.loads` fuera del `try`;
  una entrada corrupta en Redis rompía la petición en vez de degradar a miss.
- Nuevas suites `tests/test_semantic_cache.py` (8 casos con dobles de
  fastembed/Qdrant, sin dependencias opcionales) y
  `tests/test_cache_failures.py` (5 casos de degradación, incluido un test de
  integración con Redis roto y respuesta 200 del gateway). 95 → 108 tests.

### Fase 5 · Spec y tooling → `bb46e7f feat: version the database schema with alembic and enforce typing in ci`

- `.env.example` completo (`IG_SEMANTIC_EMBEDDING_MODEL`,
  `IG_SEMANTIC_COLLECTION`).
- mypy: `[tool.mypy]` pragmático, extra `dev`, `make typecheck`, paso en CI;
  corregidos los 8 errores que afloró (atributos lazy `Any` en la caché
  semántica, guarda en `max_latency_ms` del canary runner, assert en los
  reintentos del gateway).
- Alembic: `alembic.ini`, `env.py` resolviendo la URL desde
  `IG_DATABASE_URL` vía `Settings`, migración inicial de `api_keys` y `usage`
  **validada con `alembic upgrade head` + `alembic check`** («No new upgrade
  operations detected»), `make migrate`, `alembic` como dependencia,
  `init_db()` documentado como solo dev/tests y sección de migraciones en el
  README.

## 4. Estado final

- Historial: 6 commits (`a78ba4e` → `bb46e7f`), plan con las 5 fases
  completadas (`has_completed_all_phases: true`).
- Verificación final: `ruff` limpio, `mypy src` sin errores (27 archivos),
  **108 tests** en verde (desde 79).
- Pendiente sugerido: commit de línea base con el resto del proyecto aún sin
  trackear (config/, docker, dashboards, tests preexistentes, etc.).

Session archived by 🐢 💨 (Turbotuga™, [Codely](https://codely.com)'s mascot).
