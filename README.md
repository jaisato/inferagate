# InferaGate — LLM Gateway OpenAI-compatible y plataforma LLMOps

[![CI](https://github.com/jaisato/inferagate/actions/workflows/ci.yml/badge.svg)](https://github.com/jaisato/inferagate/actions/workflows/ci.yml)
[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)

## ¿Qué es?

**InferaGate** es una pasarela LLM con API **OpenAI-compatible** (cualquier SDK
estándar funciona sin cambios) que centraliza todo lo que una plataforma seria
necesita delante de sus modelos:

- **Enrutado declarativo** por alias lógicos (`fast`, `quality`, `cheap`,
  `local-only`) → cadena priorizada de backends con **fallback automático**,
  reintentos con backoff y **circuit breaker** por backend.
- **Caché de dos niveles**: exacta (Redis) y semántica (fastembed + Qdrant,
  umbral 0.95) con contador de **euros ahorrados**.
- **Cuotas por API key**: presupuesto mensual en €, aviso al 80 % (cabecera),
  corte duro al 100 % (HTTP 429), **reserva del coste estimado** antes de
  llamar al backend, de modo que N peticiones simultáneas no pueden gastar
  más que el saldo, y endpoint de autoservicio **`GET /v1/usage`** (gasto
  persistido, saldo reservado en vuelo, peticiones servidas desde caché y
  desglose por alias del mes UTC en curso, consultable incluso con la cuota
  agotada).
- **Guardarraíles** al prompt entrante: PII española (DNI/NIE, IBAN, email,
  teléfono) con modos off/mask/block por clave, y detección heurística de
  prompt injection (off/log/block).
- **Observabilidad completa**: métricas Prometheus (p95, TTFT, tokens, coste €,
  hit-rate, estado de breakers) + dashboard Grafana versionado + logs JSON sin
  contenido de prompts (privacy by default).
- **Evals canarias** bajo demanda (`make canary` o el workflow `canary.yml`)
  que detectan regresiones al cambiar un backend antes de que las vea
  producción.

Es el proyecto que **une el portfolio**: NormaRAG, AdapterForge, AgentMesh y
DocuStruct consumen sus LLMs a través de esta pasarela.

```mermaid
flowchart LR
  C1[NormaRAG] & C2[AgentMesh] & C3[DocuStruct] & C4[Clientes SDK OpenAI] --> GW[InferaGate<br/>FastAPI · /v1/chat/completions<br/>/v1/embeddings · /v1/models · /v1/usage]
  subgraph Nucleo [Núcleo propio]
    GW --> AUTH[API keys<br/>presupuesto € · 80%/100%]
    AUTH --> GUARD[Guardarraíles<br/>PII · injection]
    GUARD --> CACHE[Caché exacta Redis<br/>+ semántica Qdrant]
    CACHE -->|miss| ROUTER[Router por alias<br/>retries · fallback · breakers · A/B]
  end
  ROUTER --> B1[Ollama local /v1]
  ROUTER --> B2[Groq API]
  ROUTER --> B3[Mistral / OpenRouter]
  GW -.-> PROM[Prometheus] --> GRAF[Grafana<br/>p95 · tokens · € · hit-rate]
  CANARY[Evals canarias<br/>make canary · canary.yml manual] -.regresiones.-> GW
```

## Arquitectura y decisiones

El flujo de una petición es: **auth (Bearer + presupuesto) → guardarraíles
(PII/injection) → caché (exacta → semántica) → reserva de presupuesto →
router (alias → cadena de backends, con A/B opcional) → passthrough httpx →
telemetría + registro de uso (liquida la reserva con el coste real)**. En streaming, los chunks SSE del backend se reenvían tal cual y el TTFT
se mide en el gateway.

Las tres decisiones estructurales están documentadas como ADRs:

| ADR | Decisión | Resumen |
|---|---|---|
| [0001](docs/adr/0001-nucleo-propio-vs-litellm-proxy.md) | Núcleo propio vs LiteLLM Proxy | El valor está en construir router/breakers/caché/cuotas; litellm SDK queda como adaptador futuro para proveedores exóticos |
| [0002](docs/adr/0002-passthrough-httpx-vs-sdk.md) | Passthrough httpx vs SDKs | Fidelidad del contrato OpenAI, un solo cliente async, reintentos donde deben vivir (el router) |
| [0003](docs/adr/0003-cache-semantica-umbral-compatibilidad.md) | Caché semántica | Umbral 0.95 + igualdad estricta de parámetros relevantes; grupo opcional con imports lazy |

Otras decisiones de implementación:

- **Circuit breaker por backend** con estados closed/open/half-open (una única
  sonda en half-open), umbral de fallos y cooldown configurables por entorno.
  La sonda caduca (`IG_BREAKER_PROBE_TIMEOUT_SECONDS`): si no emite veredicto
  a tiempo cuenta como fallo y el breaker reabre, y todo permiso que sale de
  su `try/finally` sin veredicto (excepción no prevista, stream nunca
  iterado) se registra como fallo; el backend nunca queda bloqueado hasta el
  reinicio.
- **Los 4xx del cliente no hacen fallback** (400/403/404… se reenvían tal
  cual). Disparan reintentos y salto al siguiente backend los 5xx, los
  timeouts y también **429 y 408**, que describen el estado del backend: un
  `Retry-After` corto (≤ `IG_RETRY_AFTER_MAX_SECONDS`) se respeta antes de
  reintentar; uno largo provoca fallback inmediato. Si todos los backends
  responden 429, el gateway devuelve `429 upstream_rate_limited` con el menor
  `Retry-After` recibido.
- **Pool de conexiones agotado = saturación del gateway**, no fallo del
  backend: el cliente httpx es uno para todos los backends
  (`IG_HTTP_MAX_CONNECTIONS`, 100 por defecto) y cada stream ocupa una conexión
  mientras dura. Si la espera de conexión vence, el gateway responde
  `503 gateway_overloaded` con `Retry-After: 1`, sin reintentar, sin saltar a
  otro backend (usaría el mismo pool) y sin contar en el breaker: antes cada
  espera vencida era un fallo del backend sano y unas decenas de streams largos
  abrían todos los breakers.
- **Un 401 del backend es un fallo del backend**, no del cliente: rechaza la
  credencial del gateway (`api_key_env`), que el cliente no puede arreglar.
  Cuenta en el breaker y salta al siguiente backend sin reintentar, y su
  cuerpo no se reenvía (algunos proveedores repiten en él parte de la clave
  rechazada); si no queda ninguno, `502 all_backends_failed`.
- **Política de cacheo conservadora**: solo no-stream, `temperature <= 0.2` y
  `n == 1`. La clave canónica normaliza whitespace y orden de parámetros.
- **Cachés aisladas por API key**: la clave exacta incluye el ámbito de la API
  key y cada entrada semántica lo guarda (filtro e índice de tenant en Qdrant),
  así que una clave nunca recibe respuestas generadas para otra ni puede sondear
  qué preguntó otra. `/v1/*` no tiene modo sin autenticación, así que no hay
  caché compartida; a cambio, dos claves con el mismo prompt no comparten
  aciertos. Las entradas previas a este aislamiento no se sirven nunca: Redis
  las expira por TTL y la purga de la caché semántica las elimina.
- **Caché semántica acotada**: cada punto de Qdrant lleva `expires_at`
  (`IG_SEMANTIC_CACHE_TTL_SECONDS`, 1 h por defecto) y la búsqueda filtra por
  él; el id del punto es determinista (uuid5 de la clave canónica de la caché
  exacta), así que repetir una petición renueva su entrada en vez de añadir
  otra, y al escribir se purgan como mucho cada 5 min las caducadas y las
  anteriores al TTL. La colección ya no crece sin límite.
- **Presupuesto con reserva**: el middleware corta al 100 % del gasto
  (persistido + en vuelo); además, antes de llamar al backend el gateway
  reserva el coste estimado de la petición (tokens de entrada reales ×
  `max_tokens` de salida, o `IG_BUDGET_ESTIMATE_MAX_TOKENS` si no se indica,
  más `IG_BUDGET_ESTIMATE_AUDIO_TOKENS` si se pide salida de audio, por cada
  una de las `n` elecciones, al precio del backend más caro de la cadena)
  bajo el candado de la clave. **Si el cliente no fija `max_tokens` ni
  `max_completion_tokens`, el gateway inyecta ese valor por defecto** (más la
  cota de audio si pide audio) en la petición reenviada, de modo que la reserva
  es un límite que el backend aplica de verdad. Se inyecta como `max_tokens`
  (compatible con vLLM/Ollama) salvo que `IG_BUDGET_INJECTED_LIMIT_PARAM` o el
  campo `injected_limit_param` del backend en `models.yaml` digan
  `max_completion_tokens`, que es lo que exigen los modelos de razonamiento de
  OpenAI (rechazan `max_tokens`).
  Si la estimación no cabe responde `429 budget_insufficient` sin gastar; al
  terminar (también en streaming y si el cliente aborta) la reserva se
  liquida con el uso real que reporte el backend, que es autoritativo (solo
  puede superar la reserva si el backend ignora el límite de salida). Si el
  backend no reporta `completion_tokens`, la salida se liquida exactamente a
  la reservada: no puede generar más (el límite se aplica) y así se cubre el
  razonamiento oculto, que no es visible en la respuesta. Sin
  `prompt_tokens`, la entrada se estima con tiktoken (extra `tokens`); si no está instalado o no conoce el modelo, una
  heurística que sobreestima a propósito (por defecto un token por byte,
  `IG_BUDGET_HEURISTIC_ASCII_CHARS_PER_TOKEN=1.0`): instala `tokens` o sube
  esa razón (p. ej. 4) para estimaciones más ajustadas. Las imágenes se miden
  por teselas si llegan como data: URI legible; si no (URL, `file_id`) cuentan
  `IG_BUDGET_ESTIMATE_IMAGE_TOKENS`, por defecto el máximo de la regla de
  teselas (1445). Un acierto de caché no cuesta y no necesita saldo.
- **Privacidad por defecto**: los logs JSON nunca incluyen contenido de
  prompts (flag `IG_LOG_PROMPTS` solo para depuración local).

## Requisitos

- **Docker + Docker Compose** (stack completo) o **Python 3.12** (solo gateway).
- Opcional GPU NVIDIA (perfil `gpu` con Ollama para backends locales); sin GPU
  el gateway enruta a proveedores API (Groq/Mistral/OpenRouter) con sus claves.
- Puertos locales (solo en `127.0.0.1`): gateway `8000`, Redis `6381`,
  Postgres `5436`, Qdrant `6353` (perfil `semantic`), Prometheus `9090`,
  Grafana `3000`.

## Puesta en marcha local paso a paso

```bash
# 1) Clonar y preparar configuración
git clone https://github.com/jaisato/inferagate && cd inferagate
cp .env.example .env          # cambia los CHANGE_ME y añade claves de proveedor

# 2) Levantar el stack (gateway + redis + postgres + prometheus + grafana)
make up
# variantes:
#   make up PROFILES="--profile semantic"          # añade Qdrant (caché semántica)
#   make up PROFILES="--profile gpu"               # añade Ollama con GPU
#   docker compose --profile gpu exec ollama ollama pull qwen3:8b

# 3) Crear una API key (se muestra una sola vez)
docker compose exec gateway python scripts/create_key.py --name demo --budget 10
#   sin --pii-mode / --injection-mode la clave nace con IG_PII_DEFAULT_MODE e
#   IG_INJECTION_DEFAULT_MODE; después se cambian con scripts/update_key.py

# 4) (alternativa dev sin Docker)
pip install -e ".[dev]"        # runtime de referencia: Python 3.12
alembic upgrade head           # crea/actualiza el esquema (IG_DATABASE_URL de .env)
uvicorn --factory inferagate.app:create_app --reload

# 5) Verificar
curl -s http://localhost:8000/health
make test && make lint
```

## Cómo probarlo

Con `python scripts/seed_demo.py` se crea una clave demo y se imprimen estos
mismos comandos ya rellenos.

**curl (no-stream):**

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer ig-TU_CLAVE" -H "Content-Type: application/json" \
  -d '{
    "model": "cheap",
    "messages": [{"role": "user", "content": "Resume qué es un circuit breaker"}],
    "temperature": 0
  }' | jq .
```

**curl (streaming SSE):**

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer ig-TU_CLAVE" -H "Content-Type: application/json" \
  -d '{"model": "cheap", "messages": [{"role": "user", "content": "Cuenta hasta 5"}], "stream": true}'
```

**SDK OpenAI oficial (sin ningún cambio de código):**

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="ig-TU_CLAVE")

# No-stream: pides el alias, el gateway elige el backend real
r = client.chat.completions.create(
    model="fast",
    messages=[{"role": "user", "content": "Dame un haiku sobre pasarelas"}],
)
print(r.choices[0].message.content)

# Streaming passthrough
stream = client.chat.completions.create(
    model="cheap",
    messages=[{"role": "user", "content": "Explica TTFT en una frase"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Cabeceras útiles de la respuesta: `X-InferaGate-Backend` (backend elegido),
`X-InferaGate-Cache` (`miss` | `hit-exact` | `hit-semantic` | `bypass`) y
`X-InferaGate-Budget-Warning` (aparece al superar el 80 % del presupuesto).

**Consultar consumo, presupuesto y ratio de caché (`GET /v1/usage`):**

```bash
curl -s http://localhost:8000/v1/usage \
  -H "Authorization: Bearer ig-TU_CLAVE" | jq .
```

Devuelve el resumen del mes UTC en curso para la API key autenticada (`object`, `key_name`, `monthly_budget_eur`, `persisted_eur`, `in_flight_eur`, `spent_eur`, `remaining_eur`, `budget_ratio`, `exhausted`, `period_start`, `requests`, `cached_requests`, `cached_ratio`, `tokens_in`, `tokens_out` y `by_alias`). El cliente solo necesita su propia API key (la consulta a la base de datos la hace el gateway, agregada en SQL) y el endpoint sigue respondiendo `200 OK` aunque la clave haya alcanzado el 100 % de su presupuesto mensual.

## Configuración

### `config/models.yaml` — alias lógicos y backends

Cada alias publica un "modelo" en `/v1/models` y define una **cadena
priorizada** de backends OpenAI-compatible. El gateway prueba el primero y, si
falla (5xx/429/408/timeout tras reintentos), pasa al siguiente:

```yaml
aliases:
  fast:                                  # lo que el cliente pone en "model"
    backends:
      - name: groq-llama70b              # etiqueta para métricas/uso
        base_url: https://api.groq.com/openai/v1
        api_key_env: GROQ_API_KEY        # NOMBRE de la env var (nunca la clave)
        model: llama-3.3-70b-versatile   # modelo real que se envía al backend
        timeout: 30                      # segundos
        max_context: 32768
        # injected_limit_param: max_completion_tokens  # opcional: p. ej. modelos
        #   de razonamiento de OpenAI; por defecto IG_BUDGET_INJECTED_LIMIT_PARAM
      - name: ollama-qwen8b              # fallback local
        base_url: http://ollama:11434/v1
        api_key_env: null
        model: qwen3:8b
        timeout: 120
        max_context: 32768
    ab:                                  # opcional: A/B ponderado entre los 2 primeros
      enabled: false
      weight_first: 0.9                  # probabilidad del grupo A
```

Alias incluidos de serie: `fast`, `quality`, `cheap`, `local-only` (privacidad:
solo backends locales) y `embed-local` (embeddings). Los ficheros se validan
con modelos Pydantic al arrancar: un YAML inválido impide el arranque con un
error claro.

### `config/prices.yaml` — coste €/1M tokens por modelo real

```yaml
prices:
  "qwen3:8b":                        # locales a 0 €
    input_eur_per_million: 0.0
    output_eur_per_million: 0.0
  "llama-3.3-70b-versatile":         # ejemplo de API (actualiza a tarifa vigente)
    input_eur_per_million: 0.55
    output_eur_per_million: 0.75
default:                             # modelos no listados (avisa en logs)
  input_eur_per_million: 0.0
  output_eur_per_million: 0.0
```

El coste calculado por petición alimenta: el registro `usage` (presupuestos por
clave), el contador Prometheus de coste y el de **euros ahorrados** por caché.

### Variables de entorno (`IG_*`)

Todas las opciones del gateway (reintentos, breaker, TTL de caché, umbrales de
guardarraíles, presupuesto por defecto…) se configuran con prefijo `IG_` vía
pydantic-settings. La lista completa y comentada está en
[`.env.example`](.env.example).

En el stack de compose el contenedor no lee `.env`: `compose.yaml` le pasa al
gateway esas variables una a una y sin valor, así que las que estén definidas en
`.env` (o en el entorno) llegan, y las que no, no llegan ni vacías y valen lo que
`Settings` traiga por defecto. Una definida vacía llega como cadena vacía: en un
ajuste numérico, booleano o de lista cerrada vale su valor por defecto, y en uno
de texto se queda vacía. No se usa `env_file`, que le daría también las
contraseñas de Postgres, Redis y Grafana. Una variable nueva solo hace algo en el
stack si se añade a esa lista (`tests/test_compose_env.py` lo comprueba). La base
de datos, Redis, Qdrant y las rutas de `config/` las fija `compose.yaml`.

## Migraciones de base de datos (Alembic)

El esquema se versiona con [Alembic](https://alembic.sqlalchemy.org/) y es
**la única fuente del esquema**: las revisiones viven en
[`alembic/versions/`](alembic/versions) y la URL de conexión se resuelve desde
`IG_DATABASE_URL` (entorno o `.env`), igual que en el gateway. El gateway no
crea tablas al arrancar: si faltan, falla en el arranque con un mensaje que
remite a `alembic upgrade head` (antes `create_all` las creaba sin
`alembic_version`, y la primera migración real fallaba con "table already
exists"). `IG_DB_AUTO_CREATE=true` recupera el `create_all` solo para
desarrollo local; los tests lo usan.

- **Docker**: el entrypoint de la imagen ejecuta `alembic upgrade head` antes
  de arrancar uvicorn (`IG_RUN_MIGRATIONS=false` lo desactiva si migra otro
  job o hay varias réplicas; en el stack de compose se pone en `.env`, que
  `compose.yaml` se la pasa al contenedor).
- **Sin Docker**: `alembic upgrade head` (o `make migrate`) antes del primer
  arranque y tras cada actualización.
- **BD creada con versiones anteriores** (tablas sin `alembic_version`): el
  gateway arranca avisando; ejecuta `alembic stamp head` una vez para que las
  próximas migraciones apliquen.

```bash
# Aplicar las migraciones pendientes (equivale a make migrate)
alembic upgrade head

# Tras cambiar los modelos de src/inferagate/db.py: generar la revisión,
# revisarla a mano y aplicarla
alembic revision --autogenerate -m "describe el cambio"
alembic upgrade head

# Comprobar que BD y modelos están alineados (útil en CI/despliegues)
alembic check
```

## Evaluación (canarias)

`evals/golden/*.yaml` contiene **8 prompts canarios** con criterios
deterministas (`contains`, `regex`, `json_valid`, `max_latency_ms`): factual,
JSON estructurado, aritmética, gramática ES, extracción de fechas, resumen,
negativa segura ante inyección y traducción.

```bash
# Contra el gateway local (make canary hace esto mismo)
python -m inferagate.evals.canary_runner \
  --base-url http://localhost:8000 --api-key ig-TU_CLAVE \
  --alias cheap --report canary_report.md --threshold 0.8
```

El runner genera un **informe markdown** y devuelve exit code ≠ 0 si la tasa de
aciertos cae del umbral. Se lanza **a mano**: `make canary` contra el gateway
local, o el workflow [`canary.yml`](.github/workflows/canary.yml)
(`workflow_dispatch`, input `alias`) contra el gateway desplegado, que publica
el informe como artefacto y, si falla, abre un issue automático con él
(peter-evans/create-issue-from-file). Así, degradar un alias (p. ej. cambiar el
backend de `quality`) se detecta antes que en producción.

No hay ejecución programada: el workflow necesita los secrets `INFERAGATE_URL`
e `INFERAGATE_API_KEY` y un gateway accesible desde GitHub (detrás de un proxy,
porque escucha en `127.0.0.1`). Cuando existan ambos, basta con descomentar el
bloque `schedule` (cron cada 6 h) en `canary.yml`.

## Observabilidad (Prometheus/Grafana)

- `GET /metrics` expone: histograma de **latencia** por alias/backend,
  **TTFT** en streaming, contadores de **tokens** (in/out), **coste €**,
  eventos de **caché** (hit/miss por tipo) y **ahorro €**, eventos de
  guardarraíles y gauge de **estado de breakers** (0 closed / 1 half-open /
  2 open).
- Prometheus scrapea el gateway cada 15 s ([`prometheus/prometheus.yml`](prometheus/prometheus.yml)).
- Grafana se aprovisiona solo (datasource + dashboard) desde
  [`dashboards/inferagate.json`](dashboards/inferagate.json): p95 por alias,
  req/s, tokens/s, coste acumulado y €/hora, **ahorro por caché**, hit-rate,
  TTFT p95 y timeline de breakers. Acceso: `http://localhost:3000`
  (credenciales en `.env`).
- Logs estructurados JSON **sin contenido de prompts** (activable solo en
  local con `IG_LOG_PROMPTS=true`).

## Despliegue a producción

El patrón del portfolio: el VPS ejecuta InferaGate como **pasarela pública** y
el resto de proyectos (NormaRAG, AgentMesh, DocuStruct…) apuntan su
`base_url` OpenAI a ella. Sin GPU en el VPS, los alias enrutan a proveedores
API; cuando la máquina local con GPU está disponible, se añade como backend
(vía `extra_hosts: host-gateway` o túnel SSH) y los alias `local-only`/`cheap`
la priorizan.

```bash
# En el VPS (una vez): clonar, copiar .env de producción y levantar
git clone https://github.com/jaisato/inferagate ~/inferagate
cd ~/inferagate && cp .env.example .env
vim .env    # POSTGRES_PASSWORD, REDIS_PASSWORD, GRAFANA_ADMIN_PASSWORD: openssl rand -hex 32
docker compose pull gateway && docker compose up -d   # imagen de GHCR (make up la construiría)
docker compose exec gateway python scripts/create_key.py --name normarag --budget 20
```

Después, cada release (`git tag v0.2.0 && git push --tags`) publica la imagen
en GHCR y el workflow [`deploy-vps.yml`](.github/workflows/deploy-vps.yml)
(sobre el reutilizable `deploy-vps` de
[`jaisato/.github`](https://github.com/jaisato/.github)) entra por SSH en
`~/inferagate`, hace `docker compose pull gateway && up -d gateway` (solo se
recrea el gateway; redis, postgres, prometheus y grafana no se tocan), consulta
`http://localhost:8000/health` **desde el VPS** con reintentos y, si no
responde, vuelve a la imagen anterior y falla. La etiqueta se exporta al
compose como `IMAGE_TAG` (`image: ghcr.io/jaisato/inferagate:${IMAGE_TAG:-latest}`):
tras un release se despliega la etiqueta exacta del tag (`v0.2.0`, que
`docker.yml` publica junto a `0.2.0`, `0.2` y `latest`), así que relanzar un
despliegue antiguo vuelve a esa versión; a mano (`workflow_dispatch`, input
`tag`) se puede desplegar o recuperar cualquier versión publicada. Antes de usar
el input `tag`, el `compose.yaml` del VPS debe ser ya el del repositorio (el que
lee `IMAGE_TAG`). El job usa el environment `production` de GitHub.

**Secrets de GitHub Actions necesarios** (del repositorio):

| Secret | Usado por | Descripción |
|---|---|---|
| `INFERAGATE_URL` | canary | URL pública del gateway (https://…) |
| `INFERAGATE_API_KEY` | canary, load-test | API key dedicada a CI (presupuesto pequeño) |
| `DEPLOY_HOST` | deploy-vps | IP/host del VPS |
| `DEPLOY_USER` | deploy-vps | Usuario SSH de despliegue |
| `DEPLOY_SSH_KEY` | deploy-vps | Clave privada SSH OpenSSH sin passphrase (solo despliegue) |
| `DEPLOY_HOST_KEY` | deploy-vps | Huella del VPS: salida de `ssh-keyscan -t ed25519 <host>` (sin ella el job falla; no hay `ssh-keyscan` de respaldo) |

**Red y secretos del stack.** `compose.yaml` no arranca si falta
`POSTGRES_PASSWORD`, `REDIS_PASSWORD` o `GRAFANA_ADMIN_PASSWORD` (no hay
valores por defecto) y publica Redis, Postgres, Qdrant, Prometheus, Grafana y
Ollama solo en `127.0.0.1` (Grafana desde fuera: `ssh -L 3000:127.0.0.1:3000
<vps>`). El gateway también escucha en loopback (`IG_BIND_ADDRESS=127.0.0.1`):
delante va un proxy inverso con TLS automático y rate limiting por IP
(TODO(jairo) también a nivel de aplicación). Con Caddy en el host:

```text
gateway.example.com {
    # /metrics no tiene autenticación: es para el Prometheus del stack, que lo
    # lee por la red interna de compose (gateway:8000), no por el proxy.
    respond /metrics 404
    reverse_proxy 127.0.0.1:8000
}
```

`/metrics` no pide clave (Prometheus lo lee directamente en `gateway:8000`), así
que el proxy no debe publicarlo: con un `reverse_proxy` a secas, cualquiera veía
desde fuera los backends de cada alias, el estado de sus breakers, el volumen de
peticiones y el gasto en €. Si el proxy corre en Docker (p. ej. Traefik),
conéctalo a la red del compose, apunta a `gateway:8000` y excluye igualmente
`/metrics`. `IG_BIND_ADDRESS=0.0.0.0` publica el puerto en todas
las interfaces: úsalo solo con un firewall de red delante (Docker se salta las
reglas de UFW del host).

Al actualizar un despliegue existente: añade `REDIS_PASSWORD` al `.env` y, si
hoy se llega directamente al puerto 8000, pon el proxy (o `IG_BIND_ADDRESS`).
Postgres y Grafana solo aplican su contraseña al crear el volumen: si los
volúmenes se crearon con los antiguos valores por defecto, cámbiala dentro del
servicio (`ALTER USER inferagate PASSWORD '…'`,
`grafana cli admin reset-admin-password …`) o recrea el volumen.

## CI/CD

La CI y el despliegue usan los workflows reutilizables de
[`jaisato/.github`](https://github.com/jaisato/.github) (`python-ci` y
`deploy-vps`); aquí solo se pasan las entradas que distinguen a este repo.

| Workflow | Disparador | Qué hace |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | push a `master`/PR | `python-ci`: ruff + mypy + pytest en 3.12 (backends mockeados con respx, cobertura ≥ 90 %) + pip-audit informativo + build de validación de la imagen. Job propio: actionlint y `docker compose config` |
| [`canary.yml`](.github/workflows/canary.yml) | manual (input `alias`) | Evals canarias contra el gateway desplegado; issue automático si hay regresión. Programable descomentando `schedule` |
| [`docker.yml`](.github/workflows/docker.yml) | tag `v*` | Reutiliza `ci.yml` y, si pasa, build multi-stage → GHCR `ghcr.io/jaisato/inferagate` (`vX.Y.Z`, `X.Y.Z`, `X.Y`, `latest`) |
| [`deploy-vps.yml`](.github/workflows/deploy-vps.yml) | tras docker / manual (input `tag`) | `deploy-vps`: SSH al VPS, `compose pull gateway && up -d gateway` con la etiqueta del release, `/health` con reintentos y rollback a la imagen anterior |
| [`load-test.yml`](.github/workflows/load-test.yml) | manual | k6 dockerizado contra staging (`load/k6_chat.js`) con resumen como artefacto |

Las acciones de terceros van ancladas al SHA del commit (con la versión en un
comentario) y [`dependabot.yml`](.github/dependabot.yml) las actualiza cada
semana. Para validar los workflows en local:

```bash
uvx --from actionlint-py actionlint .github/workflows/*.yml
```

## Puntos de extensión

Marcados en el código como `TODO(jairo)`:

- **Panel de administración web** (claves, consumo, breakers en vivo).
- **OpenTelemetry** end-to-end (trazas gateway→backend con contexto).
- **litellm SDK** como adaptador para proveedores no OpenAI-compatible.
- **Moderación Llama-Guard-3-1B** (CPU, grupo `guard`, import lazy) como
  tercera capa de guardarraíles.
- **Análisis A/B automático**: informe de calidad/latencia por grupo a partir
  de la etiqueta `ab_group` de la tabla `usage`.
- **Rate limiting por IP** además del presupuesto por clave.
- **Multi-región**: réplicas del gateway con Redis/Postgres compartidos.
- Tokenizer real para usage estimado en streaming sin `usage` del backend.

## Estructura

```text
inferagate/
├── compose.yaml                  # stack: gateway, redis, postgres, prometheus,
│                                 #   grafana; profiles: semantic (qdrant), gpu (ollama)
├── Dockerfile                    # multi-stage, usuario no root
├── Makefile                      # up/down/test/lint/bench/canary/load/seed
├── config/
│   ├── models.yaml               # alias → cadena de backends (+ A/B opcional)
│   └── prices.yaml               # €/1M tokens por modelo real
├── src/inferagate/
│   ├── app.py                    # fábrica FastAPI (create_app)
│   ├── settings.py               # pydantic-settings (prefijo IG_)
│   ├── config.py                 # validación Pydantic de models/prices.yaml
│   ├── db.py                     # SQLAlchemy: api_keys, usage
│   ├── api/openai_compat.py      # /v1/chat/completions (SSE), /v1/embeddings, /v1/models
│   ├── auth/middleware.py        # Bearer + presupuesto (aviso 80 %, 429 al 100 %)
│   ├── auth/budget.py            # ledger: reserva del coste estimado y liquidación
│   ├── routing/
│   │   ├── router.py             # alias → cadena priorizada
│   │   ├── breaker.py            # circuit breaker closed/open/half-open
│   │   ├── ab.py                 # A/B ponderado con etiqueta en usage
│   │   └── providers/openai_like.py  # passthrough httpx (stream incluido)
│   ├── cache/
│   │   ├── exact.py              # sha256 canónico + Redis TTL + política
│   │   └── semantic.py           # fastembed + Qdrant (lazy, umbral 0.95, TTL + purga)
│   ├── guardrails/
│   │   ├── pii.py                # DNI/NIE (mod 23), IBAN, email, teléfono ES
│   │   └── injection.py          # score heurístico por patrones
│   ├── telemetry/                # metrics.py, logs.py (JSON), cost.py
│   └── evals/canary_runner.py    # runner de canarias (informe md + exit code)
├── evals/golden/                 # 8 prompts canarios con criterios
├── benchmarks/                   # bench.py (TTFT/TPS/latencia) + metodología
├── scripts/                      # create_key.py, seed_demo.py
├── dashboards/inferagate.json    # dashboard Grafana versionado
├── prometheus/prometheus.yml
├── grafana/provisioning/         # datasource + carga del dashboard
├── load/k6_chat.js               # escenario de carga k6
├── docs/adr/                     # 3 decisiones de arquitectura
├── tests/                        # 79 tests (respx; sin red ni GPU)
└── .github/workflows/            # ci, canary, docker, deploy-vps, load-test
```

## Licencia

[MIT](LICENSE) © 2026 Jairo Sarabia
