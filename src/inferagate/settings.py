"""Configuración central de InferaGate vía pydantic-settings.

Todas las variables de entorno usan el prefijo ``IG_`` (p. ej. ``IG_DATABASE_URL``).
Los ficheros declarativos (models.yaml / prices.yaml) se referencian por ruta.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from inferagate.api.image_size import MAX_TOKENS_IMAGEN_HIGH

# Límites de validación de las cotas de estimación de presupuesto.
MAX_TOKENS_COTA = 1_000_000_000  # como MAX_TOKENS_REPORTADOS: nada real se acerca
RAZON_ASCII_MIN = 0.1
RAZON_ASCII_MAX = 100.0


class Settings(BaseSettings):
    """Ajustes del gateway. Ver `.env.example` para la lista comentada."""

    model_config = SettingsConfigDict(
        env_prefix="IG_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    @model_validator(mode="before")
    @classmethod
    def _vacio_es_el_valor_por_defecto(cls, valores: Any) -> Any:
        """Un ajuste que no es de texto, definido vacío, vale su valor por defecto.

        `IG_CACHE_TTL_SECONDS=` en `.env` le llega al contenedor como cadena vacía
        (compose pasa las variables tal cual), y una cadena vacía no es un número, ni
        un booleano, ni una opción de una lista cerrada: el gateway no arrancaba.
        Dejarla vacía es ahora lo mismo que no ponerla.

        En un ajuste de texto la cadena vacía sí es un valor, y no se toca: con
        `IG_REDIS_URL=` el gateway arranca sin Redis, y con `IG_DATABASE_URL=` no
        arranca, que es mejor que usar la SQLite por defecto sin avisar. Por eso no se
        usa `env_ignore_empty` de pydantic-settings, que descarta también esas.
        """
        if not isinstance(valores, dict):
            return valores
        campos = cls.model_fields
        return {
            nombre: valor
            for nombre, valor in valores.items()
            if valor != "" or nombre not in campos or campos[nombre].annotation is str
        }

    # --- Núcleo ---
    app_name: str = "InferaGate"
    debug: bool = False

    # --- Persistencia ---
    database_url: str = "sqlite:///./inferagate.db"
    redis_url: str = "redis://localhost:6381/0"
    # Solo dev/tests: crea las tablas con create_all al arrancar. En cualquier
    # otro entorno el esquema lo gestiona Alembic (`alembic upgrade head`) y
    # el gateway se niega a arrancar si faltan las tablas.
    db_auto_create: bool = False

    # --- Configuración declarativa ---
    models_config_path: str = "config/models.yaml"
    prices_config_path: str = "config/prices.yaml"

    # --- Reintentos y fallback ---
    retry_max_attempts: int = 2  # reintentos por backend (además del intento inicial)
    retry_backoff_base: float = 0.25  # segundos; backoff exponencial: base * 2**n
    # 429/408 con Retry-After: se espera si es <= este máximo (segundos); si el
    # backend pide más, se salta al siguiente de la cadena sin esperar.
    retry_after_max_seconds: float = 2.0

    # --- Cliente HTTP hacia los backends ---
    # Conexiones simultáneas del pool compartido por TODOS los backends (las de
    # httpx por defecto: 100 y 20 en reposo). Cada stream ocupa una mientras dura.
    # Con el pool lleno, la petición espera conexión y, si vence, el gateway
    # responde 503 gateway_overloaded: es saturación propia, no un fallo del
    # backend (no cuenta en su breaker, ni se reintenta, ni salta a otro backend,
    # que usaría el mismo pool).
    http_max_connections: int = Field(default=100, ge=1)
    http_max_keepalive_connections: int = Field(default=20, ge=0)

    # --- Circuit breaker ---
    breaker_failure_threshold: int = 5  # fallos consecutivos para abrir
    breaker_cooldown_seconds: float = 30.0  # tiempo en abierto antes de half-open
    # Si la sonda de half-open no emite veredicto en este tiempo (petición
    # colgada, stream nunca iterado) cuenta como fallo y el breaker reabre.
    breaker_probe_timeout_seconds: float = 120.0

    # --- Caché exacta ---
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600
    cache_max_temperature: float = 0.2  # solo se cachea temperature <= umbral

    # --- Caché semántica (grupo opcional `semantic`) ---
    semantic_cache_enabled: bool = False
    semantic_cache_threshold: float = 0.95  # similitud coseno mínima
    semantic_cache_ttl_seconds: int = 3600  # caducidad de cada entrada (purga oportunista)
    qdrant_url: str = "http://localhost:6353"
    semantic_collection: str = "inferagate_semantic_cache"
    semantic_embedding_model: str = "intfloat/multilingual-e5-small"

    # --- Guardarraíles (modo por defecto al crear cada API key; sobrescribible por clave) ---
    pii_default_mode: Literal["off", "mask", "block"] = "mask"
    injection_default_mode: Literal["off", "log", "block"] = "log"
    injection_block_threshold: float = 0.7  # score >= umbral dispara la acción

    # --- Presupuestos ---
    # Las cotas de estimación (tokens) deben estar en [1, 1e9] y la razón ASCII
    # ser finita en [0.1, 100]: un 0, un negativo o una razón infinita
    # reservaría 0 (o menos) y la petición saltaría el presupuesto; un valor
    # enorme desbordaría el cálculo de coste (float). Se valida al arrancar.
    budget_warning_ratio: float = 0.8  # corte suave: cabecera de aviso
    default_monthly_budget_eur: float = 10.0
    # Tokens de salida supuestos al estimar el coste de una petición que no
    # fija max_tokens; la reserva usa esa estimación hasta conocer el uso real.
    budget_estimate_max_tokens: int = Field(default=1024, ge=1, le=MAX_TOKENS_COTA)
    # Parámetro con que se inyecta ese límite en la petición reenviada cuando el
    # cliente no fija `max_tokens` ni `max_completion_tokens`. "max_tokens" es
    # el compatible con vLLM/Ollama y la mayoría de backends OpenAI-compatibles;
    # los modelos de razonamiento de OpenAI lo rechazan y exigen
    # "max_completion_tokens". Cada backend puede sobrescribirlo en models.yaml
    # (`injected_limit_param`).
    budget_injected_limit_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    # Cota inferior de tokens de entrada por fichero (`file`) cuando el backend
    # no reporta usage: lo que cuenta un `file_id` (tamaño desconocido) y el
    # mínimo de un `file_data` en línea (sus bytes no acotan el texto extraído
    # de un PDF comprimido). Heurística de cota superior: súbela si hace falta.
    budget_estimate_file_ref_tokens: int = Field(default=8000, ge=1, le=MAX_TOKENS_COTA)
    # Cota inferior de tokens por audio en base64 de entrada (`input_audio` o
    # historial) sin usage del backend: sus bytes no acotan la duración
    # (bitrate desconocido). También es la reserva de salida de audio por
    # elección cuando se pide audio. Heurística: súbela si hay audios largos.
    budget_estimate_audio_tokens: int = Field(default=8000, ge=1, le=MAX_TOKENS_COTA)
    # Tokens por imagen (detail high/auto) sin usage del backend cuando no se
    # pueden leer sus dimensiones (URL, file_id, formato desconocido). Por
    # defecto, el máximo demostrado de la regla de teselas (8 teselas = 1445):
    # ninguna proporción cuesta más. Súbelo si tu proveedor factura distinto.
    budget_estimate_image_tokens: int = Field(
        default=MAX_TOKENS_IMAGEN_HIGH, ge=1, le=MAX_TOKENS_COTA
    )
    # Caracteres ASCII por token de la heurística que estima tokens sin usage
    # del backend. Solo se usa si tiktoken no está instalado o no conoce el
    # modelo; sobreestima a propósito: 1.0 = un token por byte (cota segura
    # de un BPE a nivel de byte). Instalar el extra `tokens` (tiktoken) da
    # estimaciones ajustadas; subir la razón (p. ej. 4) también, a costa de
    # infraestimar texto de alta entropía.
    # Rango [0.1, 100], finito: menos de 0.1 caracteres por token no tiene
    # sentido (1.0 = un token por byte ya es la cota conservadora) y una razón
    # diminuta desborda la división; ningún tokenizador promedia más de 100
    # caracteres ASCII por token, y una razón enorme (o inf) anularía la
    # estimación.
    budget_heuristic_ascii_chars_per_token: float = Field(
        default=1.0, ge=RAZON_ASCII_MIN, le=RAZON_ASCII_MAX, allow_inf_nan=False
    )

    # --- Telemetría / privacidad ---
    log_prompts: bool = False  # privacy by default: nunca contenido salvo debug explícito

    # --- Límites de la petición ---
    # Bytes máximos del cuerpo de /v1/chat/completions y /v1/embeddings (413 si se
    # superan). El cuerpo se lee entero en memoria para parsear el JSON: sin
    # límite, una sola petición autenticada de cientos de MB agotaba la memoria
    # del proceso. 32 MiB caben varias imágenes/audios en base64.
    max_request_bytes: int = Field(default=32 * 1024 * 1024, ge=1024)
