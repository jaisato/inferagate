"""Caché semántica: fastembed (embedding pequeño multilingüe) + Qdrant.

Imports lazy: el módulo se puede importar sin `fastembed`/`qdrant-client`
instalados (grupo opcional `semantic`); en ese caso la caché queda deshabilitada
con un aviso. Diseño (ver ADR-0003):

- Se embebe la conversación normalizada y se busca por similitud coseno con
  umbral 0.95 (configurable).
- Un hit solo es válido si los *parámetros relevantes* y el modelo real
  coinciden exactamente con los de la entrada almacenada (compatibilidad).
- Aislamiento por API key: cada entrada guarda el ámbito de la clave que la
  generó (`scope`, con índice de tenant en Qdrant) y la búsqueda filtra por él;
  una clave nunca recibe respuestas de otra ni puede sondear qué preguntó otra.
- Caducidad: cada entrada lleva `expires_at` (epoch, `semantic_cache_ttl_seconds`)
  y la búsqueda filtra por él; las caducadas (y las anteriores a este campo)
  se purgan de forma oportunista al escribir, cada `PURGE_INTERVAL_SECONDS`.
- Sin crecimiento por repetición: el id del punto es determinista (uuid5 de la
  clave canónica de la caché exacta), así que re-cachear la misma petición
  sobrescribe el punto en vez de añadir otro.
- Contadores hit/miss y ahorro € acumulado en métricas Prometheus.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from inferagate.cache.exact import build_key, normalize_messages, relevant_params, valid_entry
from inferagate.settings import Settings
from inferagate.telemetry.metrics import CACHE_EVENTS, CACHE_SAVED_EUR

logger = logging.getLogger("inferagate.cache.semantic")

SCOPE_FIELD = "scope"  # payload con el ámbito (API key) de cada entrada
EXPIRES_FIELD = "expires_at"  # payload con el instante (epoch s) de caducidad
# Namespace fijo para uuid5: el id de un punto depende solo de su clave canónica.
_POINT_NAMESPACE = uuid.UUID("6f1c9a4e-2d3b-4c1a-9e6f-8b7a5d4c3e21")


def conversation_text(payload: dict[str, Any]) -> str:
    """Texto canónico de la conversación para embeber (roles + contenidos)."""
    partes = [
        f"{m['role']}: {m['content']}" for m in normalize_messages(payload.get("messages", []))
    ]
    return "\n".join(partes)


def point_id(model_real: str, payload: dict[str, Any], scope: str | None) -> str:
    """Id determinista del punto: la misma petición (y ámbito) → el mismo punto."""
    return str(uuid.uuid5(_POINT_NAMESPACE, build_key(model_real, payload, scope)))


def _scope_condition(scope: str | None) -> Any:
    """Condición de Qdrant que limita al ámbito de la clave llamante.

    None (ámbito anónimo) solo casa con entradas guardadas sin clave; las
    anteriores al aislamiento (sin campo `scope`) no casan con ningún ámbito.
    """
    from qdrant_client import models  # lazy

    if scope is None:
        return models.IsNullCondition(is_null=models.PayloadField(key=SCOPE_FIELD))
    return models.FieldCondition(key=SCOPE_FIELD, match=models.MatchValue(value=scope))


def _lookup_filter(scope: str | None, now: float) -> Any:
    """Ámbito de la clave y no caducada (`expires_at > now`).

    Las entradas sin `expires_at` (anteriores a la caducidad) no casan: quedan
    invisibles hasta que la purga las elimine.
    """
    from qdrant_client import models  # lazy

    return models.Filter(
        must=[
            _scope_condition(scope),
            models.FieldCondition(key=EXPIRES_FIELD, range=models.Range(gt=now)),
        ]
    )


def _purge_filter(now: float) -> Any:
    """Caducadas (`expires_at < now`) o sin campo de caducidad (legado)."""
    from qdrant_client import models  # lazy

    return models.Filter(
        should=[
            models.FieldCondition(key=EXPIRES_FIELD, range=models.Range(lt=now)),
            models.IsEmptyCondition(is_empty=models.PayloadField(key=EXPIRES_FIELD)),
        ]
    )


class SemanticCache:
    """Caché por similitud. Se instancia siempre; se activa si hay dependencias."""

    RETRY_COOLDOWN_SECONDS = 60.0  # espera tras un fallo transitorio de Qdrant
    PURGE_INTERVAL_SECONDS = 300.0  # cadencia máxima de la purga de caducadas

    def __init__(
        self, settings: Settings, clock=time.monotonic, wall_clock=time.time
    ) -> None:
        self._settings = settings
        self._enabled = settings.semantic_cache_enabled
        # Any: dependencias opcionales (fastembed/qdrant) cargadas de forma lazy.
        self._embedder: Any = None
        self._client: Any = None
        self._ready = False
        self._clock = clock  # monotónico: cooldowns y cadencia de purga
        self._wall_clock = wall_clock  # epoch: `expires_at` es absoluto y viaja a Qdrant
        self._retry_at = 0.0  # instante monotónico del próximo reintento permitido
        self._next_purge_at = 0.0  # instante monotónico de la próxima purga permitida

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def ttl_seconds(self) -> float:
        return float(self._settings.semantic_cache_ttl_seconds)

    def _ensure(self) -> bool:
        """Inicialización perezosa de fastembed y Qdrant. False si no disponible.

        Un fallo transitorio (Qdrant caído) programa un reintento tras el
        cooldown; la ausencia de dependencias deshabilita de forma permanente.
        """
        if not self._enabled:
            return False
        if self._ready:
            return True
        if self._clock() < self._retry_at:
            return False  # fallo transitorio reciente: en cooldown
        try:
            from fastembed import TextEmbedding  # import lazy (grupo `semantic`)
            from qdrant_client import QdrantClient, models
        except ImportError:
            logger.warning(
                "caché semántica activada pero faltan dependencias; "
                "instala `pip install inferagate[semantic]`"
            )
            self._enabled = False
            return False
        try:
            self._embedder = TextEmbedding(model_name=self._settings.semantic_embedding_model)
            self._client = QdrantClient(url=self._settings.qdrant_url)
            dim = len(next(iter(self._embedder.embed(["dimensión"]))))
            if not self._client.collection_exists(self._settings.semantic_collection):
                self._client.create_collection(
                    collection_name=self._settings.semantic_collection,
                    vectors_config=models.VectorParams(
                        size=dim, distance=models.Distance.COSINE
                    ),
                )
            self.create_indexes()
            self._ready = True
            return True
        except Exception as exc:  # Qdrant caído → cooldown y reintento, gateway vivo
            self._retry_at = self._clock() + self.RETRY_COOLDOWN_SECONDS
            logger.warning(
                "caché semántica no disponible, se reintentará",
                extra={"error": str(exc), "cooldown_s": self.RETRY_COOLDOWN_SECONDS},
            )
            return False

    def create_indexes(self) -> None:
        """Índices de payload para los filtros de lookup() (idempotente)."""
        from qdrant_client import models  # lazy

        # Índice de tenant (Qdrant >= 1.11) para el filtro por clave.
        self._client.create_payload_index(
            collection_name=self._settings.semantic_collection,
            field_name=SCOPE_FIELD,
            field_schema=models.KeywordIndexParams(
                type=models.KeywordIndexType.KEYWORD, is_tenant=True
            ),
        )
        # Índice numérico para el filtro/purga por caducidad.
        self._client.create_payload_index(
            collection_name=self._settings.semantic_collection,
            field_name=EXPIRES_FIELD,
            field_schema=models.PayloadSchemaType.FLOAT,
        )

    def _embed(self, texto: str) -> list[float]:
        return list(next(iter(self._embedder.embed([texto]))))

    def lookup(
        self, model_real: str, payload: dict[str, Any], scope: str | None = None
    ) -> dict[str, Any] | None:
        """Busca una respuesta compatible por similitud en el ámbito `scope`. None si miss."""
        if not self._ensure():
            return None
        ahora = self._wall_clock()
        try:
            vector = self._embed(conversation_text(payload))
            options = dict(
                collection_name=self._settings.semantic_collection,
                query_filter=_lookup_filter(scope, ahora),
                limit=3,
                score_threshold=self._settings.semantic_cache_threshold,
                with_payload=True,
            )
            if hasattr(self._client, "query_points"):
                hits = self._client.query_points(query=vector, **options).points
            else:
                hits = self._client.search(query_vector=vector, **options)
        except Exception as exc:
            logger.warning("búsqueda semántica falló", extra={"error": str(exc)})
            CACHE_EVENTS.labels(cache="semantic", result="error").inc()
            return None
        params = relevant_params(payload)
        for hit in hits:
            almacenado = hit.payload or {}
            if (
                almacenado.get(SCOPE_FIELD) == scope  # además del filtro de Qdrant
                and _vigente(almacenado.get(EXPIRES_FIELD), ahora)
                and almacenado.get("model") == model_real
                and almacenado.get("params") == params
                and valid_entry(almacenado.get("entry"))
            ):
                CACHE_EVENTS.labels(cache="semantic", result="hit").inc()
                return almacenado.get("entry")
        CACHE_EVENTS.labels(cache="semantic", result="miss").inc()
        return None

    def store(
        self,
        model_real: str,
        payload: dict[str, Any],
        entry: dict[str, Any],
        scope: str | None = None,
    ) -> None:
        """Guarda la respuesta con su ámbito, sus parámetros y su caducidad.

        El id es determinista: repetir la misma petición renueva el punto (y su
        caducidad) en vez de acumular duplicados.
        """
        if not self._ensure():
            return
        from qdrant_client import models  # lazy

        ahora = self._wall_clock()
        try:
            self._client.upsert(
                collection_name=self._settings.semantic_collection,
                points=[
                    models.PointStruct(
                        id=point_id(model_real, payload, scope),
                        vector=self._embed(conversation_text(payload)),
                        payload={
                            SCOPE_FIELD: scope,
                            EXPIRES_FIELD: ahora + self.ttl_seconds,
                            "model": model_real,
                            "params": relevant_params(payload),
                            "entry": entry,
                        },
                    )
                ],
            )
        except Exception as exc:
            logger.warning("no se pudo escribir en caché semántica", extra={"error": str(exc)})
            CACHE_EVENTS.labels(cache="semantic", result="error").inc()
            return
        self._maybe_purge(ahora)

    def _maybe_purge(self, ahora: float) -> None:
        """Borra las entradas caducadas como mucho una vez por intervalo.

        Se hace al escribir (ya estamos en threadpool con Qdrant a mano) para
        que la colección no crezca sin límite aunque nadie vuelva a leerla.
        """
        if self._clock() < self._next_purge_at:
            return
        self._next_purge_at = self._clock() + self.PURGE_INTERVAL_SECONDS
        try:
            self.purge_expired(ahora)
        except Exception as exc:  # la purga es mantenimiento: nunca afecta a la petición
            logger.warning("purga de caché semántica falló", extra={"error": str(exc)})

    def purge_expired(self, now: float | None = None) -> None:
        """Elimina los puntos caducados (o sin caducidad, anteriores al TTL)."""
        from qdrant_client import models  # lazy

        ahora = self._wall_clock() if now is None else now
        self._client.delete(
            collection_name=self._settings.semantic_collection,
            points_selector=models.FilterSelector(filter=_purge_filter(ahora)),
        )

    @staticmethod
    def record_savings(eur: float) -> None:
        if eur > 0:
            CACHE_SAVED_EUR.inc(eur)


def _vigente(expires_at: Any, ahora: float) -> bool:
    """Comprobación local de caducidad (además del filtro de Qdrant)."""
    try:
        return float(expires_at) > ahora
    except (TypeError, ValueError):
        return False  # sin campo o corrupto: nunca se sirve
