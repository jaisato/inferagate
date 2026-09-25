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
- Contadores hit/miss y ahorro € acumulado en métricas Prometheus.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from inferagate.cache.exact import normalize_messages, relevant_params, valid_entry
from inferagate.settings import Settings
from inferagate.telemetry.metrics import CACHE_EVENTS, CACHE_SAVED_EUR

logger = logging.getLogger("inferagate.cache.semantic")

SCOPE_FIELD = "scope"  # payload con el ámbito (API key) de cada entrada


def conversation_text(payload: dict[str, Any]) -> str:
    """Texto canónico de la conversación para embeber (roles + contenidos)."""
    partes = [
        f"{m['role']}: {m['content']}" for m in normalize_messages(payload.get("messages", []))
    ]
    return "\n".join(partes)


def _scope_filter(scope: str | None) -> Any:
    """Filtro de Qdrant que limita la búsqueda al ámbito de la clave llamante.

    None (ámbito anónimo) solo casa con entradas guardadas sin clave; las
    anteriores al aislamiento (sin campo `scope`) no casan con ningún ámbito.
    """
    from qdrant_client import models  # lazy

    condicion: models.Condition
    if scope is None:
        condicion = models.IsNullCondition(is_null=models.PayloadField(key=SCOPE_FIELD))
    else:
        condicion = models.FieldCondition(key=SCOPE_FIELD, match=models.MatchValue(value=scope))
    return models.Filter(must=[condicion])


class SemanticCache:
    """Caché por similitud. Se instancia siempre; se activa si hay dependencias."""

    RETRY_COOLDOWN_SECONDS = 60.0  # espera tras un fallo transitorio de Qdrant

    def __init__(self, settings: Settings, clock=time.monotonic) -> None:
        self._settings = settings
        self._enabled = settings.semantic_cache_enabled
        # Any: dependencias opcionales (fastembed/qdrant) cargadas de forma lazy.
        self._embedder: Any = None
        self._client: Any = None
        self._ready = False
        self._clock = clock
        self._retry_at = 0.0  # instante monotónico del próximo reintento permitido

    @property
    def enabled(self) -> bool:
        return self._enabled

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
            # Índice de tenant (Qdrant >= 1.11) para el filtro por clave de lookup().
            self._client.create_payload_index(
                collection_name=self._settings.semantic_collection,
                field_name=SCOPE_FIELD,
                field_schema=models.KeywordIndexParams(
                    type=models.KeywordIndexType.KEYWORD, is_tenant=True
                ),
            )
            self._ready = True
            return True
        except Exception as exc:  # Qdrant caído → cooldown y reintento, gateway vivo
            self._retry_at = self._clock() + self.RETRY_COOLDOWN_SECONDS
            logger.warning(
                "caché semántica no disponible, se reintentará",
                extra={"error": str(exc), "cooldown_s": self.RETRY_COOLDOWN_SECONDS},
            )
            return False

    def _embed(self, texto: str) -> list[float]:
        return list(next(iter(self._embedder.embed([texto]))))

    def lookup(
        self, model_real: str, payload: dict[str, Any], scope: str | None = None
    ) -> dict[str, Any] | None:
        """Busca una respuesta compatible por similitud en el ámbito `scope`. None si miss."""
        if not self._ensure():
            return None
        try:
            vector = self._embed(conversation_text(payload))
            options = dict(
                collection_name=self._settings.semantic_collection,
                query_filter=_scope_filter(scope),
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
        """Guarda la respuesta con su ámbito y sus parámetros (aislamiento y compatibilidad)."""
        if not self._ensure():
            return
        from qdrant_client import models  # lazy

        try:
            self._client.upsert(
                collection_name=self._settings.semantic_collection,
                points=[
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=self._embed(conversation_text(payload)),
                        payload={
                            SCOPE_FIELD: scope,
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

    @staticmethod
    def record_savings(eur: float) -> None:
        if eur > 0:
            CACHE_SAVED_EUR.inc(eur)
