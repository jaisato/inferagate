"""Caché semántica con dobles de fastembed y Qdrant: umbral, compatibilidad de
parámetros, degradación sin dependencias y métrica de errores. No requiere el
grupo opcional `semantic` instalado."""

from __future__ import annotations

import sys
import types

from prometheus_client import REGISTRY

from inferagate.cache.exact import relevant_params
from inferagate.cache.semantic import SemanticCache
from inferagate.settings import Settings


class EmbedderFalso:
    """Doble de fastembed.TextEmbedding: vector fijo determinista."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name

    def embed(self, textos):
        for _ in textos:
            yield [1.0, 0.0]


class HitFalso:
    def __init__(self, score: float, payload: dict) -> None:
        self.score = score
        self.payload = payload


class PuntoFalso:
    def __init__(self, id, vector, payload) -> None:  # noqa: A002 - firma de qdrant
        self.id = id
        self.vector = vector
        self.payload = payload


class QdrantFalso:
    """Doble de QdrantClient: búsqueda programable y upsert en memoria."""

    instancias: list[QdrantFalso] = []

    def __init__(self, url: str | None = None) -> None:
        self.points: list[PuntoFalso] = []
        self.search_hits: list[HitFalso] = []
        self.search_error: Exception | None = None
        self.upsert_error: Exception | None = None
        self.search_kwargs: dict | None = None
        self.payload_indexes: list[dict] = []
        self.deletes: list = []
        QdrantFalso.instancias.append(self)

    def collection_exists(self, name: str) -> bool:
        return True

    def create_collection(self, **kwargs) -> None:
        pass

    def create_payload_index(self, **kwargs) -> None:
        self.payload_indexes.append(kwargs)

    def search(self, **kwargs):
        if self.search_error is not None:
            raise self.search_error
        self.search_kwargs = kwargs
        umbral = kwargs.get("score_threshold", 0.0)
        return [h for h in self.search_hits if h.score >= umbral]

    def upsert(self, collection_name: str, points: list[PuntoFalso]) -> None:
        if self.upsert_error is not None:
            raise self.upsert_error
        # Id determinista: el mismo punto se sobrescribe, como en Qdrant.
        nuevos = {p.id for p in points}
        self.points = [p for p in self.points if p.id not in nuevos] + list(points)

    def delete(self, collection_name: str, points_selector) -> None:
        self.deletes.append(points_selector)


MODELS_FALSO = types.SimpleNamespace(
    VectorParams=lambda **kw: kw,
    Distance=types.SimpleNamespace(COSINE="cosine"),
    PointStruct=PuntoFalso,
    KeywordIndexParams=lambda **kw: kw,
    KeywordIndexType=types.SimpleNamespace(KEYWORD="keyword"),
    PayloadSchemaType=types.SimpleNamespace(FLOAT="float"),
    Filter=lambda **kw: kw,
    FieldCondition=lambda **kw: kw,
    MatchValue=lambda **kw: kw,
    Range=lambda **kw: kw,
    IsNullCondition=lambda **kw: kw,
    IsEmptyCondition=lambda **kw: kw,
    PayloadField=lambda **kw: kw,
    FilterSelector=lambda **kw: kw,
)

LEJOS = 4_102_444_800.0  # 2100-01-01: caducidad "nunca" para los dobles


def _almacenado(model: str, params: dict, entry, scope=None, expires_at: float = LEJOS) -> dict:
    """Payload tal y como lo guardaría store(): con ámbito y caducidad."""
    return {"scope": scope, "expires_at": expires_at, "model": model, "params": params,
            "entry": entry}


def _instalar_fakes(monkeypatch) -> None:
    QdrantFalso.instancias = []
    monkeypatch.setitem(
        sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=EmbedderFalso)
    )
    monkeypatch.setitem(
        sys.modules,
        "qdrant_client",
        types.SimpleNamespace(QdrantClient=QdrantFalso, models=MODELS_FALSO),
    )


def _cache_listo(monkeypatch) -> tuple[SemanticCache, QdrantFalso]:
    _instalar_fakes(monkeypatch)
    cache = SemanticCache(Settings(semantic_cache_enabled=True))
    assert cache._ensure()
    return cache, QdrantFalso.instancias[0]


def _payload(contenido: str = "hola", **params) -> dict:
    base: dict = {"messages": [{"role": "user", "content": contenido}]}
    base.update(params)
    return base


def _metrica(result: str) -> float:
    valor = REGISTRY.get_sample_value(
        "inferagate_cache_events_total", {"cache": "semantic", "result": result}
    )
    return valor or 0.0


def test_disabled_if_fastembed_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)  # import → ImportError
    cache = SemanticCache(Settings(semantic_cache_enabled=True))
    assert cache.lookup("model-a", _payload()) is None
    assert not cache.enabled


def test_disabled_if_qdrant_unreachable(monkeypatch):
    """Qdrant caído: la petición degrada a miss y la caché queda en cooldown
    (sigue habilitada para reintentar; ver test_runtime_resilience.py)."""

    class QdrantCaido:
        def __init__(self, url: str | None = None) -> None:
            raise ConnectionError("qdrant no responde")

    monkeypatch.setitem(
        sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=EmbedderFalso)
    )
    monkeypatch.setitem(
        sys.modules,
        "qdrant_client",
        types.SimpleNamespace(QdrantClient=QdrantCaido, models=MODELS_FALSO),
    )
    cache = SemanticCache(Settings(semantic_cache_enabled=True))
    assert cache.lookup("model-a", _payload()) is None
    assert cache.enabled  # fallo transitorio: no se deshabilita para siempre
    assert not cache._ready


def test_lookup_returns_none_on_qdrant_error(monkeypatch):
    cache, qdrant = _cache_listo(monkeypatch)
    qdrant.search_error = RuntimeError("búsqueda rota")
    antes = _metrica("error")
    assert cache.lookup("model-a", _payload()) is None
    assert cache.enabled  # error puntual: la caché sigue activa
    assert _metrica("error") == antes + 1


def test_hit_at_threshold(monkeypatch):
    cache, qdrant = _cache_listo(monkeypatch)
    payload = _payload("hola mundo", temperature=0.1)
    entrada = {"response": {"id": "r1"}, "cost_eur": 0.4}
    qdrant.search_hits = [
        HitFalso(0.95, _almacenado("model-a", relevant_params(payload), entrada))
    ]
    antes = _metrica("hit")
    assert cache.lookup("model-a", payload) == entrada
    assert _metrica("hit") == antes + 1
    # El umbral configurado (0.95 por defecto) viaja a la búsqueda.
    assert qdrant.search_kwargs["score_threshold"] == 0.95


def test_miss_below_threshold(monkeypatch):
    cache, qdrant = _cache_listo(monkeypatch)
    payload = _payload("hola mundo", temperature=0.1)
    qdrant.search_hits = [
        HitFalso(0.94, _almacenado("model-a", relevant_params(payload), {}))
    ]
    antes = _metrica("miss")
    assert cache.lookup("model-a", payload) is None
    assert _metrica("miss") == antes + 1


def test_params_mismatch_returns_none(monkeypatch):
    cache, qdrant = _cache_listo(monkeypatch)
    almacenado = _payload("hola mundo", temperature=0.9)
    consulta = _payload("hola mundo", temperature=0.1)
    qdrant.search_hits = [
        HitFalso(0.99, _almacenado("model-a", relevant_params(almacenado), {}))
    ]
    assert cache.lookup("model-a", consulta) is None


def test_store_and_retrieve_entry(monkeypatch):
    cache, qdrant = _cache_listo(monkeypatch)
    payload = _payload("hola mundo", temperature=0.0)
    entrada = {"response": {"id": "r1"}, "tokens_in": 7}
    cache.store("model-a", payload, entrada)
    assert len(qdrant.points) == 1
    qdrant.search_hits = [HitFalso(1.0, qdrant.points[0].payload)]
    assert cache.lookup("model-a", payload) == entrada


def test_store_failure_increments_error_metric(monkeypatch):
    cache, qdrant = _cache_listo(monkeypatch)
    qdrant.upsert_error = RuntimeError("upsert roto")
    antes = _metrica("error")
    cache.store("model-a", _payload(), {"response": {}})  # no debe lanzar
    assert _metrica("error") == antes + 1


def test_query_points_only_client_can_return_cached_response(monkeypatch):
    cache, _ = _cache_listo(monkeypatch)
    payload = _payload("hola", temperature=0.0)
    entry = {"response": {"id": "cached"}, "tokens_in": 2}
    class QueryClient:
        def query_points(self, **kwargs):
            assert kwargs["query"] == [1.0, 0.0]
            return types.SimpleNamespace(points=[HitFalso(1.0, _almacenado(
                "model-a", relevant_params(payload), entry
            ))])
    cache._client = QueryClient()
    assert cache.lookup("model-a", payload) == entry


def test_semantic_cache_ignores_corrupt_entry_and_uses_next_hit(monkeypatch):
    cache, qdrant = _cache_listo(monkeypatch)
    payload = _payload()
    good = {"response": {"id": "good"}}
    qdrant.search_hits = [HitFalso(1.0, _almacenado("model-a", relevant_params(payload), entry))
                          for entry in [{"response": {}, "tokens_in": "broken"}, good]]
    assert cache.lookup("model-a", payload) == good


def test_round_trip_with_real_in_memory_qdrant():
    import pytest
    qdrant = pytest.importorskip("qdrant_client")
    from qdrant_client import models
    settings = Settings(semantic_cache_enabled=True)
    client = qdrant.QdrantClient(":memory:")
    try:
        client.create_collection(settings.semantic_collection,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
        cache = SemanticCache(settings)
        cache._client, cache._embedder, cache._ready = client, EmbedderFalso(), True
        payload = _payload("same query", temperature=0.0)
        entry = {"response": {"id": "round-trip"}, "tokens_in": 2}
        cache.store("model-a", payload, entry)
        assert cache.lookup("model-a", payload) == entry
    finally:
        client.close()
