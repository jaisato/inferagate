"""Caducidad y crecimiento acotado de la caché semántica, contra Qdrant real en
memoria (qdrant-client local; se omite si el grupo `semantic` no está).

Antes cada escritura insertaba un punto nuevo con uuid4 y nada caducaba: la
colección crecía sin límite. Ahora el id deriva de la clave canónica de la
caché exacta (repetir = sobrescribir), cada punto lleva `expires_at`, la
búsqueda lo filtra y al escribir se purgan las caducadas y las legadas."""

from __future__ import annotations

import uuid
import warnings

import pytest

from inferagate.cache.exact import build_key
from inferagate.cache.semantic import EXPIRES_FIELD, SCOPE_FIELD, SemanticCache, point_id
from inferagate.settings import Settings
from tests.test_breaker import RelojFalso
from tests.test_semantic_cache import EmbedderFalso

qdrant_client = pytest.importorskip("qdrant_client")
from qdrant_client import models  # noqa: E402

T0 = 1_700_000_000.0  # epoch de partida del reloj de pared falso


class RelojPared(RelojFalso):
    def __init__(self, t: float = T0) -> None:
        self.t = t


@pytest.fixture
def entorno():
    """(cache, cliente en memoria, reloj de pared) con TTL de 1 h y purga cada 5 min."""
    settings = Settings(semantic_cache_enabled=True, semantic_cache_ttl_seconds=3600)
    client = qdrant_client.QdrantClient(":memory:")
    client.create_collection(
        settings.semantic_collection,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    pared = RelojPared()
    monotono = RelojFalso()
    cache = SemanticCache(settings, clock=monotono, wall_clock=pared)
    cache._client, cache._embedder, cache._ready = client, EmbedderFalso(), True
    with warnings.catch_warnings():  # el modo local avisa de que ignora los índices
        warnings.simplefilter("ignore", UserWarning)
        cache.create_indexes()  # valida los modelos de índice contra el cliente real
    try:
        yield cache, client, pared, monotono
    finally:
        client.close()


def _payload(texto: str = "misma pregunta", **params) -> dict:
    base: dict = {"messages": [{"role": "user", "content": texto}]}
    base.update(params)
    return base


def _count(cache: SemanticCache, client) -> int:
    return client.count(cache._settings.semantic_collection, exact=True).count


def test_point_id_is_deterministic_and_derived_from_exact_key():
    payload = _payload(temperature=0.0)
    esperado = str(uuid.uuid5(uuid.UUID("6f1c9a4e-2d3b-4c1a-9e6f-8b7a5d4c3e21"),
                              build_key("model-a", payload, "key:1")))
    assert point_id("model-a", payload, "key:1") == esperado
    assert point_id("model-a", payload, "key:1") != point_id("model-a", payload, "key:2")
    assert point_id("model-a", payload, "key:1") != point_id("model-b", payload, "key:1")
    # Mismo contenido con whitespace distinto: misma clave canónica → mismo punto.
    assert point_id("model-a", _payload("misma   pregunta ", temperature=0.0), "key:1") == esperado


def test_repeated_store_overwrites_instead_of_growing(entorno):
    cache, client, _, _ = entorno
    payload = _payload(temperature=0.0)
    entrada = {"response": {"id": "r1"}, "tokens_in": 2}
    for _ in range(5):
        cache.store("model-a", payload, entrada, scope="key:1")
    assert _count(cache, client) == 1
    cache.store("model-a", payload, entrada, scope="key:2")  # otra clave: otro punto
    cache.store("model-a", _payload("otra pregunta", temperature=0.0), entrada, scope="key:1")
    assert _count(cache, client) == 3
    assert cache.lookup("model-a", payload, scope="key:1") == entrada


def test_entry_expires_after_ttl_and_is_filtered_by_qdrant(entorno):
    cache, client, pared, _ = entorno
    payload = _payload(temperature=0.0)
    entrada = {"response": {"id": "r1"}, "tokens_in": 2}
    cache.store("model-a", payload, entrada, scope="key:1")

    punto = client.retrieve(cache._settings.semantic_collection,
                            ids=[point_id("model-a", payload, "key:1")])[0]
    assert punto.payload[EXPIRES_FIELD] == pytest.approx(T0 + 3600)
    assert punto.payload[SCOPE_FIELD] == "key:1"

    pared.avanzar(3599)
    assert cache.lookup("model-a", payload, scope="key:1") == entrada
    pared.avanzar(2)  # T0 + 3601: caducada
    assert cache.lookup("model-a", payload, scope="key:1") is None
    assert _count(cache, client) == 1  # sigue ahí hasta la purga, pero invisible


def test_restoring_refreshes_expiry(entorno):
    cache, _, pared, _ = entorno
    payload = _payload(temperature=0.0)
    entrada = {"response": {"id": "r1"}, "tokens_in": 2}
    cache.store("model-a", payload, entrada, scope="key:1")
    pared.avanzar(3000)
    cache.store("model-a", payload, entrada, scope="key:1")  # renueva: caduca en T0+6600
    pared.avanzar(3000)  # T0 + 6000: la primera habría caducado
    assert cache.lookup("model-a", payload, scope="key:1") == entrada


def test_store_purges_expired_and_legacy_points_at_most_every_interval(entorno):
    cache, client, pared, monotono = entorno
    coleccion = cache._settings.semantic_collection
    entrada = {"response": {"id": "r1"}, "tokens_in": 2}
    cache.store("model-a", _payload("vieja", temperature=0.0), entrada, scope="key:1")
    # Punto legado (anterior al TTL): sin expires_at.
    client.upsert(coleccion, points=[models.PointStruct(
        id=str(uuid.uuid4()), vector=[1.0, 0.0],
        payload={SCOPE_FIELD: "key:1", "model": "model-a", "params": {}, "entry": entrada},
    )])
    assert _count(cache, client) == 2
    # El legado no se sirve nunca (no casa con el filtro de caducidad): esta
    # consulta solo es compatible con él (params {}), no con "vieja" (T=0.0).
    assert cache.lookup("model-a", _payload("legado"), scope="key:1") is None

    pared.avanzar(3601)  # la "vieja" caduca
    monotono.avanzar(10)  # pero aún no toca purgar (cada 300 s monotónicos)
    cache.store("model-a", _payload("nueva", temperature=0.0), entrada, scope="key:1")
    assert _count(cache, client) == 3

    monotono.avanzar(300)
    cache.store("model-a", _payload("otra nueva", temperature=0.0), entrada, scope="key:1")
    # Purga: se van la caducada y la legada; quedan "nueva" y "otra nueva".
    assert _count(cache, client) == 2
    restantes = client.scroll(coleccion, limit=10, with_payload=True)[0]
    assert all(p.payload[EXPIRES_FIELD] > pared() for p in restantes)


def test_purge_failure_does_not_break_store(entorno, monkeypatch):
    cache, client, _, monotono = entorno
    entrada = {"response": {"id": "r1"}, "tokens_in": 2}

    def delete_roto(*args, **kwargs):
        raise RuntimeError("delete roto")

    monkeypatch.setattr(client, "delete", delete_roto)
    monotono.avanzar(1000)
    cache.store("model-a", _payload(temperature=0.0), entrada, scope="key:1")  # no lanza
    assert _count(cache, client) == 1
    assert cache.lookup("model-a", _payload(temperature=0.0), scope="key:1") == entrada
