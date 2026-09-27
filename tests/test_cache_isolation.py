"""Aislamiento de las cachés por API key: una respuesta cacheada para una clave
nunca se sirve a otra (ni revela que otra clave hizo esa petición), ni en la
caché exacta (Redis) ni en la semántica (Qdrant)."""

from __future__ import annotations

import sys
import types
import uuid

import pytest
import respx
from httpx import ASGITransport, AsyncClient, Response

from inferagate.app import create_app
from inferagate.cache.exact import build_key, relevant_params
from inferagate.cache.semantic import SemanticCache
from inferagate.db import ApiKey
from inferagate.settings import Settings
from tests.conftest import chat_response, crear_clave
from tests.test_semantic_cache import MODELS_FALSO, EmbedderFalso, HitFalso, QdrantFalso

BACKEND = "http://backend-a.test/v1/chat/completions"


def _peticion(contenido: str = "¿Cuál es la capital de Francia?") -> dict:
    return {
        "model": "fast",
        "messages": [{"role": "user", "content": contenido}],
        "temperature": 0.0,  # cacheable
    }


def _headers(clave: str) -> dict:
    return {"Authorization": f"Bearer {clave}"}


def _contenido(respuesta) -> str:
    return respuesta.json()["choices"][0]["message"]["content"]


def _ambito(app, nombre: str) -> str:
    with app.state.session_factory() as session:
        key_id = session.query(ApiKey).filter(ApiKey.name == nombre).one().id
    return f"key:{key_id}"


def _respuestas_por_clave() -> list[Response]:
    return [
        Response(200, json=chat_response(content="respuesta para A")),
        Response(200, json=chat_response(content="respuesta para B")),
    ]


def test_exact_key_depends_on_the_key_scope():
    peticion = _peticion()
    assert build_key("model-a", peticion, "key:1") != build_key("model-a", peticion, "key:2")
    # El ámbito anónimo (sin clave) tampoco comparte entradas con ninguna clave.
    assert build_key("model-a", peticion) != build_key("model-a", peticion, "key:1")


async def test_exact_cache_is_not_shared_between_api_keys(app, client, dummy_redis):
    clave_a = crear_clave(app, name="tenant-a")
    clave_b = crear_clave(app, name="tenant-b")
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post(BACKEND).mock(side_effect=_respuestas_por_clave())
        await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave_a))
        r_b = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave_b))
        r_a = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave_a))

    assert ruta.call_count == 2  # B no recibe la respuesta cacheada para A
    assert r_b.headers["x-inferagate-cache"] == "miss"
    assert _contenido(r_b) == "respuesta para B"
    assert r_a.headers["x-inferagate-cache"] == "hit-exact"  # A sí reutiliza la suya
    assert _contenido(r_a) == "respuesta para A"
    assert len(dummy_redis.store) == 2  # una entrada por clave


class QdrantSinFiltro(QdrantFalso):
    """Peor caso: devuelve todo lo guardado ignorando el filtro por clave."""

    def search(self, **kwargs):
        self.search_kwargs = kwargs
        return [HitFalso(1.0, punto.payload) for punto in self.points]


async def test_semantic_cache_is_not_shared_between_api_keys(
    test_settings, dummy_redis, monkeypatch
):
    monkeypatch.setitem(
        sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=EmbedderFalso)
    )
    monkeypatch.setitem(
        sys.modules,
        "qdrant_client",
        types.SimpleNamespace(QdrantClient=QdrantSinFiltro, models=MODELS_FALSO),
    )
    ajustes = test_settings.model_copy(update={"semantic_cache_enabled": True})
    app = create_app(ajustes, redis_client=dummy_redis)
    clave_a = crear_clave(app, name="tenant-a")
    clave_b = crear_clave(app, name="tenant-b")
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        with respx.mock(assert_all_called=True) as mock:
            ruta = mock.post(BACKEND).mock(side_effect=_respuestas_por_clave())
            await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave_a))
            r_b = await client.post(
                "/v1/chat/completions", json=_peticion(), headers=_headers(clave_b)
            )
            # Paráfrasis de B: la exacta falla y la semántica solo puede usar lo de B,
            # aunque Qdrant devuelva primero la entrada de A.
            r_b2 = await client.post(
                "/v1/chat/completions",
                json=_peticion("Capital de Francia"),
                headers=_headers(clave_b),
            )

    assert ruta.call_count == 2
    assert r_b.headers["x-inferagate-cache"] == "miss"
    assert _contenido(r_b) == "respuesta para B"
    assert r_b2.headers["x-inferagate-cache"] == "hit-semantic"
    assert _contenido(r_b2) == "respuesta para B"
    qdrant = app.state.gateway.semantic_cache._client
    # El filtro por clave viaja a Qdrant (junto al de caducidad) y el campo
    # tiene índice de tenant.
    condiciones = qdrant.search_kwargs["query_filter"]["must"]
    assert condiciones[0] == {"key": "scope", "match": {"value": _ambito(app, "tenant-b")}}
    assert condiciones[1]["key"] == "expires_at" and "gt" in condiciones[1]["range"]
    assert qdrant.payload_indexes[0]["field_name"] == "scope"
    assert qdrant.payload_indexes[0]["field_schema"]["is_tenant"] is True


def test_semantic_isolation_with_real_in_memory_qdrant():
    qdrant_client = pytest.importorskip("qdrant_client")
    from qdrant_client import models

    settings = Settings(semantic_cache_enabled=True)
    client = qdrant_client.QdrantClient(":memory:")
    if not hasattr(client, "search"):  # los qdrant-client recientes solo tienen query_points
        client.search = lambda query_vector, **kw: (
            client.query_points(query=query_vector, **kw).points
        )
    try:
        client.create_collection(
            settings.semantic_collection,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        cache = SemanticCache(settings)
        cache._client, cache._embedder, cache._ready = client, EmbedderFalso(), True
        payload = _peticion()
        entrada_a = {"response": {"id": "para-a"}, "tokens_in": 2}
        cache.store("model-a", payload, entrada_a, "key:1")
        # Entrada anterior al aislamiento (sin `scope`): no se sirve a ningún ámbito.
        client.upsert(
            settings.semantic_collection,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=[1.0, 0.0],
                    payload={
                        "model": "model-a",
                        "params": relevant_params(payload),
                        "entry": {"response": {"id": "antigua"}},
                    },
                )
            ],
        )

        assert cache.lookup("model-a", payload, "key:2") is None
        assert cache.lookup("model-a", payload) is None  # ámbito anónimo
        assert cache.lookup("model-a", payload, "key:1") == entrada_a
    finally:
        client.close()
