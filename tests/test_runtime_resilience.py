"""Fugas y resiliencia del runtime: candados de auth acotados a claves reales,
reintento con cooldown de la caché semántica y cache de encoders thread-safe."""

from __future__ import annotations

import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor

from inferagate.api import openai_compat
from inferagate.auth.middleware import AuthMiddleware
from inferagate.cache.semantic import SemanticCache
from inferagate.settings import Settings
from tests.conftest import crear_clave
from tests.test_breaker import RelojFalso
from tests.test_semantic_cache import MODELS_FALSO, EmbedderFalso, QdrantFalso


def _auth_middleware(app) -> AuthMiddleware:
    """Localiza la instancia de AuthMiddleware en la pila ya construida."""
    capa = app.middleware_stack
    while capa is not None and not isinstance(capa, AuthMiddleware):
        capa = getattr(capa, "app", None)
    assert isinstance(capa, AuthMiddleware)
    return capa


async def test_invalid_tokens_do_not_grow_lock_dict(app, client):
    for i in range(5):
        r = await client.get(
            "/v1/models", headers={"Authorization": f"Bearer ig-invalida-{i}"}
        )
        assert r.status_code == 401
    assert _auth_middleware(app)._locks == {}


async def test_locks_are_keyed_by_key_id(app, client):
    clave = crear_clave(app, name="ligera")
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 200
    locks = _auth_middleware(app)._locks
    assert len(locks) == 1
    assert all(isinstance(k, int) for k in locks)


async def test_budget_check_still_serialized_per_key(app, client):
    """El corte sigue viendo el gasto pendiente y reutiliza el mismo candado."""
    clave = crear_clave(app, name="serial", budget=1.0)
    cabeceras = {"Authorization": f"Bearer {clave}"}
    assert (await client.get("/v1/models", headers=cabeceras)).status_code == 200

    mw = _auth_middleware(app)
    key_id = next(iter(mw._locks))
    candado = mw._locks[key_id]

    app.state.pending_spend.add(key_id, 1.0)
    assert (await client.get("/v1/models", headers=cabeceras)).status_code == 429
    app.state.pending_spend.discard(key_id, 1.0)
    assert (await client.get("/v1/models", headers=cabeceras)).status_code == 200
    assert mw._locks[key_id] is candado  # mismo candado reutilizado por clave


def test_semantic_cache_retries_after_cooldown(monkeypatch):
    intentos = {"n": 0}

    class QdrantInestable(QdrantFalso):
        def __init__(self, url: str | None = None) -> None:
            intentos["n"] += 1
            if intentos["n"] == 1:
                raise ConnectionError("qdrant arrancando")
            super().__init__(url)

    monkeypatch.setitem(
        sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=EmbedderFalso)
    )
    monkeypatch.setitem(
        sys.modules,
        "qdrant_client",
        types.SimpleNamespace(QdrantClient=QdrantInestable, models=MODELS_FALSO),
    )
    reloj = RelojFalso()
    cache = SemanticCache(Settings(semantic_cache_enabled=True), clock=reloj)
    payload = {"messages": [{"role": "user", "content": "hola"}]}

    assert cache.lookup("model-a", payload) is None  # primer intento: falla
    assert cache.enabled and intentos["n"] == 1

    reloj.avanzar(30.0)
    assert cache.lookup("model-a", payload) is None  # en cooldown: sin reintento
    assert intentos["n"] == 1

    reloj.avanzar(31.0)  # supera los 60 s de cooldown
    assert cache.lookup("model-a", payload) is None  # reintenta: init ok, miss
    assert intentos["n"] == 2
    assert cache._ready


def test_semantic_cache_missing_deps_disable_permanently(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)  # import → ImportError
    reloj = RelojFalso()
    cache = SemanticCache(Settings(semantic_cache_enabled=True), clock=reloj)
    payload = {"messages": [{"role": "user", "content": "hola"}]}

    assert cache.lookup("model-a", payload) is None
    assert not cache.enabled
    reloj.avanzar(3600.0)  # el tiempo no lo arregla: falta la dependencia
    assert cache.lookup("model-a", payload) is None
    assert not cache.enabled


def test_encoders_cache_populates_once_under_threads(monkeypatch):
    llamadas = {"n": 0}

    class _Encoder:
        def encode(self, texto: str) -> list[str]:
            return texto.split()

    def _encoding_for_model(modelo: str) -> _Encoder:
        llamadas["n"] += 1
        time.sleep(0.01)  # ensancha la ventana de carrera sin el candado
        return _Encoder()

    monkeypatch.setitem(
        sys.modules, "tiktoken", types.SimpleNamespace(encoding_for_model=_encoding_for_model)
    )
    monkeypatch.setattr(openai_compat, "_ENCODERS", {})

    with ThreadPoolExecutor(max_workers=8) as pool:
        resultados = list(
            pool.map(lambda _: openai_compat.estimate_tokens("uno dos", "modelo-x"), range(16))
        )

    assert llamadas["n"] == 1  # una única creación pese a los 16 hilos
    assert resultados == [2] * 16
