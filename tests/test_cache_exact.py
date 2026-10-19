"""Clave canónica de la caché exacta y política de cacheo."""

import pytest

from inferagate.cache.exact import build_key, normalize_messages, should_cache
from inferagate.settings import Settings

AJUSTES = Settings(cache_enabled=True, cache_max_temperature=0.2)


def _payload(**extra):
    base = {
        "model": "fast",
        "messages": [{"role": "user", "content": "Hola mundo"}],
        "temperature": 0.0,
    }
    base.update(extra)
    return base


def test_orden_de_parametros_no_cambia_la_clave():
    p1 = {"messages": [{"role": "user", "content": "hola"}], "temperature": 0.1, "max_tokens": 50}
    p2 = {"max_tokens": 50, "temperature": 0.1, "messages": [{"role": "user", "content": "hola"}]}
    assert build_key("model-a", p1) == build_key("model-a", p2)


def test_whitespace_accesorio_no_cambia_la_clave():
    p1 = {"messages": [{"role": "user", "content": "  hola   mundo \n"}], "temperature": 0.0}
    p2 = {"messages": [{"role": "user", "content": "hola mundo"}], "temperature": 0.0}
    assert build_key("model-a", p1) == build_key("model-a", p2)


def test_contenido_distinto_cambia_la_clave():
    p1 = {"messages": [{"role": "user", "content": "hola"}], "temperature": 0.0}
    p2 = {"messages": [{"role": "user", "content": "adiós"}], "temperature": 0.0}
    assert build_key("model-a", p1) != build_key("model-a", p2)


def test_parametro_relevante_distinto_cambia_la_clave():
    assert build_key("model-a", _payload(temperature=0.0)) != build_key(
        "model-a", _payload(temperature=0.2)
    )


def test_modelo_real_distinto_cambia_la_clave():
    assert build_key("model-a", _payload()) != build_key("model-b", _payload())


def test_parametros_irrelevantes_no_afectan():
    # `user` o `stream_options` no forman parte de la clave.
    assert build_key("model-a", _payload(user="u1")) == build_key("model-a", _payload(user="u2"))


def test_normalizacion_de_mensajes_multimodales():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "hola"}, {"type": "image_url"}]}]
    assert normalize_messages(msgs)[0]["content"] == "hola"


def test_politica_no_cachea_temperatura_alta():
    assert not should_cache(_payload(temperature=0.7), AJUSTES)


def test_politica_no_cachea_streaming():
    assert not should_cache(_payload(stream=True), AJUSTES)


def test_politica_no_cachea_n_multiple():
    assert not should_cache(_payload(n=3), AJUSTES)


def test_politica_cachea_determinista_no_stream():
    assert should_cache(_payload(temperature=0.0), AJUSTES)
    assert should_cache(_payload(temperature=0.2), AJUSTES)


def test_politica_respeta_flag_global():
    apagado = Settings(cache_enabled=False)
    assert not should_cache(_payload(temperature=0.0), apagado)


def test_multimodal_requests_bypass_text_only_caches():
    for image in ["https://example.test/a.png", "https://example.test/b.png"]:
        payload = _payload(messages=[{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": image}},
        ]}])
        assert not should_cache(payload, AJUSTES)


def test_tool_and_named_messages_bypass_text_only_caches():
    for metadata in [{"name": "Alice"}, {"tool_call_id": "call-1"}, {"tool_calls": []}]:
        assert not should_cache(_payload(messages=[{
            "role": "assistant", "content": "result", **metadata
        }]), AJUSTES)


def test_parametros_no_previstos_entran_en_la_clave():
    """Peticiones que difieren en un parámetro que cambia la respuesta no
    comparten entrada (antes solo contaba una lista cerrada de parámetros)."""
    base = {"messages": [{"role": "user", "content": "hola"}], "temperature": 0}
    claves = {
        build_key("m", {**base, **extra}, "key:1")
        for extra in (
            {},
            {"max_completion_tokens": 10},
            {"max_completion_tokens": 1000},
            {"logprobs": True, "top_logprobs": 3},
            {"modalities": ["text", "audio"], "audio": {"voice": "alloy", "format": "wav"}},
            {"reasoning_effort": "high"},
            {"logit_bias": {"1234": -100}},
        )
    }
    assert len(claves) == 7


def test_parametros_que_no_cambian_la_respuesta_no_fragmentan_la_clave():
    base = {"messages": [{"role": "user", "content": "hola"}], "temperature": 0}
    variantes = (
        {},
        {"user": "u-1", "metadata": {"a": "b"}, "store": False},
        {"model": "otro-alias", "stream_options": None},
        {"seed": None},
    )
    assert len({build_key("m", {**base, **v}, "key:1") for v in variantes}) == 1


@pytest.mark.parametrize(
    "extra, esperado",
    [
        ({"temperature": None}, False),  # null = por defecto (1.0): no se cachea
        ({"temperature": "alta"}, False),
        ({"temperature": 0, "n": "dos"}, False),
        ({"temperature": 0, "n": None}, True),  # null = por defecto (1)
    ],
)
def test_should_cache_no_revienta_con_valores_raros(extra, esperado):
    payload = {"messages": [{"role": "user", "content": "hola"}], **extra}
    assert should_cache(payload, AJUSTES) is esperado
