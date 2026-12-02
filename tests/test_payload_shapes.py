"""Formas del cuerpo que el gateway debe rechazar o reenviar sin deformar."""

import json

import pytest
import respx
from httpx import Response

from tests.conftest import chat_response, crear_clave


@pytest.fixture
def clave(app):
    return crear_clave(app, name="formas", pii_mode="mask")


def _headers(clave):
    return {"Authorization": f"Bearer {clave}"}


EMBED_OK = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
    "model": "model-emb",
    "usage": {"prompt_tokens": 3, "total_tokens": 3},
}


@pytest.mark.parametrize(
    "entrada, esperada",
    [
        # Tokenizada: los IDs no son texto y se reenvían intactos.
        ([101, 102, 103], [101, 102, 103]),
        ([[101, 102], [103]], [[101, 102], [103]]),
        # Mezcla: solo se enmascara el texto y se conservan forma y orden.
        (
            ["mi email es ana@example.com", [7, 8]],
            ["mi email es [EMAIL]", [7, 8]],
        ),
    ],
)
async def test_embeddings_con_pii_mask_conserva_la_forma_de_la_entrada(
    client, clave, entrada, esperada
):
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-emb.test/v1/embeddings").mock(
            return_value=Response(200, json=EMBED_OK)
        )
        r = await client.post(
            "/v1/embeddings", json={"model": "embed", "input": entrada}, headers=_headers(clave)
        )
    assert r.status_code == 200
    reenviada = json.loads(ruta.calls.last.request.content)["input"]
    assert reenviada == esperada


@pytest.mark.parametrize("ruta", ["/v1/chat/completions", "/v1/embeddings"])
@pytest.mark.parametrize("cuerpo", [[], "hola", 3, None])
async def test_cuerpo_que_no_es_un_objeto_es_400(client, clave, ruta, cuerpo):
    r = await client.post(ruta, content=json.dumps(cuerpo), headers=_headers(clave))
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_body"


@pytest.mark.parametrize(
    "mensajes",
    ["hola", {"role": "user", "content": "hola"}, ["hola"], [None], 5],
)
async def test_messages_mal_formados_es_400_y_no_llega_al_backend(client, clave, mensajes):
    with respx.mock(assert_all_mocked=True, assert_all_called=False) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions",
            json={"model": "fast", "messages": mensajes},
            headers=_headers(clave),
        )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_messages"
    assert not ruta.called


async def test_200_sin_json_del_backend_hace_fallback_y_cuenta_como_fallo(app, client, clave):
    """Un 200 con HTML (proxy intermedio) no es un éxito: fallback, no 500."""
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, text="<html>Bad gateway</html>")
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(model="model-b"))
        )
        r = await client.post(
            "/v1/chat/completions",
            json={"model": "fast", "messages": [{"role": "user", "content": "hola"}]},
            headers=_headers(clave),
        )
    assert r.status_code == 200
    assert r.headers["X-InferaGate-Backend"] == "backend-b"
    breaker = app.state.gateway.breakers.get("backend-a")
    assert breaker._failures == 1  # el 200 sin JSON contó como fallo, no como éxito


async def test_embeddings_200_sin_json_en_el_unico_backend_es_502(client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-emb.test/v1/embeddings").mock(
            return_value=Response(200, text="no soy json")
        )
        r = await client.post(
            "/v1/embeddings", json={"model": "embed", "input": "hola"}, headers=_headers(clave)
        )
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "all_backends_failed"


# Medio emoji: un surrogate suelto. `json.dumps` lo escapa (``\ud83d``), que es como lo manda
# un cliente que troceó el texto; el gateway lo decodifica al parsear y UTF-8 no lo codifica.
MEDIO_EMOJI = "medio emoji \ud83d"


def _con_llamada(llamada: dict) -> list[dict]:
    return [
        {"role": "user", "content": "anótalo"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", **llamada}]},
        {"role": "tool", "tool_call_id": "c1", "content": "hecho"},
    ]


MENSAJES_CON_SURROGATE = {
    "content": [{"role": "user", "content": MEDIO_EMOJI}],
    "custom.input": _con_llamada(
        {"type": "custom", "custom": {"name": "nota", "input": MEDIO_EMOJI}}
    ),
    "arguments objeto": _con_llamada(
        {"type": "function", "function": {"name": "nota", "arguments": {"texto": MEDIO_EMOJI}}}
    ),
}


def _reenviado(ruta) -> dict:
    """Lo que recibió el backend: tiene que ser UTF-8 válido, no solo JSON."""
    return json.loads(ruta.calls.last.request.content.decode("utf-8"))


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("pii_mode", ["off", "mask"])
@pytest.mark.parametrize("mensajes", MENSAJES_CON_SURROGATE.values(), ids=list(MENSAJES_CON_SURROGATE))
async def test_un_surrogate_suelto_se_reenvia_al_backend(app, client, mensajes, pii_mode, stream):
    """Daba UnicodeEncodeError al serializar la petición: un 500, también sin guardarraíles,
    que además contaba como fallo del backend (tres seguidos abrían su breaker)."""
    clave = crear_clave(app, name="surrogate", pii_mode=pii_mode)
    payload = {"model": "fast", "messages": mensajes, "max_tokens": 16, "stream": stream}
    if stream:
        respuesta = Response(200, content=b'data: {"choices":[{"delta":{}}]}\n\ndata: [DONE]\n\n')
    else:
        respuesta = Response(200, json=chat_response())
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(return_value=respuesta)
        r = await client.post(
            "/v1/chat/completions", content=json.dumps(payload), headers=_headers(clave)
        )
    assert r.status_code == 200
    assert _reenviado(ruta) == {**payload, "model": "model-a"}
    assert app.state.gateway.breakers.get("backend-a")._failures == 0


@pytest.mark.parametrize("pii_mode", ["off", "mask"])
@pytest.mark.parametrize("entrada", [MEDIO_EMOJI, ["entero", MEDIO_EMOJI]], ids=["texto", "lista"])
async def test_embeddings_con_un_surrogate_suelto_se_reenvia_al_backend(
    app, client, entrada, pii_mode
):
    clave = crear_clave(app, name="surrogate", pii_mode=pii_mode)
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-emb.test/v1/embeddings").mock(
            return_value=Response(200, json=EMBED_OK)
        )
        r = await client.post(
            "/v1/embeddings",
            content=json.dumps({"model": "embed", "input": entrada}),
            headers=_headers(clave),
        )
    assert r.status_code == 200
    assert _reenviado(ruta) == {"model": "model-emb", "input": entrada}


async def test_un_chat_cacheable_con_un_surrogate_suelto_se_reenvia_y_se_cachea(client, clave):
    """La clave de la caché exacta también codificaba el prompt en UTF-8: con temperatura
    baja el 500 llegaba antes de llamar al backend."""
    payload = {
        "model": "fast",
        "messages": [{"role": "user", "content": MEDIO_EMOJI}],
        "max_tokens": 16,
        "temperature": 0,
    }
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        respuestas = [
            await client.post(
                "/v1/chat/completions", content=json.dumps(payload), headers=_headers(clave)
            )
            for _ in range(2)
        ]
    assert [r.status_code for r in respuestas] == [200, 200]
    assert [r.headers["X-InferaGate-Cache"] for r in respuestas] == ["miss", "hit-exact"]
    assert ruta.call_count == 1


async def test_mask_unos_arguments_objeto_con_pii_y_surrogate_llegan_como_objeto(client, clave):
    """Era la excepción del enmascarado: salían como JSON en texto para poder reenviarse."""
    argumentos = {"to": "ana@example.com", "texto": MEDIO_EMOJI}
    llamada = {"type": "function", "function": {"name": "enviar", "arguments": argumentos}}
    payload = {"model": "fast", "messages": _con_llamada(llamada), "max_tokens": 16}
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions", content=json.dumps(payload), headers=_headers(clave)
        )
    assert r.status_code == 200
    reenviados = _reenviado(ruta)["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert reenviados == {"to": "[EMAIL]", "texto": MEDIO_EMOJI}


async def test_sin_surrogates_lo_que_no_es_ascii_se_reenvia_sin_escapar(client, clave):
    """Los escapes ASCII son solo el recurso para lo que UTF-8 no codifica."""
    texto = "¿Qué tal el año? 😀 日本語"
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions",
            json={"model": "fast", "messages": [{"role": "user", "content": texto}]},
            headers=_headers(clave),
        )
    assert r.status_code == 200
    enviado = ruta.calls.last.request.content
    assert texto.encode("utf-8") in enviado
    assert b"\\u" not in enviado
