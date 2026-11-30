"""Passthrough SSE en streaming: chunks fieles, [DONE] y fallback temprano."""

import json

import pytest
import respx
from httpx import Response

from inferagate.db import Usage
from tests.conftest import crear_clave

SSE_CHUNKS = (
    b'data: {"id":"c1","object":"chat.completion.chunk","model":"model-a",'
    b'"choices":[{"index":0,"delta":{"role":"assistant","content":"Hola"}}]}\n\n'
    b'data: {"id":"c1","object":"chat.completion.chunk","model":"model-a",'
    b'"choices":[{"index":0,"delta":{"content":" mundo"}}]}\n\n'
    b'data: {"id":"c1","object":"chat.completion.chunk","model":"model-a",'
    b'"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
    b'"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9}}\n\n'
    b"data: [DONE]\n\n"
)


@pytest.fixture
def clave(app):
    return crear_clave(app, name="stream")


def _peticion(**extra):
    base = {
        "model": "fast",
        "messages": [{"role": "user", "content": "Saluda"}],
        "stream": True,
    }
    base.update(extra)
    return base


def _datos_sse(texto: str) -> list[str]:
    return [
        linea[5:].strip()
        for linea in texto.splitlines()
        if linea.startswith("data:")
    ]


async def test_streaming_passthrough_fiel(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=SSE_CHUNKS, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    datos = _datos_sse(r.text)
    assert datos[-1] == "[DONE]"
    contenidos = []
    for d in datos[:-1]:
        chunk = json.loads(d)
        for eleccion in chunk.get("choices", []):
            c = (eleccion.get("delta") or {}).get("content")
            if c:
                contenidos.append(c)
    assert "".join(contenidos) == "Hola mundo"


async def test_streaming_registra_usage_del_ultimo_chunk(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=SSE_CHUNKS, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila is not None
    assert fila.tokens_in == 7
    assert fila.tokens_out == 2
    assert fila.backend == "backend-a"


async def test_streaming_fallback_si_primer_backend_cae(app, client, clave):
    cuerpo_b = SSE_CHUNKS.replace(b"model-a", b"model-b")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(500, text="down")
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=cuerpo_b, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    assert r.headers["x-inferagate-backend"] == "backend-b"
    assert _datos_sse(r.text)[-1] == "[DONE]"


async def test_streaming_con_usage_nulo_estima_en_vez_de_romper(app, client, clave):
    """`"usage": {"prompt_tokens": null}` hacía un int(None) en el `finally`."""
    chunks = SSE_CHUNKS.replace(
        b'"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9}',
        b'"usage":{"prompt_tokens":null,"completion_tokens":null}',
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, content=chunks, headers={"content-type": "text/event-stream"})
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(max_tokens=1),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila is not None
    assert fila.tokens_in > 0
    assert fila.tokens_out == 1  # sin completion_tokens: exactamente la salida reservada (max_tokens=1)


def _chunk(delta: dict, **extra) -> bytes:
    cuerpo = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "model": "model-a",
        "choices": [{"index": 0, "delta": delta}],
        **extra,
    }
    return b"data: " + json.dumps(cuerpo).encode() + b"\n\n"


async def test_streaming_sin_usage_cuenta_tool_calls_y_tools(app, client, clave):
    """Stream solo de tool calls con usage nulo: la entrada estimada incluye las
    definiciones de tools (antes se ignoraban) y la salida se liquida a la
    reservada."""
    trozo = '{"q": "' + "real decreto " * 30
    usage_nulo = {"usage": {"prompt_tokens": None, "completion_tokens": None}}
    variantes = {
        "tool_calls": [
            _chunk({"role": "assistant", "content": None, "tool_calls": [
                {"index": 0, "id": "call_1", "type": "function",
                 "function": {"name": "buscar_boletin", "arguments": ""}}]}),
            _chunk({"tool_calls": [{"index": 0, "function": {"arguments": trozo}}]}),
            _chunk({"tool_calls": [{"index": 0, "function": {"arguments": trozo + '"}'}}]}),
        ],
        "function_call": [
            _chunk({"role": "assistant", "content": None,
                    "function_call": {"name": "buscar_boletin", "arguments": ""}}),
            _chunk({"function_call": {"arguments": trozo}}),
            _chunk({"function_call": {"arguments": trozo + '"}'}}),
        ],
    }
    herramienta = {
        "type": "function",
        "function": {
            "name": "buscar_boletin",
            "description": "Busca disposiciones en el boletín oficial. " * 20,
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    }
    for chunks in variantes.values():
        cuerpo = b"".join(chunks) + _chunk({}, **usage_nulo) + b"data: [DONE]\n\n"
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(
                    200, content=cuerpo, headers={"content-type": "text/event-stream"}
                )
            )
            r = await client.post(
                "/v1/chat/completions",
                json=_peticion(tools=[herramienta], max_tokens=1),
                headers={"Authorization": f"Bearer {clave}"},
            )
        assert r.status_code == 200
        with app.state.session_factory() as session:
            fila = session.query(Usage).order_by(Usage.id.desc()).first()
        # Cotas holgadas: valen con tiktoken o con la heurística de 4 chars/token.
        assert fila.tokens_out == 1  # sin completion_tokens: exactamente la salida reservada (max_tokens=1)
        assert fila.tokens_in >= len(json.dumps(herramienta, ensure_ascii=False)) // 8


async def test_streaming_sin_prompt_tokens_cuenta_enmarcado_por_mensaje(app, client, clave):
    """N mensajes vacíos deben estimarse al menos como N × enmarcado por mensaje."""
    from inferagate.api.usage import TOKENS_CEBADO_RESPUESTA, TOKENS_POR_MENSAJE

    n = 50
    cuerpo = (
        _chunk({"role": "assistant", "content": "ok"})
        + _chunk({}, usage={"prompt_tokens": None, "completion_tokens": 1})
        + b"data: [DONE]\n\n"
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, content=cuerpo, headers={"content-type": "text/event-stream"})
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(messages=[{"role": "user", "content": ""} for _ in range(n)]),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila.tokens_in >= n * TOKENS_POR_MENSAJE + TOKENS_CEBADO_RESPUESTA


@pytest.mark.parametrize(
    "valor", [b"1e400", b"5e12", b"0.9", b"-3", b"true", pytest.param(b"1" + b"0" * 399, id="entero_400_digitos")]
)
async def test_streaming_usage_no_finito_se_estima(app, client, clave, valor):
    """`1e400` → inf: int(inf) lanzaba OverflowError dentro del `finally`."""
    chunks = SSE_CHUNKS.replace(
        b'"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9}',
        b'"usage":{"prompt_tokens":' + valor + b',"completion_tokens":' + valor + b"}",
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, content=chunks, headers={"content-type": "text/event-stream"})
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila is not None
    assert 0 < fila.tokens_in < 1000
    # Sin completion_tokens válido la salida se liquida a la reservada.
    assert fila.tokens_out == app.state.gateway.settings.budget_estimate_max_tokens


async def test_streaming_sin_completion_tokens_se_liquida_a_la_reserva(app, client, clave):
    """Streaming: sin completion_tokens la salida se liquida exactamente a la
    reservada (max_tokens), tanto con texto como con tool calls troceadas."""
    usage_nulo = _chunk({}, usage={"prompt_tokens": 5, "completion_tokens": None})
    cuerpo_texto = _chunk({"role": "assistant", "content": "Sí."}) + usage_nulo
    llamadas = b"".join(
        _chunk({"tool_calls": [{"index": i, "id": f"call_{i}", "type": "function",
                                "function": {"name": "f", "arguments": ""}}]})
        + _chunk({"tool_calls": [{"index": i, "function": {"arguments": ""}}]})
        for i in range(30)
    )
    cuerpo_llamadas = _chunk({"role": "assistant", "content": None}) + llamadas + usage_nulo
    for cuerpo, extra in ((cuerpo_texto, {"max_tokens": 300}), (cuerpo_llamadas, {"max_tokens": 7})):
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(
                    200,
                    content=cuerpo + b"data: [DONE]\n\n",
                    headers={"content-type": "text/event-stream"},
                )
            )
            r = await client.post(
                "/v1/chat/completions",
                json=_peticion(**extra),
                headers={"Authorization": f"Bearer {clave}"},
            )
        assert r.status_code == 200
        with app.state.session_factory() as session:
            fila = session.query(Usage).order_by(Usage.id.desc()).first()
        assert fila.tokens_out == extra["max_tokens"], extra  # la salida reservada


async def test_streaming_limite_inyectado_usa_el_parametro_configurado(
    app, client, clave, monkeypatch
):
    monkeypatch.setattr(
        app.state.gateway.settings, "budget_injected_limit_param", "max_completion_tokens"
    )
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=SSE_CHUNKS, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(), headers={"Authorization": f"Bearer {clave}"}
        )
    assert r.status_code == 200
    reenviado = json.loads(ruta.calls.last.request.content)
    assert reenviado["max_completion_tokens"] == app.state.gateway.settings.budget_estimate_max_tokens
    assert "max_tokens" not in reenviado


async def test_salida_reservada_enorme_cabe_en_la_columna_de_usage(app, client):
    """`max_tokens` × `n` sin tope llegaba a 10**18 tokens de salida reservada.

    Sin usage del backend (streaming sin `include_usage`, lo normal con Ollama) la
    salida se liquida a la reservada y va a la fila de `usage`, cuyas columnas son
    INTEGER: en PostgreSQL (el compose) la inserción fallaba fuera de rango y la
    fila se perdía. Con la clave sin límite (o un modelo a 0 €) la reserva cabía.
    """
    from inferagate.api.usage import MAX_TOKENS_REPORTADOS

    clave = crear_clave(app, name="sin-limite", budget=0.0)  # <= 0: sin límite
    cuerpo = _chunk({"role": "assistant", "content": "Hola"}) + b"data: [DONE]\n\n"
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=cuerpo, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(max_tokens=10**9, n=5, modalities=["text", "audio"]),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila.tokens_out == MAX_TOKENS_REPORTADOS
    assert fila.tokens_out <= 2**31 - 1


def test_entrada_estimada_acotada_con_miles_de_ficheros_por_referencia():
    """Cada parte `file` por referencia cuenta la cota (8000): 300 000 partes, que
    caben de sobra en IG_MAX_REQUEST_BYTES, daban 2 400 millones de tokens."""
    from inferagate.api.usage import MAX_TOKENS_REPORTADOS, estimate_prompt_tokens

    partes = [{"type": "file", "file": {"file_id": "file-x"}}] * 300_000
    mensajes = [{"role": "user", "content": partes}]
    estimados = estimate_prompt_tokens(mensajes, {}, "model-a", lambda texto, modelo: len(texto))
    assert estimados == MAX_TOKENS_REPORTADOS


def test_entrada_estimada_de_embeddings_acotada():
    """La de /v1/embeddings va a la misma columna INTEGER y no tenía tope: con
    IG_MAX_REQUEST_BYTES subido y 0.1 caracteres por token pasaba de 2**31."""
    from inferagate.api.openai_compat import estimate_embedding_tokens
    from inferagate.api.usage import MAX_TOKENS_REPORTADOS

    def enorme(texto, modelo):
        return 3_000_000_000

    assert estimate_embedding_tokens("hola", "model-a", enorme) == MAX_TOKENS_REPORTADOS
    assert estimate_embedding_tokens(["hola", [1, 2]], "model-a", enorme) == MAX_TOKENS_REPORTADOS
    assert estimate_embedding_tokens([1, 2, 3], "model-a", enorme) == 3
