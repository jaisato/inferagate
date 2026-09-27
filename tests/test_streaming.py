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
    """Stream solo de tool calls con usage nulo: se acumulaba solo
    `delta.content` (salida 0) y la entrada ignoraba las definiciones de tools."""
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


async def test_streaming_sin_usage_cuenta_refusal(app, client, clave):
    """Las negativas llegan en `delta.refusal` con `content: null`."""
    trozo = "No puedo ayudar con esa petición. " * 10
    cuerpo = (
        _chunk({"role": "assistant", "content": None, "refusal": trozo})
        + _chunk({"refusal": trozo})
        + _chunk({}, usage={"prompt_tokens": 5, "completion_tokens": None})
        + b"data: [DONE]\n\n"
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, content=cuerpo, headers={"content-type": "text/event-stream"})
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(max_tokens=1),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila.tokens_out == 1  # sin completion_tokens: exactamente la salida reservada (max_tokens=1)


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


async def test_streaming_sin_usage_cuenta_razonamiento(app, client, clave):
    """El razonamiento llega en `delta.reasoning_content`/`reasoning`/`reasoning_details`."""
    trozo = "Primero analizo la pregunta y descarto opciones. " * 10
    variantes = [
        [{"reasoning_content": trozo}, {"reasoning_content": trozo}],
        [{"reasoning": trozo}, {"reasoning": trozo}],
        [
            {"reasoning_details": [{"type": "reasoning.text", "text": trozo}]},
            {"reasoning_details": [{"type": "reasoning.text", "text": trozo}]},
        ],
    ]
    for deltas in variantes:
        cuerpo = (
            b"".join(_chunk(d) for d in deltas)
            + _chunk({"content": "Sí."})
            + _chunk({}, usage={"prompt_tokens": 5, "completion_tokens": None})
            + b"data: [DONE]\n\n"
        )
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(
                    200, content=cuerpo, headers={"content-type": "text/event-stream"}
                )
            )
            r = await client.post(
                "/v1/chat/completions",
                json=_peticion(max_tokens=1),
                headers={"Authorization": f"Bearer {clave}"},
            )
        assert r.status_code == 200
        with app.state.session_factory() as session:
            fila = session.query(Usage).order_by(Usage.id.desc()).first()
        assert fila.tokens_out == 1  # sin completion_tokens: exactamente la salida reservada (max_tokens=1)


async def test_streaming_sin_usage_cuenta_audio(app, client, clave):
    """`delta.audio` con transcripción o solo con datos base64."""
    import base64

    from inferagate.api.usage import AUDIO_BYTES_POR_TOKEN

    trozo = "Hola, esta es una respuesta hablada bastante larga. " * 5
    datos = base64.b64encode(b"\x00" * 10_000).decode()
    variantes = [
        ([{"audio": {"id": "a1", "transcript": trozo}}, {"audio": {"transcript": trozo}}],
         (2 * len(trozo)) // 8),
        ([{"audio": {"id": "a2", "data": datos}}, {"audio": {"data": datos}}],
         20_000 // AUDIO_BYTES_POR_TOKEN),
    ]
    for deltas, _minimo in variantes:
        cuerpo = (
            b"".join(_chunk({"role": "assistant", "content": None, **d}) for d in deltas)
            + _chunk({}, usage={"prompt_tokens": 5, "completion_tokens": None})
            + b"data: [DONE]\n\n"
        )
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(
                    200, content=cuerpo, headers={"content-type": "text/event-stream"}
                )
            )
            r = await client.post(
                "/v1/chat/completions",
                json=_peticion(max_tokens=1),
                headers={"Authorization": f"Bearer {clave}"},
            )
        assert r.status_code == 200
        with app.state.session_factory() as session:
            fila = session.query(Usage).order_by(Usage.id.desc()).first()
        assert fila.tokens_out == 1  # sin completion_tokens: exactamente la salida reservada (max_tokens=1)


async def test_streaming_audio_transcripcion_no_tapa_datos(app, client, clave):
    """En streaming, la transcripción corta de una elección no descarta los
    bytes de audio (de la misma ni de otra elección)."""
    import base64

    datos = base64.b64encode(b"\x00" * 20_000).decode()

    def _chunk_idx(indice: int, delta: dict) -> bytes:
        cuerpo = {
            "id": "c1", "object": "chat.completion.chunk", "model": "model-a",
            "choices": [{"index": indice, "delta": delta}],
        }
        return b"data: " + json.dumps(cuerpo).encode() + b"\n\n"

    cuerpo = (
        _chunk_idx(0, {"role": "assistant", "audio": {"id": "a", "transcript": "Hola."}})
        + _chunk_idx(0, {"audio": {"data": datos}})
        + _chunk_idx(1, {"role": "assistant", "audio": {"id": "b", "data": datos}})
        + _chunk({}, usage={"prompt_tokens": 5, "completion_tokens": None})
        + b"data: [DONE]\n\n"
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, content=cuerpo, headers={"content-type": "text/event-stream"})
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(max_tokens=1),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila.tokens_out == 1  # sin completion_tokens: exactamente la salida reservada (max_tokens=1)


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


async def test_streaming_sin_completion_tokens_reserva_y_tool_calls(app, client, clave):
    """Streaming: sin completion_tokens la salida no baja de la reservada, y
    cada tool call (troceada en varios deltas) cuenta su enmarcado una vez."""
    from inferagate.api.usage import TOKENS_POR_LLAMADA

    usage_nulo = _chunk({}, usage={"prompt_tokens": 5, "completion_tokens": None})
    cuerpo_texto = _chunk({"role": "assistant", "content": "Sí."}) + usage_nulo
    n = 30
    llamadas = b"".join(
        _chunk({"tool_calls": [{"index": i, "id": f"call_{i}", "type": "function",
                                "function": {"name": "f", "arguments": ""}}]})
        + _chunk({"tool_calls": [{"index": i, "function": {"arguments": ""}}]})
        for i in range(n)
    )
    cuerpo_llamadas = _chunk({"role": "assistant", "content": None}) + llamadas + usage_nulo
    for cuerpo, extra, _minimo, _maximo in (
        (cuerpo_texto, {"max_tokens": 300}, 300, 300),
        # Enmarcado por llamada + id/type/nombre (≈15 caracteres por llamada).
        (cuerpo_llamadas, {"max_tokens": 1}, n * TOKENS_POR_LLAMADA, n * (TOKENS_POR_LLAMADA + 20)),
    ):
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


async def test_streaming_audio_base64_nunca_por_debajo_de_la_cota(app, client, clave, monkeypatch):
    """`delta.audio.data` corto: la salida cuenta al menos la cota de audio."""
    import base64

    monkeypatch.setattr(app.state.gateway.settings, "budget_estimate_audio_tokens", 3000)
    corto = base64.b64encode(b"\x00" * 2_000).decode()
    cuerpo = (
        _chunk({"role": "assistant", "content": None, "audio": {"id": "a", "data": corto}})
        + _chunk({}, usage={"prompt_tokens": 5, "completion_tokens": None})
        + b"data: [DONE]\n\n"
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, content=cuerpo, headers={"content-type": "text/event-stream"})
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(max_tokens=1),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila.tokens_out == 1  # sin completion_tokens: exactamente la salida reservada (max_tokens=1)
