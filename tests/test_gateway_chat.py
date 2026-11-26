"""Flujo de chat: reescritura de modelo, fallback, caché y registro de uso."""

import json

import pytest
import respx
from httpx import Response

from inferagate.db import Usage
from tests.conftest import chat_response, crear_clave


@pytest.fixture
def clave(app):
    return crear_clave(app, name="chat")


def _headers(clave):
    return {"Authorization": f"Bearer {clave}"}


def _peticion(**extra):
    base = {
        "model": "fast",
        "messages": [{"role": "user", "content": "Hola, ¿qué tal?"}],
        "temperature": 0.0,
    }
    base.update(extra)
    return base


async def test_reescribe_alias_por_modelo_real(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
    assert r.status_code == 200
    enviado = json.loads(ruta.calls.last.request.content)
    assert enviado["model"] == "model-a"  # alias `fast` → modelo real del backend
    assert r.headers["x-inferagate-backend"] == "backend-a"


async def test_fallback_backend1_falla_backend2_responde(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(500, json={"error": "boom"})
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(model="model-b"))
        )
        r = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
    assert r.status_code == 200
    assert r.headers["x-inferagate-backend"] == "backend-b"
    assert r.json()["model"] == "model-b"


async def test_todos_los_backends_caidos_502(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(503, text="down")
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(502, text="down")
        )
        r = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "all_backends_failed"


async def test_error_4xx_se_reenvia_sin_fallback(app, client, clave):
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(400, json={"error": {"message": "max_tokens inválido"}})
        )
        ruta_b = mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
    assert r.status_code == 400
    assert not ruta_b.called  # los 4xx no provocan fallback


async def test_alias_desconocido_404(client, clave):
    r = await client.post(
        "/v1/chat/completions", json=_peticion(model="inexistente"), headers=_headers(clave)
    )
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"


async def test_registro_de_uso_con_coste(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(pt=1000, ct=500))
        )
        r = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila.backend == "backend-a"
    assert fila.model == "model-a"
    assert fila.tokens_in == 1000
    assert fila.tokens_out == 500
    # model-a: 1 €/1M in + 2 €/1M out → 0.001 + 0.001
    assert fila.cost_eur == pytest.approx(0.002)
    assert fila.latency_ms >= 0.0
    assert fila.cached is False


async def test_cache_exacta_hit_en_segunda_peticion(app, client, clave, dummy_redis):
    with respx.mock(assert_all_called=False) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(pt=1000, ct=500))
        )
        r1 = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
        r2 = await client.post("/v1/chat/completions", json=_peticion(), headers=_headers(clave))
    assert r1.status_code == r2.status_code == 200
    assert ruta.call_count == 1  # la segunda se sirve desde caché
    assert r1.headers["x-inferagate-cache"] == "miss"
    assert r2.headers["x-inferagate-cache"] == "hit-exact"
    assert r2.json() == r1.json()
    with app.state.session_factory() as session:
        cacheada = session.query(Usage).filter(Usage.cached.is_(True)).one()
    assert cacheada.cost_eur == 0.0
    assert cacheada.backend == "cache-exact"


async def test_temperatura_alta_no_usa_cache(app, client, clave, dummy_redis):
    with respx.mock(assert_all_called=False) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        for _ in range(2):
            r = await client.post(
                "/v1/chat/completions",
                json=_peticion(temperature=0.9),
                headers=_headers(clave),
            )
    assert r.status_code == 200
    assert ruta.call_count == 2  # sin caché: ambas llegan al backend
    assert r.headers["x-inferagate-cache"] == "bypass"
    assert dummy_redis.store == {}  # tampoco se escribió nada


async def test_ab_etiqueta_grupo_en_usage(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(model="abtest"), headers=_headers(clave)
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila.ab_group == "A"  # weight_first = 1.0 en la config de test


async def test_v1_models_lista_aliases(client, clave):
    r = await client.get("/v1/models", headers=_headers(clave))
    assert r.status_code == 200
    ids = [m["id"] for m in r.json()["data"]]
    assert ids == ["abtest", "embed", "fast", "solo"]
    assert all(m["object"] == "model" for m in r.json()["data"])


async def test_embeddings_passthrough(app, client, clave):
    respuesta = {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "model": "model-emb",
        "usage": {"prompt_tokens": 8, "total_tokens": 8},
    }
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-emb.test/v1/embeddings").mock(
            return_value=Response(200, json=respuesta)
        )
        r = await client.post(
            "/v1/embeddings",
            json={"model": "embed", "input": "hola mundo"},
            headers=_headers(clave),
        )
    assert r.status_code == 200
    assert json.loads(ruta.calls.last.request.content)["model"] == "model-emb"
    assert r.json()["data"][0]["embedding"] == [0.1, 0.2]


async def test_sin_usage_reportado_se_estima_y_se_factura(app, client, clave):
    """Sin `usage` el chat no streaming facturaba 0 € (fuera del presupuesto);
    con `usage` a null reventaba con un 500 tras consumir el backend."""
    sin_usage = chat_response(content="Una respuesta con bastantes palabras de salida.")
    del sin_usage["usage"]
    nulo = chat_response()
    nulo["usage"] = {"prompt_tokens": None, "completion_tokens": None}
    for i, cuerpo in enumerate((sin_usage, nulo)):
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(200, json=cuerpo)
            )
            peticion = _peticion(messages=[{"role": "user", "content": f"Pregunta {i}"}], max_tokens=1)
            r = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
        assert r.status_code == 200
        with app.state.session_factory() as session:
            fila = session.query(Usage).order_by(Usage.id.desc()).first()
        assert fila.tokens_in > 0
        assert fila.tokens_out == 1  # sin completion_tokens: exactamente la salida reservada (max_tokens=1)
        assert fila.cost_eur > 0


async def test_embeddings_sin_usage_se_estima(app, client, clave):
    respuesta = {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "model": "model-emb",
    }
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-emb.test/v1/embeddings").mock(
            return_value=Response(200, json=respuesta)
        )
        r = await client.post(
            "/v1/embeddings",
            json={"model": "embed", "input": "hola mundo, un texto que ocupa varios tokens"},
            headers=_headers(clave),
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila.tokens_in > 0


_TOOL_GRANDE = {
    "type": "function",
    "function": {
        "name": "buscar_boletin",
        "description": "Busca disposiciones en el boletín oficial por texto y fechas. " * 10,
        "parameters": {
            "type": "object",
            "properties": {
                f"campo_{i}": {"type": "string", "description": f"Filtro número {i} " * 5}
                for i in range(20)
            },
        },
    },
}


async def test_sin_prompt_tokens_la_estimacion_incluye_tools(app, client, clave):
    """Las definiciones de `tools` (JSON Schema) también son prompt facturable,
    igual que los `tool_calls` previos del asistente y la salida de las tools."""
    nulo = chat_response()
    nulo["usage"] = {"prompt_tokens": None, "completion_tokens": 3}
    mensajes = [{"role": "user", "content": "Busca la ley"}]
    con_historial = mensajes + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "buscar_boletin", "arguments": '{"q": "ley"}' * 40},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "resultado " * 100},
    ]
    filas = []
    for peticion in (
        _peticion(messages=mensajes),
        _peticion(messages=mensajes, tools=[_TOOL_GRANDE]),
        _peticion(messages=con_historial),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(200, json=nulo)
            )
            r = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
        assert r.status_code == 200
        with app.state.session_factory() as session:
            filas.append(session.query(Usage).order_by(Usage.id.desc()).first())
    base, con_tools, con_historial_tools = filas
    # Cotas holgadas: valen con tiktoken o con la heurística de 4 chars/token.
    esquema = len(json.dumps(_TOOL_GRANDE, ensure_ascii=False)) // 8
    assert con_tools.tokens_in >= base.tokens_in + esquema
    assert con_historial_tools.tokens_in >= base.tokens_in + 150


async def test_embeddings_tokenizados_sin_usage_cuentan_ids(app, client, clave):
    """Con entrada ya tokenizada se cuentan los IDs, no el texto decimal."""
    respuesta = {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "model": "model-emb",
    }
    casos = [
        ([123456 + i for i in range(10)], 10),
        ([[223456 + i for i in range(5)], [323456 + i for i in range(7)]], 12),
    ]
    for entrada, esperado in casos:
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-emb.test/v1/embeddings").mock(
                return_value=Response(200, json=respuesta)
            )
            r = await client.post(
                "/v1/embeddings",
                json={"model": "embed", "input": entrada},
                headers=_headers(clave),
            )
        assert r.status_code == 200
        with app.state.session_factory() as session:
            fila = session.query(Usage).order_by(Usage.id.desc()).first()
        assert fila.tokens_in == esperado


async def test_sin_prompt_tokens_cuenta_enmarcado_por_mensaje(app, client, clave):
    """Muchos mensajes vacíos se estimaban como ~1 token: falta el enmarcado de
    la plantilla (rol, separadores) que el backend sí factura por mensaje."""
    from inferagate.api.usage import TOKENS_CEBADO_RESPUESTA, TOKENS_POR_MENSAJE

    n = 50
    mensajes = [{"role": "user", "content": ""} for _ in range(n)]
    cuerpo = chat_response()
    cuerpo["usage"] = {"prompt_tokens": None, "completion_tokens": 3}
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=cuerpo)
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(messages=mensajes), headers=_headers(clave)
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila.tokens_in >= n * TOKENS_POR_MENSAJE + TOKENS_CEBADO_RESPUESTA
    # La reserva usa la misma fórmula.
    gw = app.state.gateway
    chain, _ = gw.router.chain_for("fast")
    minimo = n * TOKENS_POR_MENSAJE + TOKENS_CEBADO_RESPUESTA
    assert gw._estimate_chat(chain, {"max_tokens": 0}, mensajes) >= max(
        gw.pricebook.cost_eur(b.model, minimo, 0) for b in chain
    )


async def test_sin_prompt_tokens_imagen_en_data_uri_no_tokeniza_base64(app, client, clave):
    """Las partes multimodales no se tokenizan como texto: una imagen de ~200 KB
    en data: URI daba decenas de miles de tokens; ahora cuenta una cota fija."""
    import base64

    from inferagate.api.usage import TOKENS_IMAGEN_LOW

    # Cabecera ilegible (no es un PNG válido): high usa la cota configurable.
    cota = app.state.gateway.settings.budget_estimate_image_tokens
    imagen = "data:image/png;base64," + base64.b64encode(b"\x89PNG" * 50_000).decode()
    nulo = chat_response()
    nulo["usage"] = {"prompt_tokens": None, "completion_tokens": 3}
    for detalle, maximo in (("low", TOKENS_IMAGEN_LOW), ("high", cota)):
        mensajes = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Describe la imagen ({detalle})"},
                    {"type": "image_url", "image_url": {"url": imagen, "detail": detalle}},
                ],
            }
        ]
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(200, json=nulo)
            )
            r = await client.post(
                "/v1/chat/completions", json=_peticion(messages=mensajes), headers=_headers(clave)
            )
        assert r.status_code == 200
        with app.state.session_factory() as session:
            fila = session.query(Usage).order_by(Usage.id.desc()).first()
        assert maximo <= fila.tokens_in <= maximo + 50, detalle


async def test_sin_prompt_tokens_ficheros_en_linea_y_por_referencia(app, client, clave, monkeypatch):
    """Todo `file` cuenta al menos la cota configurable (un PDF comprimido
    pequeño puede extraer mucho texto); `file_data` grande, bytes / 4."""
    import base64

    monkeypatch.setattr(app.state.gateway.settings, "budget_estimate_file_ref_tokens", 5000)
    pdf = "data:application/pdf;base64," + base64.b64encode(b"%PDF" * 10_000).decode()
    comprimido = "data:application/pdf;base64," + base64.b64encode(b"%PDF" * 250).decode()
    casos = [
        ({"file_data": pdf, "filename": "a.pdf"}, 40_000 // 4, 40_000 // 4 + 60),
        # 1 KB de transporte: sin la cota se estimaba en ~250 tokens.
        ({"file_data": comprimido, "filename": "b.pdf"}, 5000, 5000 + 60),
        ({"file_id": "file-abc123"}, 5000, 5000 + 60),
    ]
    nulo = chat_response()
    nulo["usage"] = {"prompt_tokens": None, "completion_tokens": 3}
    for i, (fichero, minimo, maximo) in enumerate(casos):
        mensajes = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Resume el documento {i}"},
                    {"type": "file", "file": fichero},
                ],
            }
        ]
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(200, json=nulo)
            )
            r = await client.post(
                "/v1/chat/completions", json=_peticion(messages=mensajes), headers=_headers(clave)
            )
        assert r.status_code == 200
        with app.state.session_factory() as session:
            fila = session.query(Usage).order_by(Usage.id.desc()).first()
        assert minimo <= fila.tokens_in <= maximo, fichero.keys()


async def test_sin_prompt_tokens_cuenta_historial_del_asistente(app, client, clave):
    """El historial del asistente ocupa prompt también fuera de `content`:
    `refusal` y el razonamiento (`reasoning_content`, `reasoning`,
    `reasoning_details`) se tokenizan; antes se ignoraban."""
    largo = "No puedo ayudar con eso, pero puedo explicar el contexto general. " * 15
    nulo = chat_response()
    nulo["usage"] = {"prompt_tokens": None, "completion_tokens": 3}
    variantes = [
        {"refusal": largo},
        {"reasoning_content": largo},
        {"reasoning": largo},
        {"reasoning_details": [{"type": "reasoning.text", "text": largo}]},
    ]
    filas = []
    for i, extra in enumerate([{}] + variantes):
        mensajes = [
            {"role": "user", "content": f"Pregunta {i}"},
            {"role": "assistant", "content": None, **extra},
            {"role": "user", "content": "¿Y ahora?"},
        ]
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(200, json=nulo)
            )
            r = await client.post(
                "/v1/chat/completions", json=_peticion(messages=mensajes), headers=_headers(clave)
            )
        assert r.status_code == 200
        with app.state.session_factory() as session:
            filas.append(session.query(Usage).order_by(Usage.id.desc()).first().tokens_in)
    base, *con_extra = filas
    for extra, tokens in zip(variantes, con_extra, strict=True):
        assert tokens >= base + len(largo) // 8, extra.keys()


async def test_sin_prompt_tokens_partes_refusal_se_tokenizan(app, client, clave):
    """Una parte `{"type": "refusal"}` es texto: se tokeniza, no se estima como
    binario por bytes de su JSON."""
    largo = "No puedo ayudar con eso, pero sí explicar el contexto. " * 20
    nulo = chat_response()
    nulo["usage"] = {"prompt_tokens": None, "completion_tokens": 3}
    mensajes = [
        {"role": "user", "content": "Pregunta"},
        {"role": "assistant", "content": [{"type": "refusal", "refusal": largo}]},
        {"role": "user", "content": "¿Y ahora?"},
    ]
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=nulo)
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(messages=mensajes), headers=_headers(clave)
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    # Tokenizado (4 chars/token) ≈ len/4; la estimación binaria daba ≈ len/266.
    assert fila.tokens_in >= len(largo) // 5


@pytest.mark.parametrize(
    "valor", ["1e400", "-1e400", "5e12", "0.9", "12.5", "-3", "true", pytest.param("1" + "0" * 399, id="entero_400_digitos")]
)
async def test_usage_no_finito_o_absurdo_se_estima(app, client, clave, valor):
    """`1e400` se parsea como inf: int(inf) lanzaba OverflowError (500 tras
    consumir el backend). No finitos o absurdos cuentan como no reportados."""
    cuerpo = (
        '{"id":"x","object":"chat.completion","created":1,"model":"model-a",'
        '"choices":[{"index":0,"message":{"role":"assistant","content":"Hola"},'
        f'"finish_reason":"stop"}}],"usage":{{"prompt_tokens":{valor},'
        f'"completion_tokens":{valor}}}}}'
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=cuerpo.encode(), headers={"content-type": "application/json"}
            )
        )
        peticion = _peticion(messages=[{"role": "user", "content": f"Hola {valor}"}])
        r = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert 0 < fila.tokens_in < 1000
    # Sin completion_tokens válido la salida se liquida a la reservada.
    assert fila.tokens_out == app.state.gateway.settings.budget_estimate_max_tokens
    # La respuesta al cliente sigue siendo JSON válido (sin Infinity).
    json.loads(r.text, parse_constant=lambda c: pytest.fail(f"constante {c} en la respuesta"))


async def test_sin_completion_tokens_se_liquida_a_la_salida_reservada(app, client, clave):
    """El razonamiento oculto no se ve en la respuesta: sin completion_tokens,
    una respuesta visible corta se liquida a la salida reservada (max_tokens,
    max_completion_tokens × n o el valor por defecto), no a ~1 token."""
    cuerpo = chat_response(content="Sí.")
    cuerpo["usage"] = {"prompt_tokens": 10, "completion_tokens": None}
    por_defecto = app.state.gateway.settings.budget_estimate_max_tokens
    casos = [
        ({"max_tokens": 300}, 300),
        ({"max_tokens": 1000, "max_completion_tokens": 200, "n": 2}, 400),
        ({}, por_defecto),
    ]
    for i, (extra, esperado) in enumerate(casos):
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(200, json=cuerpo)
            )
            peticion = _peticion(messages=[{"role": "user", "content": f"Razona {i}"}], **extra)
            r = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
        assert r.status_code == 200
        with app.state.session_factory() as session:
            fila = session.query(Usage).order_by(Usage.id.desc()).first()
        assert fila.tokens_out == esperado, extra
    # Con completion_tokens reportado se factura lo reportado, no la reserva.
    cuerpo["usage"] = {"prompt_tokens": 10, "completion_tokens": 2}
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=cuerpo)
        )
        peticion = _peticion(messages=[{"role": "user", "content": "Reportado"}], max_tokens=300)
        r = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
    with app.state.session_factory() as session:
        assert session.query(Usage).order_by(Usage.id.desc()).first().tokens_out == 2


async def test_audio_base64_nunca_por_debajo_de_la_cota(app, client, clave, monkeypatch):
    """Un audio pequeño a bajo bitrate puede durar mucho: `input_audio` cuenta al
    menos IG_BUDGET_ESTIMATE_AUDIO_TOKENS en la estimación de entrada."""
    import base64

    monkeypatch.setattr(app.state.gateway.settings, "budget_estimate_audio_tokens", 3000)
    corto = base64.b64encode(b"\x00" * 2_000).decode()  # 10 tokens por bytes
    # Entrada: input_audio.
    nulo = chat_response()
    nulo["usage"] = {"prompt_tokens": None, "completion_tokens": 3}
    mensajes = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Transcribe"},
                {"type": "input_audio", "input_audio": {"data": corto, "format": "mp3"}},
            ],
        }
    ]
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=nulo)
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(messages=mensajes), headers=_headers(clave)
        )
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert 3000 <= fila.tokens_in <= 3000 + 60


async def test_usage_anidado_no_finito_se_anula(app, client, clave):
    """`prompt_tokens_details.cached_tokens: 1e400` también rompía el JSON de la
    respuesta: se anula a cualquier nivel dentro de `usage`."""
    cuerpo = (
        '{"id":"x","object":"chat.completion","created":1,"model":"model-a",'
        '"choices":[{"index":0,"message":{"role":"assistant","content":"Hola"},'
        '"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":2,'
        '"prompt_tokens_details":{"cached_tokens":1e400},'
        '"completion_tokens_details":{"reasoning_tokens":-1e400,"x":[1e400, 3]}}}'
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=cuerpo.encode(), headers={"content-type": "application/json"}
            )
        )
        peticion = _peticion(messages=[{"role": "user", "content": "Anidado"}])
        r = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
    assert r.status_code == 200
    uso = json.loads(r.text, parse_constant=lambda c: pytest.fail(f"constante {c}"))["usage"]
    assert uso["prompt_tokens_details"]["cached_tokens"] is None
    assert uso["completion_tokens_details"] == {"reasoning_tokens": None, "x": [None, 3]}
    assert uso["prompt_tokens"] == 7


async def test_reserva_de_salida_con_audio_cubre_la_cota_de_audio(app, client, clave):
    """Con salida de audio pedida, cada elección reserva texto + cota de audio,
    igual que la liquidación suma texto y audio: reserva ≥ liquidación."""
    gw = app.state.gateway
    cota = gw.settings.budget_estimate_audio_tokens
    base = {"max_tokens": 100, "n": 2}
    assert gw._reserved_output_tokens(base) == 200
    assert gw._reserved_output_tokens({**base, "modalities": ["text", "audio"]}) == 2 * (
        100 + cota
    )
    assert gw._reserved_output_tokens(
        {**base, "audio": {"voice": "alloy", "format": "mp3"}}
    ) == 2 * (100 + cota)
    assert gw._reserved_output_tokens({**base, "modalities": ["text"]}) == 200
    # Y la liquidación sin usage de un audio corto coincide con lo reservado.
    import base64

    corto = base64.b64encode(b"\x00" * 2_000).decode()
    cuerpo = chat_response()
    cuerpo["choices"][0]["message"] = {
        "role": "assistant", "content": None, "audio": {"id": "a", "data": corto},
    }
    cuerpo["usage"] = {"prompt_tokens": 10, "completion_tokens": None}
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=cuerpo)
        )
        peticion = _peticion(
            messages=[{"role": "user", "content": "Habla"}],
            max_tokens=100,
            modalities=["text", "audio"],
            audio={"voice": "alloy", "format": "mp3"},
        )
        r = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
    assert r.status_code == 200
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila.tokens_out == 100 + cota


async def test_referencias_opacas_cuentan_la_cota(app, client, clave, monkeypatch):
    """Referencias sin datos (audio previo por `id`, `input_file` con file_id,
    imágenes por file_id) cuentan la cota conservadora, no el texto del id."""
    from inferagate.api.usage import TOKENS_IMAGEN_REF as TOKENS_IMAGEN_HIGH

    monkeypatch.setattr(app.state.gateway.settings, "budget_estimate_audio_tokens", 3000)
    monkeypatch.setattr(app.state.gateway.settings, "budget_estimate_file_ref_tokens", 5000)
    nulo = chat_response()
    nulo["usage"] = {"prompt_tokens": None, "completion_tokens": 3}
    casos = [
        (
            [
                {"role": "user", "content": "Habla"},
                {"role": "assistant", "content": None, "audio": {"id": "audio_abc123"}},
                {"role": "user", "content": "Otra vez"},
            ],
            3000,
        ),
        (
            [{"role": "user", "content": [
                {"type": "input_file", "file_id": "file-abc123"},
            ]}],
            5000,
        ),
        (
            [{"role": "user", "content": [
                {"type": "input_file", "file_url": "https://example.com/doc.pdf"},
            ]}],
            5000,
        ),
        (
            [{"role": "user", "content": [
                {"type": "image_file", "image_file": {"file_id": "file-img"}},
            ]}],
            TOKENS_IMAGEN_HIGH,
        ),
        (
            [{"role": "user", "content": [
                {"type": "input_image", "file_id": "file-img2", "detail": "auto"},
            ]}],
            TOKENS_IMAGEN_HIGH,
        ),
    ]
    for i, (mensajes, minimo) in enumerate(casos):
        mensajes = [*mensajes, {"role": "user", "content": f"caso {i}"}]
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(200, json=nulo)
            )
            r = await client.post(
                "/v1/chat/completions", json=_peticion(messages=mensajes), headers=_headers(clave)
            )
        assert r.status_code == 200
        with app.state.session_factory() as session:
            fila = session.query(Usage).order_by(Usage.id.desc()).first()
        assert minimo <= fila.tokens_in <= minimo + 80, (i, fila.tokens_in)


def test_reported_tokens_acepta_solo_enteros_validos():
    """0.9 se truncaba a 0 (petición gratis); los floats enteros sí valen."""
    from inferagate.api.usage import reported_tokens

    assert reported_tokens({"t": 7}, "t") == 7
    assert reported_tokens({"t": 7.0}, "t") == 7
    assert reported_tokens({"t": 0}, "t") == 0
    for malo in (0.9, 12.5, -1, -1.0, True, False, "7", None, float("inf"), float("nan")):
        assert reported_tokens({"t": malo}, "t") is None, malo
    # Entero de 400 dígitos: math.isfinite lanzaba OverflowError.
    assert reported_tokens({"t": 10**399}, "t") is None
    assert reported_tokens({"t": -(10**399)}, "t") is None


def _png(ancho: int, alto: int) -> str:
    """data: URI con solo la cabecera de un PNG (firma + IHDR) y relleno."""
    import base64
    import struct

    cabecera = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
    cabecera += struct.pack(">II", ancho, alto) + b"\x08\x02\x00\x00\x00" + b"\x00" * 4
    return "data:image/png;base64," + base64.b64encode(cabecera + b"\x00" * 5_000).decode()


async def test_imagen_por_teselas_de_su_cabecera_o_cota(app, client, clave, monkeypatch):
    """Con data: URI legible se cuentan sus teselas; sin dimensiones (URL) se usa
    IG_BUDGET_ESTIMATE_IMAGE_TOKENS, por defecto el máximo de la regla (1445)."""
    from inferagate.api.image_size import MAX_TOKENS_IMAGEN_HIGH

    assert app.state.gateway.settings.budget_estimate_image_tokens == MAX_TOKENS_IMAGEN_HIGH
    nulo = chat_response()
    nulo["usage"] = {"prompt_tokens": None, "completion_tokens": 3}
    casos = [
        ({"url": _png(4096, 1024)}, 765),
        ({"url": _png(1024, 1024)}, 765),
        ({"url": _png(2048, 768)}, 1445),
        ({"url": _png(8192, 1024)}, 765),  # 8:1: 2048×256 → 4 teselas
        ({"url": "https://example.com/foto.png"}, MAX_TOKENS_IMAGEN_HIGH),
        ({"url": _png(4096, 1024), "detail": "low"}, 85),
    ]
    for i, (imagen, esperado) in enumerate(casos):
        mensajes = [{"role": "user", "content": [
            {"type": "text", "text": f"Imagen {i}"},
            {"type": "image_url", "image_url": imagen},
        ]}]
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://backend-a.test/v1/chat/completions").mock(
                return_value=Response(200, json=nulo)
            )
            r = await client.post(
                "/v1/chat/completions", json=_peticion(messages=mensajes), headers=_headers(clave)
            )
        assert r.status_code == 200
        with app.state.session_factory() as session:
            fila = session.query(Usage).order_by(Usage.id.desc()).first()
        assert esperado <= fila.tokens_in <= esperado + 40, (i, fila.tokens_in)
    # La cota de tamaño desconocido sigue siendo configurable.
    monkeypatch.setattr(app.state.gateway.settings, "budget_estimate_image_tokens", 3333)
    mensajes = [{"role": "user", "content": [
        {"type": "text", "text": "Imagen remota"},
        {"type": "image_url", "image_url": {"url": "https://example.com/otra.png"}},
    ]}]
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=nulo)
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(messages=mensajes), headers=_headers(clave)
        )
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert 3333 <= fila.tokens_in <= 3333 + 40


@pytest.mark.parametrize("salida", ["justa", "ascii-larga", "audio-enorme"])
@pytest.mark.parametrize("stream", [False, True], ids=["no-stream", "stream"])
@pytest.mark.parametrize("max_tokens", [None, 50], ids=["sin-max", "max50"])
@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize("modalidad", ["texto", "audio", "texto+audio"])
async def test_invariante_reserva_cubre_liquidacion_sin_usage(
    app, client, clave, monkeypatch, modalidad, n, max_tokens, stream, salida
):
    """Invariante por construcción: sin usage del backend, la salida liquidada
    nunca supera la reservada, para cualquier combinación de modalidad, n,
    max_tokens (o su ausencia) y streaming, y cualquier forma de salida:
    - justa: texto de `max_tokens` caracteres y audio corto por elección;
    - ascii-larga: texto de 4 × `max_tokens` caracteres (≈ `max_tokens` tokens
      reales), que la heurística de 1 token/byte estimaba en 4× la reserva;
    - audio-enorme: base64 muy por encima de la cota de audio.
    Sin límite del cliente, la petición reenviada lleva el límite inyectado."""
    import base64

    gw = app.state.gateway
    monkeypatch.setattr(gw.settings, "budget_estimate_audio_tokens", 50)
    ajustes = gw.settings
    texto_max = max_tokens or ajustes.budget_estimate_max_tokens
    pide_audio = "audio" in modalidad
    con_texto = "texto" in modalidad
    peticion = _peticion(
        messages=[{"role": "user", "content": f"{modalidad} {n} {max_tokens} {salida}"}]
    )
    peticion["n"] = n
    if max_tokens is not None:
        peticion["max_tokens"] = max_tokens
    if pide_audio:
        peticion["modalities"] = ["text", "audio"] if con_texto else ["audio"]
        peticion["audio"] = {"voice": "alloy", "format": "mp3"}
    reservado = gw._reserved_output_tokens(peticion)

    largo_texto = 4 * texto_max if salida == "ascii-larga" else texto_max
    bytes_audio = 200 * 50 * 10 if salida == "audio-enorme" else 1_000
    audio = base64.b64encode(b"\x00" * bytes_audio).decode()
    mensajes = []
    for _ in range(n):
        mensaje: dict = {"role": "assistant", "content": "x" * largo_texto if con_texto else None}
        if pide_audio:
            mensaje["audio"] = {"id": "a", "data": audio}
        mensajes.append(mensaje)

    if stream:
        trozos = b""
        for i, mensaje in enumerate(mensajes):
            cuerpo_chunk = {"id": "c", "object": "chat.completion.chunk", "model": "model-a",
                            "choices": [{"index": i, "delta": mensaje}]}
            trozos += b"data: " + json.dumps(cuerpo_chunk).encode() + b"\n\n"
        trozos += b"data: [DONE]\n\n"
        respuesta = Response(200, content=trozos, headers={"content-type": "text/event-stream"})
        peticion["stream"] = True
    else:
        cuerpo = chat_response()
        cuerpo["choices"] = [
            {"index": i, "message": m, "finish_reason": "stop"} for i, m in enumerate(mensajes)
        ]
        del cuerpo["usage"]
        respuesta = Response(200, json=cuerpo)
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=respuesta
        )
        r = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
    assert r.status_code == 200
    reenviado = json.loads(ruta.calls.last.request.content)
    if max_tokens is None:
        # Límite inyectado: por elección, texto por defecto + audio si se pide.
        esperado = ajustes.budget_estimate_max_tokens + (50 if pide_audio else 0)
        assert reenviado["max_tokens"] == esperado
        assert reservado == esperado * n
    else:
        assert reenviado["max_tokens"] == max_tokens
    with app.state.session_factory() as session:
        fila = session.query(Usage).order_by(Usage.id.desc()).first()
    assert fila.tokens_out <= reservado
    assert fila.tokens_out == reservado  # sin usage: exactamente la reserva


@pytest.mark.parametrize(
    ("campo", "valor", "estado"),
    [
        ("max_tokens", "1" + "0" * 400, 429),
        ("n", "1" + "0" * 400, 429),
        ("max_completion_tokens", "1" + "0" * 400, 429),
        ("max_tokens", "1e400", 400),
        ("temperature", "1e400", 400),
        ("max_tokens", "NaN", 400),
        ("max_tokens", "Infinity", 400),
    ],
    ids=["max_tokens-entero-enorme", "n-entero-enorme", "max_completion_tokens-entero-enorme",
         "max_tokens-1e400", "temperature-1e400", "max_tokens-NaN", "max_tokens-Infinity"],
)
async def test_limites_enormes_del_cliente_no_revientan(app, client, clave, campo, valor, estado):
    """`max_tokens: 10**400` desbordaba el coste en float (500 antes del
    backend): se acota y la reserva no cabe (429). Un número no finito
    (`1e400` → inf, NaN, Infinity) rompía el reenvío al backend (500): el
    cuerpo se rechaza como JSON inválido (400)."""
    cuerpo = (
        '{"model":"fast","messages":[{"role":"user","content":"hola ' + campo + '"}],'
        f'"{campo}":{valor}}}'
    )
    with respx.mock(assert_all_called=False) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions",
            content=cuerpo.encode(),
            headers={**_headers(clave), "content-type": "application/json"},
        )
    assert r.status_code == estado, r.text
    codigo = "budget_insufficient" if estado == 429 else "invalid_json"
    assert r.json()["error"]["code"] == codigo
    assert not ruta.called


@pytest.mark.parametrize("parametro", ["max_tokens", "max_completion_tokens"])
async def test_limite_inyectado_usa_el_parametro_configurado(
    app, client, clave, monkeypatch, parametro
):
    """IG_BUDGET_INJECTED_LIMIT_PARAM elige la clave del límite inyectado (los
    modelos de razonamiento de OpenAI rechazan `max_tokens`)."""
    ajustes = app.state.gateway.settings
    monkeypatch.setattr(ajustes, "budget_injected_limit_param", parametro)
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        peticion = _peticion(messages=[{"role": "user", "content": f"Límite {parametro}"}])
        r = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
    assert r.status_code == 200
    reenviado = json.loads(ruta.calls.last.request.content)
    assert reenviado[parametro] == ajustes.budget_estimate_max_tokens
    otro = {"max_tokens", "max_completion_tokens"} - {parametro}
    assert not otro & reenviado.keys()


@pytest.mark.parametrize("parametro", ["max_tokens", "max_completion_tokens"])
async def test_limite_inyectado_por_backend(app, client, clave, monkeypatch, parametro):
    """`injected_limit_param` del backend manda sobre el ajuste global."""
    monkeypatch.setattr(app.state.gateway.settings, "budget_injected_limit_param", "max_tokens")
    chain, _ = app.state.gateway.router.chain_for("fast")
    monkeypatch.setattr(chain[0], "injected_limit_param", parametro)
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        peticion = _peticion(messages=[{"role": "user", "content": f"Backend {parametro}"}])
        r = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
    assert r.status_code == 200
    reenviado = json.loads(ruta.calls.last.request.content)
    assert parametro in reenviado
    assert len({"max_tokens", "max_completion_tokens"} & reenviado.keys()) == 1


@pytest.mark.parametrize("configurado", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("del_cliente", ["max_tokens", "max_completion_tokens"])
async def test_limite_del_cliente_no_se_toca(
    app, client, clave, monkeypatch, configurado, del_cliente
):
    """Si el cliente ya envía cualquiera de las dos claves no se inyecta nada."""
    monkeypatch.setattr(app.state.gateway.settings, "budget_injected_limit_param", configurado)
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        peticion = _peticion(messages=[{"role": "user", "content": f"{configurado} {del_cliente}"}])
        peticion[del_cliente] = 77
        r = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
    assert r.status_code == 200
    reenviado = json.loads(ruta.calls.last.request.content)
    assert {"max_tokens", "max_completion_tokens"} & reenviado.keys() == {del_cliente}
    assert reenviado[del_cliente] == 77


def test_parametro_de_limite_validado():
    from pydantic import ValidationError

    from inferagate.config import BackendConfig
    from inferagate.settings import Settings

    assert Settings().budget_injected_limit_param == "max_tokens"
    with pytest.raises(ValidationError):
        Settings(budget_injected_limit_param="max_output_tokens")
    base = {"name": "b", "base_url": "http://x/v1", "model": "m"}
    assert BackendConfig(**base).injected_limit_param is None
    with pytest.raises(ValidationError):
        BackendConfig(**base, injected_limit_param="limit")


def _json_estricto(texto: str):
    return json.loads(texto, parse_constant=lambda c: pytest.fail(f"constante {c} en la respuesta"))


async def test_no_finitos_fuera_de_usage_no_dan_500_ni_envenenan_la_cache(app, client, clave):
    """Un backend en Python con `json.dumps` por defecto emite `-Infinity`/`NaN`
    (p. ej. en logprobs) y `1e400` llega como inf: solo se anulaban en `usage`,
    así que la respuesta daba 500 tras facturar y la entrada cacheada repetía el
    500 en cada acierto. Ahora se anulan a cualquier nivel."""
    cuerpo = (
        '{"id":"x","object":"chat.completion","created":1,"model":"model-a",'
        '"choices":[{"index":0,"message":{"role":"assistant","content":"Hola"},'
        '"logprobs":{"content":[{"token":"Hola","logprob":-Infinity,'
        '"top_logprobs":[{"token":"Adiós","logprob":NaN,"x":1e400}]}]},'
        '"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":2}}'
    )
    peticion = _peticion(messages=[{"role": "user", "content": "Logprobs raros"}])
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=cuerpo.encode(), headers={"content-type": "application/json"}
            )
        )
        r1 = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
        r2 = await client.post("/v1/chat/completions", json=peticion, headers=_headers(clave))
    for r, cache in ((r1, "miss"), (r2, "hit-exact")):
        assert r.status_code == 200, r.text
        assert r.headers["x-inferagate-cache"] == cache
        logprob = _json_estricto(r.text)["choices"][0]["logprobs"]["content"][0]
        assert logprob["logprob"] is None
        assert logprob["top_logprobs"][0] == {"token": "Adiós", "logprob": None, "x": None}
    assert ruta.call_count == 1  # el segundo vino de la caché
    with app.state.session_factory() as session:
        filas = session.query(Usage).order_by(Usage.id).all()
    assert [f.tokens_in for f in filas] == [7, 7]  # el de caché también se registra


async def test_surrogate_suelto_se_reenvia_escapado(app, client, clave):
    """`\\ud83d` suelto (válido como escape JSON, no como UTF-8) daba 500 al
    codificar la respuesta; se reenvía con el mismo escape."""
    cuerpo = json.dumps(chat_response(content="medio emoji \ud83d"))  # ensure_ascii: escape
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=cuerpo.encode(), headers={"content-type": "application/json"}
            )
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(messages=[{"role": "user", "content": "Surrogate"}]),
            headers=_headers(clave),
        )
    assert r.status_code == 200
    assert "\\ud83d" in r.text
    assert json.loads(r.text)["choices"][0]["message"]["content"] == "medio emoji \ud83d"


@pytest.mark.parametrize(
    ("ruta", "peticion"),
    [
        ("http://backend-a.test/v1/chat/completions", _peticion()),
        ("http://backend-emb.test/v1/embeddings", {"model": "embed", "input": "hola"}),
    ],
    ids=["chat", "embeddings"],
)
async def test_4xx_con_cuerpo_no_utf8_o_nan_se_reenvia(app, client, clave, ruta, peticion):
    """El 4xx del backend se reenvía tal cual aunque su cuerpo no sea UTF-8
    (UnicodeDecodeError no es JSONDecodeError: daba 500) o traiga NaN."""
    endpoint = "/v1/chat/completions" if "chat" in ruta else "/v1/embeddings"
    with respx.mock(assert_all_called=True) as mock:
        mock.post(ruta).mock(
            return_value=Response(
                403, content=b"Acc\xe8s refus\xe9", headers={"content-type": "text/plain"}
            )
        )
        r = await client.post(endpoint, json=peticion, headers=_headers(clave))
    assert r.status_code == 403
    assert _json_estricto(r.text)["error"]["message"].startswith("Acc")

    with respx.mock(assert_all_called=True) as mock:
        mock.post(ruta).mock(
            return_value=Response(
                400,
                content=b'{"error":{"message":"param raro","value":NaN}}',
                headers={"content-type": "application/json"},
            )
        )
        r = await client.post(endpoint, json=peticion, headers=_headers(clave))
    assert r.status_code == 400
    assert _json_estricto(r.text) == {"error": {"message": "param raro", "value": None}}


async def test_embeddings_con_nan_no_dan_500(app, client, clave):
    cuerpo = (
        '{"object":"list","model":"model-emb","usage":{"prompt_tokens":3,"total_tokens":3},'
        '"data":[{"object":"embedding","index":0,"embedding":[0.5,NaN,-Infinity]}]}'
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-emb.test/v1/embeddings").mock(
            return_value=Response(
                200, content=cuerpo.encode(), headers={"content-type": "application/json"}
            )
        )
        r = await client.post(
            "/v1/embeddings", json={"model": "embed", "input": "hola"}, headers=_headers(clave)
        )
    assert r.status_code == 200
    assert _json_estricto(r.text)["data"][0]["embedding"] == [0.5, None, None]


async def test_stream_4xx_con_nan_se_reenvia(app, client, clave):
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                422,
                content=b'{"error":{"message":"x","value":Infinity}}',
                headers={"content-type": "application/json"},
            )
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion(stream=True), headers=_headers(clave)
        )
    assert r.status_code == 422
    assert _json_estricto(r.text) == {"error": {"message": "x", "value": None}}
