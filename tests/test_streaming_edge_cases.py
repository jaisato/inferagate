"""Facturación honesta y cortes a mitad de stream: estimación de tokens sobre
los mensajes originales (pre-guardarraíles), tiktoken opcional y chunk de
error + [DONE] cuando el backend se corta en pleno streaming."""

from __future__ import annotations

import asyncio
import json
import sys
import types

import httpx
import pytest
import respx
from httpx import Response

from inferagate.api import openai_compat
from inferagate.api.usage import TOKENS_CEBADO_RESPUESTA, TOKENS_POR_MENSAJE
from inferagate.auth.middleware import AuthContext
from inferagate.db import ApiKey, Usage
from tests.conftest import crear_clave

CHUNK_HOLA = (
    b'data: {"id":"c1","object":"chat.completion.chunk","model":"model-a",'
    b'"choices":[{"index":0,"delta":{"role":"assistant","content":"Hola"}}]}\n\n'
)
CHUNK_MUNDO = (
    b'data: {"id":"c1","object":"chat.completion.chunk","model":"model-a",'
    b'"choices":[{"index":0,"delta":{"content":" mundo"}}]}\n\n'
)
SSE_SIN_USAGE = CHUNK_HOLA + CHUNK_MUNDO + b"data: [DONE]\n\n"


class _FlujoRoto(httpx.AsyncByteStream):
    """Stream SSE que se corta con un error de transporte tras el primer chunk."""

    async def __aiter__(self):
        yield CHUNK_HOLA
        raise httpx.ReadError("conexión perdida a mitad de stream")


def _peticion(contenido: str = "Saluda") -> dict:
    return {
        "model": "fast",
        "messages": [{"role": "user", "content": contenido}],
        "stream": True,
    }


def _entrada_estimada(contenido: str) -> int:
    """Estimación de un único mensaje de usuario con la heurística sin tokenizador:
    texto facturable (rol + contenido) más el enmarcado de la plantilla."""
    texto = f"user {contenido}"
    return (
        openai_compat.heuristic_tokens(texto) + TOKENS_POR_MENSAJE + TOKENS_CEBADO_RESPUESTA
    )


def _datos_sse(texto: str) -> list[str]:
    return [linea[5:].strip() for linea in texto.splitlines() if linea.startswith("data:")]


def _ultima_fila(app) -> Usage:
    with app.state.session_factory() as session:
        return session.query(Usage).order_by(Usage.id.desc()).first()


async def test_streaming_backend_drop_mid_stream_emits_error_and_done(app, client):
    clave = crear_clave(app, name="corte")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, stream=_FlujoRoto(), headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    datos = _datos_sse(r.text)
    assert datos[-1] == "[DONE]"
    error = json.loads(datos[-2])["error"]
    assert error["code"] == "stream_interrupted"
    assert error["type"] == "upstream_error"
    # El primer chunk llegó al cliente antes del corte.
    assert "Hola" in datos[0]
    # La fila de uso se registra igualmente (estimada, sin usage del backend).
    fila = _ultima_fila(app)
    assert fila is not None
    assert fila.tokens_in >= 1


async def test_streaming_usage_missing_estimates_from_original_messages(app, client):
    clave = crear_clave(app, name="sin-usage", pii_mode="off")
    contenido = "hola " * 20  # 100 chars → 25 tokens (+ rol y enmarcado)
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=SSE_SIN_USAGE, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(contenido),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    fila = _ultima_fila(app)
    assert fila.tokens_in == _entrada_estimada(contenido)
    # "Hola mundo" son 3 tokens visibles, pero sin completion_tokens la salida
    # se liquida a la reservada (IG_BUDGET_ESTIMATE_MAX_TOKENS sin max_tokens).
    assert fila.tokens_out == app.state.gateway.settings.budget_estimate_max_tokens


async def test_estimation_uses_pre_guardrail_messages(app, client):
    clave = crear_clave(app, name="con-pii", pii_mode="mask")
    contenido = (
        "escribe un correo a persona.de.contacto.muy.larga@dominio-corporativo.example.com "
        "agradeciendo la reunión de ayer y proponiendo fecha para la siguiente"
    )
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=SSE_SIN_USAGE, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(contenido),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    # El backend recibió el mensaje enmascarado (sin el email)...
    enviado = json.loads(ruta.calls[0].request.content)["messages"][0]["content"]
    assert "persona.de.contacto.muy.larga" not in enviado
    assert len(enviado) != len(contenido)
    # ...pero la facturación estima sobre el mensaje original del cliente.
    fila = _ultima_fila(app)
    assert fila.tokens_in == _entrada_estimada(contenido)


def test_tiktoken_estimation_when_available(monkeypatch):
    class _Encoder:
        def encode(self, texto: str, **_: object) -> list[str]:
            return texto.split()  # un token por palabra, determinista

    def _encoding_for_model(modelo: str) -> _Encoder:
        if modelo == "modelo-desconocido":
            raise KeyError(modelo)
        return _Encoder()

    falso = types.SimpleNamespace(encoding_for_model=_encoding_for_model)
    monkeypatch.setitem(sys.modules, "tiktoken", falso)
    monkeypatch.setattr(openai_compat, "_ENCODERS", {})

    assert openai_compat.estimate_tokens("uno dos tres", "modelo-conocido") == 3
    # Modelo que tiktoken no conoce → heurística ≈4 chars/token.
    # Modelo que tiktoken no conoce → heurística (por defecto 1 token/carácter ASCII).
    assert openai_compat.estimate_tokens("x" * 40, "modelo-desconocido") == 40


def test_estimation_fallback_without_tiktoken(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", None)  # import → ImportError
    monkeypatch.setattr(openai_compat, "_ENCODERS", {})

    assert openai_compat.estimate_tokens("x" * 40, "cualquier-modelo") == 40
    assert openai_compat.estimate_tokens("", "cualquier-modelo") == 1


def test_tiktoken_special_tokens_in_text_do_not_raise(monkeypatch):
    """tiktoken lanza ValueError ante «<|endoftext|>» salvo disallowed_special=();
    ese texto lo controla el cliente (mensajes, tools, response_format)."""

    class _EncoderEstricto:
        def encode(self, texto: str, *, disallowed_special="all", **_: object) -> list[str]:
            if "<|endoftext|>" in texto and disallowed_special == "all":
                raise ValueError("Encountered text corresponding to disallowed special token")
            return texto.split()

    falso = types.SimpleNamespace(encoding_for_model=lambda modelo: _EncoderEstricto())
    monkeypatch.setitem(sys.modules, "tiktoken", falso)
    monkeypatch.setattr(openai_compat, "_ENCODERS", {})

    # Cuenta con el tokenizador (3 «palabras»), no con la heurística (26 // 4 = 6).
    assert openai_compat.estimate_tokens("uno <|endoftext|> dos", "modelo") == 3


def test_tiktoken_failure_falls_back_to_heuristic(monkeypatch):
    class _EncoderRoto:
        def encode(self, texto: str, **_: object) -> list[str]:
            raise ValueError("fallo inesperado")

    falso = types.SimpleNamespace(encoding_for_model=lambda modelo: _EncoderRoto())
    monkeypatch.setitem(sys.modules, "tiktoken", falso)
    monkeypatch.setattr(openai_compat, "_ENCODERS", {})

    assert openai_compat.estimate_tokens("x" * 40, "modelo") == 40


def test_heuristic_is_conservative_for_non_ascii(monkeypatch):
    """Sin tiktoken, lo no ASCII cuenta un token por byte UTF-8 (cota superior
    de un BPE a nivel de byte): CJK 3 por carácter, emoji 4. `len // 4` y un
    token por carácter los infraestimaban; el ASCII sigue a ≈4 chars/token."""
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    monkeypatch.setattr(openai_compat, "_ENCODERS", {})

    cjk = "你好世界，这是一个测试。" * 10  # 120 caracteres de 3 bytes
    emoji = "🎉🚀😀👍" * 25  # 100 caracteres de 4 bytes
    assert openai_compat.estimate_tokens(cjk, "m") == 3 * len(cjk)
    assert openai_compat.estimate_tokens(emoji, "m") == 4 * len(emoji)
    assert openai_compat.estimate_tokens("x" * 41, "m") == 41  # 1 token/carácter ASCII
    assert openai_compat.estimate_tokens("abcd€", "m") == 7  # 4 (ASCII) + 3 (€)
    assert openai_compat.estimate_tokens("a\ud800", "m") == 4  # surrogate: no lanza


def test_heuristic_ascii_ratio_is_configurable(monkeypatch):
    """La razón ASCII es configurable; por defecto 1.0 (un token por byte, cota
    segura: texto de alta entropía como base64 o hashes ya no se infraestima)."""
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    monkeypatch.setattr(openai_compat, "_ENCODERS", {})

    alta_entropia = "q8ZrT1vXk3Lm9PwA2sYd" * 10  # 200 caracteres tipo base64
    assert openai_compat.estimate_tokens(alta_entropia, "m") == 200

    assert openai_compat.estimate_tokens("x" * 41, "m", 4) == 11  # ceil(41 / 4)
    assert openai_compat.estimate_tokens("abcd€", "m", 4) == 4  # 1 (ASCII) + 3 (€)
    assert openai_compat.estimate_tokens("x" * 10, "m", 2.5) == 4
    for malo in (0, -1):
        with pytest.raises(ValueError):
            openai_compat.validate_ascii_ratio(malo)


def test_heuristic_ratio_setting_must_be_positive():
    from pydantic import ValidationError

    from inferagate.settings import Settings

    assert Settings().budget_heuristic_ascii_chars_per_token == 1.0
    assert Settings(budget_heuristic_ascii_chars_per_token=4).budget_heuristic_ascii_chars_per_token == 4
    with pytest.raises(ValidationError):
        Settings(budget_heuristic_ascii_chars_per_token=0)


@pytest.mark.parametrize(
    "campo",
    [
        "budget_estimate_max_tokens",
        "budget_estimate_file_ref_tokens",
        "budget_estimate_audio_tokens",
        "budget_estimate_image_tokens",
        "budget_heuristic_ascii_chars_per_token",
    ],
)
def test_cotas_de_estimacion_rechazan_cero_y_negativos(campo):
    """Una cota 0 o negativa reservaría 0 (o menos) y saltaría el presupuesto."""
    from pydantic import ValidationError

    from inferagate.settings import Settings

    assert getattr(Settings(), campo) > 0  # los valores por defecto cargan
    for malo in (0, -1):
        with pytest.raises(ValidationError):
            Settings(**{campo: malo})
    assert getattr(Settings(**{campo: 1}), campo) == 1


@pytest.mark.parametrize(
    "variable",
    [
        "IG_BUDGET_ESTIMATE_MAX_TOKENS",
        "IG_BUDGET_ESTIMATE_FILE_REF_TOKENS",
        "IG_BUDGET_ESTIMATE_AUDIO_TOKENS",
        "IG_BUDGET_ESTIMATE_IMAGE_TOKENS",
        "IG_BUDGET_HEURISTIC_ASCII_CHARS_PER_TOKEN",
    ],
)
def test_cotas_desde_entorno_rechazan_cero(monkeypatch, variable):
    from pydantic import ValidationError

    from inferagate.settings import Settings

    monkeypatch.setenv(variable, "0")
    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize("malo", [float("inf"), "inf", "1e400", float("nan"), "nan", 101, "-inf"])
def test_razon_ascii_debe_ser_finita_y_acotada(monkeypatch, malo):
    """Una razón infinita (o enorme) daba ascii / inf = 0 tokens: presupuesto
    saltado. Debe ser finita y estar en (0, 100]."""
    from pydantic import ValidationError

    from inferagate.settings import Settings

    with pytest.raises(ValidationError):
        Settings(budget_heuristic_ascii_chars_per_token=malo)
    monkeypatch.setenv("IG_BUDGET_HEURISTIC_ASCII_CHARS_PER_TOKEN", str(malo))
    with pytest.raises(ValidationError):
        Settings()


def test_razon_ascii_limites_validos():
    from inferagate.settings import Settings

    assert Settings(budget_heuristic_ascii_chars_per_token=100).budget_heuristic_ascii_chars_per_token == 100
    assert Settings(budget_heuristic_ascii_chars_per_token=0.5).budget_heuristic_ascii_chars_per_token == 0.5


@pytest.mark.parametrize("malo", [5e-324, 1e-10, 0.09])
def test_razon_ascii_diminuta_rechazada(monkeypatch, malo):
    """5e-324 pasaba `gt=0`: ascii / razón = inf y math.ceil lanzaba OverflowError
    (500). El mínimo práctico es 0.1 (1.0 ya es un token por byte)."""
    from pydantic import ValidationError

    from inferagate.settings import Settings

    with pytest.raises(ValidationError):
        Settings(budget_heuristic_ascii_chars_per_token=malo)
    monkeypatch.setenv("IG_BUDGET_HEURISTIC_ASCII_CHARS_PER_TOKEN", repr(malo))
    with pytest.raises(ValidationError):
        Settings()
    with pytest.raises(ValueError):
        openai_compat.validate_ascii_ratio(malo)


def test_razon_ascii_minima_estima_finito(monkeypatch):
    from inferagate.settings import Settings

    monkeypatch.setitem(sys.modules, "tiktoken", None)
    monkeypatch.setattr(openai_compat, "_ENCODERS", {})
    assert Settings(budget_heuristic_ascii_chars_per_token=0.1).budget_heuristic_ascii_chars_per_token == 0.1
    razon = openai_compat.validate_ascii_ratio(0.1)
    assert openai_compat.estimate_tokens("x" * 100_000, "m", razon) == 1_000_000


@pytest.mark.parametrize(
    "campo",
    [
        "budget_estimate_max_tokens",
        "budget_estimate_file_ref_tokens",
        "budget_estimate_audio_tokens",
        "budget_estimate_image_tokens",
    ],
)
def test_cotas_enteras_con_limite_superior(campo):
    """10**400 en una cota desbordaba el coste en float (OverflowError → 500)."""
    from pydantic import ValidationError

    from inferagate.settings import MAX_TOKENS_COTA, Settings

    assert getattr(Settings(**{campo: MAX_TOKENS_COTA}), campo) == MAX_TOKENS_COTA
    for malo in (MAX_TOKENS_COTA + 1, 10**400):
        with pytest.raises(ValidationError):
            Settings(**{campo: malo})


@pytest.mark.parametrize("malo", [float("inf"), float("-inf"), float("nan"), 101, 0])
def test_validate_ascii_ratio_rechaza_no_finitos(malo):
    with pytest.raises(ValueError):
        openai_compat.validate_ascii_ratio(malo)
    assert openai_compat.validate_ascii_ratio(4) == 4.0


def test_razon_ascii_por_gateway_sin_estado_global(tmp_path, monkeypatch):
    """Dos apps en el mismo proceso con razones 1 y 100: cada una estima con la
    suya, sea cual sea el orden de creación (antes era un global compartido)."""
    import yaml

    from inferagate.app import create_app
    from inferagate.settings import Settings
    from tests.conftest import MODELS_TEST, PRICES_TEST, DummyRedis

    monkeypatch.setitem(sys.modules, "tiktoken", None)
    monkeypatch.setattr(openai_compat, "_ENCODERS", {})
    (tmp_path / "models.yaml").write_text(yaml.safe_dump(MODELS_TEST), encoding="utf-8")
    (tmp_path / "prices.yaml").write_text(yaml.safe_dump(PRICES_TEST), encoding="utf-8")

    def _app(nombre: str, razon: float):
        ajustes = Settings(
            database_url=f"sqlite:///{tmp_path}/{nombre}.db",
            db_auto_create=True,
            models_config_path=str(tmp_path / "models.yaml"),
            prices_config_path=str(tmp_path / "prices.yaml"),
            semantic_cache_enabled=False,
            budget_heuristic_ascii_chars_per_token=razon,
        )
        return create_app(ajustes, redis_client=DummyRedis())

    texto = "x" * 400
    for orden in ((1.0, 100.0), (100.0, 1.0)):
        apps = {razon: _app(f"app{i}-{razon}", razon) for i, razon in enumerate(orden)}
        for razon, app in apps.items():
            estimado = app.state.gateway._estimar(texto, "modelo-desconocido")
            assert estimado == 400 // int(razon), (orden, razon)


async def test_streaming_chunk_json_que_no_es_objeto_se_reenvia_sin_romper(app, client):
    """Un chunk JSON válido pero no objeto («[]») hacía lanzar ``.get`` dentro
    del relay: el stream moría sin [DONE] y sin registrar bien el uso."""
    clave = crear_clave(app, name="chunk-raro", pii_mode="off")
    sse = CHUNK_HOLA + b"data: []\n\n" + b"data: 1\n\n" + CHUNK_MUNDO + b"data: [DONE]\n\n"
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, content=sse, headers={"content-type": "text/event-stream"})
        )
        r = await client.post(
            "/v1/chat/completions",
            json=_peticion(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    datos = _datos_sse(r.text)
    assert datos[-1] == "[DONE]"
    assert "[]" in datos and "1" in datos
    assert "mundo" in datos[-2]
    assert _ultima_fila(app) is not None


class _FlujoLento(httpx.AsyncByteStream):
    """Stream SSE que entrega un chunk y después tarda: el cliente corta antes."""

    async def __aiter__(self):
        yield CHUNK_HOLA
        await asyncio.sleep(30)  # el cliente se va mucho antes
        yield CHUNK_MUNDO + b"data: [DONE]\n\n"


async def test_stream_cortado_por_el_cliente_se_factura(app):
    """El cliente corta el stream tras recibir contenido: la fila de uso se
    escribe igual y el coste cuenta en el presupuesto.

    sse-starlette cancela el ámbito anyio de la respuesta al detectar la
    desconexión, y esa cancelación se repite en cada `await` del `finally` del
    relay: la escritura de la fila se interrumpía y el coste pendiente se
    descartaba, así que cortar el stream antes del final salía gratis.
    """
    crear_clave(app, name="corta-cliente", pii_mode="off")
    with app.state.session_factory() as session:
        key_id = session.query(ApiKey).filter_by(name="corta-cliente").one().id
    auth = AuthContext(
        key_id=key_id, name="corta-cliente", pii_mode="off", injection_mode="off",
        budget_ratio=0.0, budget_eur=100.0,
    )
    desconectado = asyncio.Event()
    cuerpos: list[bytes] = []

    async def send(mensaje):
        if mensaje["type"] == "http.response.body" and mensaje.get("body"):
            cuerpos.append(mensaje["body"])
            desconectado.set()  # el cliente se va tras el primer chunk

    async def receive():
        await desconectado.wait()
        return {"type": "http.disconnect"}

    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, stream=_FlujoLento(), headers={"content-type": "text/event-stream"}
            )
        )
        respuesta = await app.state.gateway.chat({**_peticion(), "max_tokens": 50}, auth)
        await asyncio.wait_for(
            respuesta({"type": "http", "method": "POST", "headers": []}, receive, send), 10
        )

    assert len(cuerpos) == 1 and b"Hola" in cuerpos[0]  # se cortó a mitad
    with app.state.session_factory() as session:
        filas = session.query(Usage).filter_by(key_id=key_id).all()
    assert len(filas) == 1
    fila = filas[0]
    # Sin usage del backend: entrada estimada y salida liquidada a la reservada.
    assert fila.tokens_in == _entrada_estimada("Saluda")
    assert fila.tokens_out == 50
    assert fila.cost_eur > 0
    assert app.state.budget.in_flight(key_id) == 0.0  # liquidado, nada colgando
