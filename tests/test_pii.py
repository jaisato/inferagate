"""Enmascarado PII con casos reales españoles y modos por clave."""

import json

import pytest

from inferagate.guardrails import GuardrailBlocked
from inferagate.guardrails.pii import apply_pii, mask_text
from tests.conftest import crear_clave


def test_masking_dni_valido():
    res = mask_text("Mi DNI es 12345678Z y quiero tramitar el paro.")
    assert "[DNI]" in res.text
    assert "12345678Z" not in res.text
    assert res.findings == {"dni": 1}


def test_dni_con_letra_invalida_no_se_enmascara():
    # 12345678A no supera el módulo 23 → probable falso positivo, se respeta.
    res = mask_text("Referencia interna 12345678A del expediente.")
    assert "[DNI]" not in res.text
    assert res.findings == {}


def test_masking_nie():
    res = mask_text("El NIE X1234567L caduca en 2027.")
    assert "[NIE]" in res.text
    assert res.findings == {"nie": 1}


def test_masking_iban_espanol():
    res = mask_text("Haz la transferencia al ES91 2100 0418 4502 0005 1332 hoy.")
    assert "[IBAN]" in res.text
    assert "2100" not in res.text
    assert res.findings == {"iban": 1}


def test_masking_email():
    res = mask_text("Escríbeme a jairo.sarabia+test@example.com cuando puedas.")
    assert res.text == "Escríbeme a [EMAIL] cuando puedas."
    assert res.findings == {"email": 1}


@pytest.mark.parametrize(
    "telefono",
    ["612345678", "612 34 56 78", "+34 612 345 678", "0034612345678", "912-345-678"],
)
def test_masking_telefonos_es(telefono):
    res = mask_text(f"Llámame al {telefono} por la tarde.")
    assert "[TELEFONO]" in res.text, telefono
    assert res.findings.get("telefono") == 1


def test_numero_no_telefonico_no_se_enmascara():
    res = mask_text("El expediente 123456789 tiene 42 páginas.")  # empieza por 1
    assert "[TELEFONO]" not in res.text


def test_texto_con_varias_categorias():
    texto = (
        "Soy Ana (ana@test.es), DNI 12345678Z, tel 612345678, "
        "IBAN ES9121000418450200051332."
    )
    res = mask_text(texto)
    assert res.findings == {"email": 1, "dni": 1, "telefono": 1, "iban": 1}
    for marca in ("[EMAIL]", "[DNI]", "[TELEFONO]", "[IBAN]"):
        assert marca in res.text


def test_apply_pii_modo_off_no_toca_nada():
    msgs = [{"role": "user", "content": "DNI 12345678Z"}]
    salida, hallazgos = apply_pii(msgs, "off")
    assert salida == msgs
    assert hallazgos == 0


def test_apply_pii_modo_mask_sustituye():
    msgs = [{"role": "user", "content": "Mi DNI es 12345678Z"}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 1
    assert salida[0]["content"] == "Mi DNI es [DNI]"


def test_apply_pii_modo_block_lanza_excepcion():
    msgs = [{"role": "user", "content": "IBAN ES9121000418450200051332"}]
    with pytest.raises(GuardrailBlocked):
        apply_pii(msgs, "block")


async def test_clave_con_pii_block_recibe_400(app, client):
    clave = crear_clave(app, name="estricta", pii_mode="block")
    r = await client.post(
        "/v1/chat/completions",
        json={"model": "fast", "messages": [{"role": "user", "content": "Mi DNI es 12345678Z"}]},
        headers={"Authorization": f"Bearer {clave}"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "guardrail_pii"


def _llamada(argumentos: str) -> dict:
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": "send_email", "arguments": argumentos},
    }


def test_mask_enmascara_los_argumentos_de_las_tool_calls():
    """Los argumentos de una tool call viajan al backend como el contenido.

    Sin mirarlos, el destinatario y el teléfono de un `send_email` del
    historial llegaban en claro al proveedor aunque la clave estuviera en mask.
    """
    argumentos = json.dumps({"to": "ana.perez@example.com", "tel": 612345678, "n": 3})
    msgs = [
        {"role": "user", "content": "Avisa a Ana"},
        {"role": "assistant", "content": None, "tool_calls": [_llamada(argumentos)]},
    ]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 2
    enviados = salida[1]["tool_calls"][0]["function"]["arguments"]
    # Sigue siendo JSON válido: el número-teléfono pasa a cadena con su marcador.
    assert json.loads(enviados) == {"to": "[EMAIL]", "tel": "[TELEFONO]", "n": 3}
    assert salida[1]["tool_calls"][0]["id"] == "call_1"
    assert salida[1]["content"] is None
    # El original no se muta.
    assert msgs[1]["tool_calls"][0]["function"]["arguments"] == argumentos


def test_mask_argumentos_que_no_son_json_se_enmascaran_como_texto():
    msgs = [{"role": "assistant", "tool_calls": [_llamada('{"to": "ana@example.com"')]}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 1
    assert salida[0]["tool_calls"][0]["function"]["arguments"] == '{"to": "[EMAIL]"'


def test_mask_function_call_antiguo():
    msgs = [
        {
            "role": "assistant",
            "function_call": {"name": "f", "arguments": json.dumps({"dni": "12345678Z"})},
        }
    ]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 1
    assert json.loads(salida[0]["function_call"]["arguments"]) == {"dni": "[DNI]"}


def test_tool_calls_sin_pii_no_se_reescriben():
    argumentos = '{"ciudad":  "Valencia"}'  # formato original intacto
    msgs = [{"role": "assistant", "tool_calls": [_llamada(argumentos)]}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 0
    assert salida is msgs


def test_block_salta_con_pii_solo_en_las_tool_calls():
    argumentos = json.dumps({"iban": "ES9121000418450200051332"})
    msgs = [{"role": "assistant", "tool_calls": [_llamada(argumentos)]}]
    with pytest.raises(GuardrailBlocked):
        apply_pii(msgs, "block")


async def test_el_backend_recibe_las_tool_calls_enmascaradas(app, client):
    import respx
    from httpx import Response

    from tests.conftest import chat_response

    clave = crear_clave(app, name="agente", pii_mode="mask")
    payload = {
        "model": "fast",
        "messages": [
            {"role": "user", "content": "Escribe a Ana"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [_llamada(json.dumps({"to": "ana@example.com"}))],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "enviado"},
        ],
    }
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions", json=payload, headers={"Authorization": f"Bearer {clave}"}
        )
    assert r.status_code == 200
    enviado = ruta.calls.last.request.content.decode()
    assert "ana@example.com" not in enviado
    llamada = json.loads(enviado)["messages"][1]["tool_calls"][0]
    assert json.loads(llamada["function"]["arguments"]) == {"to": "[EMAIL]"}


def test_mask_enmascara_tambien_las_claves_de_los_argumentos():
    """Un mapa lleva el dato en la clave: sin mirarla pasaba en claro."""
    argumentos = json.dumps({"ana@example.com": "admin", "moviles": {"612345678": "Ana"}})
    msgs = [{"role": "assistant", "tool_calls": [_llamada(argumentos)]}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 2
    enviados = json.loads(salida[0]["tool_calls"][0]["function"]["arguments"])
    assert enviados == {"[EMAIL]": "admin", "moviles": {"[TELEFONO]": "Ana"}}
    with pytest.raises(GuardrailBlocked):
        apply_pii(msgs, "block")


def test_mask_telefono_escrito_como_decimal_entero():
    """`612345678.0`: el mismo teléfono tras pasar por pandas."""
    msgs = [{"role": "assistant", "tool_calls": [_llamada('{"tel": 612345678.0, "x": 0.5}')]}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 1
    enviados = json.loads(salida[0]["tool_calls"][0]["function"]["arguments"])
    assert enviados == {"tel": "[TELEFONO]", "x": 0.5}


def test_mask_argumentos_enviados_como_objeto():
    """Hay clientes que no serializan `arguments`: pasaba entero sin mirar."""
    llamada = _llamada("")
    resto = {
        "amount": 1234567890.1234567,
        "uno": 1.0,
        "n": 1,
        "neg": -0.0,
        "id": 10**30,
        "big": float("inf"),  # un 1e400 del cuerpo, tal como lo deja el parser
        "c": "año",
        "lista": [1.5, {"k": None, "b": True}],
    }
    llamada["function"]["arguments"] = {"to": "ana@example.com", "copia": ["612345678"], **resto}
    msgs = [{"role": "assistant", "tool_calls": [llamada]}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 2
    enviados = salida[0]["tool_calls"][0]["function"]["arguments"]
    # Sigue siendo un objeto y lo que no es PII se reenvia igual que sin enmascarar: 1.0 no
    # pasa a 1, ni -0.0 a 0, ni el objeto a un texto con `Infinity` dentro.
    assert isinstance(enviados, dict)
    assert json.dumps(enviados) == json.dumps(
        {"to": "[EMAIL]", "copia": ["[TELEFONO]"], **resto}
    )
    with pytest.raises(GuardrailBlocked):
        apply_pii(msgs, "block")
    # Sin PII no se toca: sigue siendo el objeto que mandó el cliente.
    llamada["function"]["arguments"] = {"ciudad": "Valencia"}
    assert apply_pii(msgs, "mask") == (msgs, 0)


def test_mask_entrada_de_una_herramienta_custom():
    """Las herramientas `custom` llevan su argumento como texto en `custom.input`."""
    llamada = {"id": "call_1", "type": "custom", "custom": {"name": "nota", "input": "DNI 12345678Z"}}
    msgs = [{"role": "assistant", "tool_calls": [llamada]}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 1
    assert salida[0]["tool_calls"][0]["custom"] == {"name": "nota", "input": "DNI [DNI]"}
    with pytest.raises(GuardrailBlocked):
        apply_pii(msgs, "block")


SURROGATE = "\\ud83d"  # medio emoji, escapado: lo que manda un cliente que troceó el texto


@pytest.mark.parametrize(
    ("argumentos", "esperado"),
    [
        # JSON en texto, el caso normal.
        ('{"to":"ana@example.com","text":"' + SURROGATE + '"}', {"to": "[EMAIL]", "text": "\ud83d"}),
        # El surrogate en la misma cadena que la PII.
        ('{"nota":"' + SURROGATE + ' ana@example.com"}', {"nota": "\ud83d [EMAIL]"}),
        # El surrogate en una clave.
        ('{"' + SURROGATE + '":"ana@example.com"}', {"\ud83d": "[EMAIL]"}),
    ],
)
def test_mask_los_argumentos_enmascarados_se_pueden_reenviar_con_un_surrogate_suelto(
    argumentos, esperado
):
    """Al parsear los argumentos, un surrogate suelto escapado queda literal en la cadena.

    Serializados de nuevo sin escaparlo, la petición al backend no se podía codificar en
    UTF-8 (UnicodeEncodeError, un 500); sin PII el mismo mensaje se reenviaba tal cual.
    """
    llamada = _llamada("")
    llamada["function"]["arguments"] = argumentos
    salida, hallazgos = apply_pii([{"role": "assistant", "tool_calls": [llamada]}], "mask")
    assert hallazgos == 1
    enviados = salida[0]["tool_calls"][0]["function"]["arguments"]
    enviados.encode("utf-8")  # lo que hace el cliente HTTP con la petición
    assert json.loads(enviados) == esperado


def test_mask_unos_arguments_objeto_con_un_surrogate_suelto_siguen_siendo_un_objeto():
    """Salían como JSON en texto ya escapado porque el objeto no se podía reenviar.

    Ahora el surrogate lo escapa quien serializa la petición al backend (``request_body``).
    """
    llamada = _llamada("")
    llamada["function"]["arguments"] = {"to": "ana@example.com", "text": "\ud83d"}
    salida, hallazgos = apply_pii([{"role": "assistant", "tool_calls": [llamada]}], "mask")
    assert hallazgos == 1
    enviados = salida[0]["tool_calls"][0]["function"]["arguments"]
    assert enviados == {"to": "[EMAIL]", "text": "\ud83d"}


def test_mask_no_escapa_los_acentos_de_los_argumentos():
    """Los escapes ASCII son solo para lo que UTF-8 no codifica: el resto sigue legible."""
    argumentos = '{"to":"ana@example.com","c":"año","d":"año ana@example.com"}'
    msgs = [{"role": "assistant", "tool_calls": [_llamada(argumentos)]}]
    salida, _ = apply_pii(msgs, "mask")
    enviados = salida[0]["tool_calls"][0]["function"]["arguments"]
    assert enviados == '{"to":"[EMAIL]","c":"año","d":"año [EMAIL]"}'


async def test_el_backend_recibe_la_llamada_enmascarada_con_un_surrogate_suelto(app, client):
    import respx
    from httpx import Response

    from tests.conftest import chat_response

    clave = crear_clave(app, name="agente-surrogate", pii_mode="mask")
    argumentos = '{"to":"ana@example.com","text":"' + SURROGATE + '"}'
    payload = {
        "model": "fast",
        "messages": [
            {"role": "user", "content": "Escribe a Ana"},
            {"role": "assistant", "content": None, "tool_calls": [_llamada(argumentos)]},
            {"role": "tool", "tool_call_id": "call_1", "content": "enviado"},
        ],
    }
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions", json=payload, headers={"Authorization": f"Bearer {clave}"}
        )
    assert r.status_code == 200
    llamada = json.loads(ruta.calls.last.request.content)["messages"][1]["tool_calls"][0]
    assert json.loads(llamada["function"]["arguments"]) == {"to": "[EMAIL]", "text": "\ud83d"}


@pytest.mark.parametrize(
    "argumentos",
    [
        # Numeros: precision, exponentes que no caben en un float, -0, 1E5, 1.0 frente a 1
        # y enteros gigantes.
        '{"to":"ana@example.com","amount":1234567890.123456789,"big":1e400,"neg":-0,'
        '"exp":1E5,"uno":1.0,"n":1,"id":123456789012345678901234567890}',
        # Escapes de las cadenas que no se tocan, con un surrogate suelto entre ellos.
        '{"to":"ana@example.com","a":"a\\u00f1o","b":"x\\/y","c":"\\ud83d","d":"tab\\there"}',
        # Espacios y saltos de linea entre los elementos.
        '{ "to" : "ana@example.com" ,\n\t"lista": [ 1 , 2 ],  "obj": { } }',
        # Claves repetidas y los literales que solo acepta el parser de Python.
        '{"to":"ana@example.com","dup":1,"dup":2,"x":NaN,"y":-Infinity}',
        # La PII en un valor que otra clave igual deja tapado: antes ni se miraba.
        '{"to":"ana@example.com","to":"x"}',
        # La PII en una clave: su valor y las demas claves no cambian.
        '{"ana@example.com" : 1.50, "k\\u00e9y": 1e400}',
    ],
)
def test_mask_solo_cambia_la_pii_y_el_resto_sale_byte_a_byte(argumentos):
    """Enmascarar un correo no puede corromper las demas entradas de la herramienta.

    Parsear los argumentos y volver a serializarlos enteros reescribia lo que no era PII:
    `1234567890.123456789` perdia decimales, `1e400` salia como `Infinity` (que un JSON
    estricto rechaza) y cambiaban los escapes y los espacios. Sin PII pasaban intactos.
    """
    msgs = [{"role": "assistant", "tool_calls": [_llamada(argumentos)]}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 1
    enviados = salida[0]["tool_calls"][0]["function"]["arguments"]
    assert enviados == argumentos.replace('"ana@example.com"', '"[EMAIL]"')


def test_mask_un_numero_con_pii_no_arrastra_a_los_demas():
    argumentos = '{"tel": 612345678, "fijo": 912345678.0, "importe": 1.10, "big": 1e400}'
    msgs = [{"role": "assistant", "tool_calls": [_llamada(argumentos)]}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 2
    enviados = salida[0]["tool_calls"][0]["function"]["arguments"]
    assert enviados == '{"tel": "[TELEFONO]", "fijo": "[TELEFONO]", "importe": 1.10, "big": 1e400}'


async def test_el_backend_recibe_los_argumentos_tal_cual_salvo_la_pii(app, client):
    import respx
    from httpx import Response

    from tests.conftest import chat_response

    clave = crear_clave(app, name="agente-literal", pii_mode="mask")
    argumentos = '{ "to": "ana@example.com", "amount": 1234567890.123456789, "big": 1e400 }'
    payload = {
        "model": "fast",
        "messages": [
            {"role": "user", "content": "Paga a Ana"},
            {"role": "assistant", "content": None, "tool_calls": [_llamada(argumentos)]},
            {"role": "tool", "tool_call_id": "call_1", "content": "hecho"},
        ],
    }
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions", json=payload, headers={"Authorization": f"Bearer {clave}"}
        )
    assert r.status_code == 200
    llamada = json.loads(ruta.calls.last.request.content)["messages"][1]["tool_calls"][0]
    assert llamada["function"]["arguments"] == (
        '{ "to": "[EMAIL]", "amount": 1234567890.123456789, "big": 1e400 }'
    )


@pytest.mark.parametrize(
    ("literal", "es_telefono"),
    [
        # Nueve cifras que empiezan por 6-9.
        ("612345678", True),
        # El mismo numero con decimales a cero: lo que deja pandas en una columna con huecos.
        ("612345678.0", True),
        ("612345678.000", True),
        # Tambien vale exactamente 612345678: la notacion no cambia el numero (asi exporta
        # Excel los numeros largos).
        ("6.12345678e8", True),
        ("612345678e0", True),
        ("6123456780e-1", True),
        # Un importe, no un entero: pasado por float se redondeaba a 612345678.0.
        ("612345678.00000001", False),
        ("612345678.5", False),
        # Con signo es una cantidad: en un numero el guion no es puntuacion, como en un texto.
        ("-612345678", False),
        # Las nueve cifras dentro de un entero mas largo no son un telefono.
        ("123456789012345678901612345678", False),
        # No es JSON valido (cero a la izquierda): se mira como texto, y diez cifras que
        # empiezan por 0 tampoco son un telefono.
        ("0612345678", False),
        # Enteros que no se pueden ni escribir enteros: ni se expanden ni rompen.
        ("1e5000", False),
        ("1e99999999999999999999999", False),
    ],
)
def test_frontera_de_un_numero_que_es_un_telefono(literal, es_telefono):
    """Un numero es un telefono si vale EXACTAMENTE un entero no negativo que lo sea.

    Se decide sobre el literal, sin pasar por float, y `mask` y `block` deciden lo mismo:
    un importe como 612345678.00000001 se enmascaraba y, en block, rechazaba una peticion
    sin datos personales.
    """
    msgs = [{"role": "assistant", "tool_calls": [_llamada('{"x": ' + literal + "}")]}]
    if es_telefono:
        salida, hallazgos = apply_pii(msgs, "mask")
        assert hallazgos == 1
        assert salida[0]["tool_calls"][0]["function"]["arguments"] == '{"x": "[TELEFONO]"}'
        with pytest.raises(GuardrailBlocked):
            apply_pii(msgs, "block")
    else:
        assert apply_pii(msgs, "mask") == (msgs, 0)
        assert apply_pii(msgs, "block") == (msgs, 0)


async def test_block_no_rechaza_un_importe_que_parece_un_telefono(app, client):
    import respx
    from httpx import Response

    from tests.conftest import chat_response

    clave = crear_clave(app, name="agente-importe", pii_mode="block")
    argumentos = '{"amount":612345678.00000001}'
    payload = {
        "model": "fast",
        "messages": [
            {"role": "user", "content": "Paga la factura"},
            {"role": "assistant", "content": None, "tool_calls": [_llamada(argumentos)]},
            {"role": "tool", "tool_call_id": "call_1", "content": "hecho"},
        ],
    }
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions", json=payload, headers={"Authorization": f"Bearer {clave}"}
        )
    assert r.status_code == 200
    llamada = json.loads(ruta.calls.last.request.content)["messages"][1]["tool_calls"][0]
    assert llamada["function"]["arguments"] == argumentos


def test_mask_un_entero_que_python_no_convierte_no_estropea_el_json():
    """Hallazgo de Codex: mas de 4300 cifras y `json.loads` falla, pero el JSON es valido.

    El documento caia al camino de solo texto y `"tel": 612345678` salia como
    `"tel": [TELEFONO]`, sin comillas: unos argumentos validos dejaban de ser JSON.
    """
    enorme = "9" * 4500
    argumentos = '{"id": ' + enorme + ', "tel": 612345678}'
    msgs = [{"role": "assistant", "tool_calls": [_llamada(argumentos)]}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 1
    enviados = salida[0]["tool_calls"][0]["function"]["arguments"]
    assert enviados == '{"id": ' + enorme + ', "tel": "[TELEFONO]"}'


@pytest.mark.parametrize(("abre", "cierra"), [("[", "]"), ('{"k":', "}")])
def test_mask_un_json_mas_anidado_que_el_limite_de_recursion_sigue_siendo_json(abre, cierra):
    """El otro limite del parser: con 20 000 niveles `json.loads` da RecursionError."""
    niveles = 20_000
    dentro = '{"tel": 612345678, "to": "ana@example.com", "n": 1.50}'
    argumentos = abre * niveles + dentro + cierra * niveles
    msgs = [{"role": "assistant", "tool_calls": [_llamada(argumentos)]}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 2
    enviados = salida[0]["tool_calls"][0]["function"]["arguments"]
    assert enviados == (
        abre * niveles + '{"tel": "[TELEFONO]", "to": "[EMAIL]", "n": 1.50}' + cierra * niveles
    )


# Tokens para generar documentos JSON: (como entra, como debe salir).
_SIN_PII = [
    '""', '"hola"', '"año"', '"a\\u00f1o"', '"x\\/y"', '"tab\\there"', '"comillas \\" y \\\\"',
    '"😀"', '"\\ud83d\\ude00"', '"\\ud83d"', '"{no es json"', '"612345678901"',
    "0", "-0", "1.0", "1E5", "1e400", "1e999999999", "1e99999999999999999999999",
    "-612345678", "612345678.00000001", "1234567890.123456789", "9" * 30, "9" * 5000,
    "true", "false", "null", "NaN", "Infinity", "-Infinity",
]  # fmt: skip
_CON_PII = [
    ('"ana@example.com"', '"[EMAIL]"'),
    ('"ana\\u0040example.com"', '"[EMAIL]"'),
    ('"llama al 612 345 678"', '"llama al [TELEFONO]"'),
    ('"a\\u00f1o 12345678Z"', '"año [DNI]"'),
    ('"😀 ana@example.com"', '"😀 [EMAIL]"'),
    ('"\\ud83d ana@example.com"', '"\\ud83d [EMAIL]"'),
    ("612345678", '"[TELEFONO]"'),
    ("912345678.0", '"[TELEFONO]"'),
    ("6.12345678e8", '"[TELEFONO]"'),
]
_CLAVES = [('"a"', '"a"'), ('"a"', '"a"'), ('"clave \\u00f1"', '"clave \\u00f1"'), _CON_PII[0]]


def _json_generado(rng, nivel=0):
    """Un JSON valido cualquiera: (entrada, salida esperada, tokens con PII)."""
    espacio = rng.choice(["", "", " ", "\n\t", "  "])
    tirada = rng.random()
    if nivel > 3 or tirada < 0.45:
        if rng.random() < 0.3:
            entra, sale = rng.choice(_CON_PII)
            return espacio + entra + espacio, espacio + sale + espacio, 1
        token = rng.choice(_SIN_PII)
        return espacio + token + espacio, espacio + token + espacio, 0
    hijos = [_json_generado(rng, nivel + 1) for _ in range(rng.randint(0, 4))]
    con_pii = sum(h[2] for h in hijos)
    if tirada < 0.7:
        return (
            espacio + "[" + ",".join(h[0] for h in hijos) + "]",
            espacio + "[" + ",".join(h[1] for h in hijos) + "]",
            con_pii,
        )
    claves = [rng.choice(_CLAVES) for _ in hijos]  # con repetidas
    con_pii += sum(clave is _CON_PII[0] for clave in claves)
    return (
        espacio + "{" + ",".join(c[0] + ":" + h[0] for c, h in zip(claves, hijos, strict=True)) + "}",
        espacio + "{" + ",".join(c[1] + ":" + h[1] for c, h in zip(claves, hijos, strict=True)) + "}",
        con_pii,
    )


def test_propiedad_un_json_valido_sale_valido_y_solo_cambian_los_tokens_con_pii():
    """La propiedad de fondo, sobre documentos generados (semilla fija, sin red ni reloj).

    Si los argumentos son JSON valido, lo enmascarado es JSON valido con la misma
    estructura, y es el mismo texto salvo los tokens con PII. Vale tambien para lo que el
    parser de Python no puede: enteros de 5000 cifras, exponentes enormes y anidamiento por
    encima del limite de recursion. `mask` y `block` clasifican igual.
    """
    import random

    rng = random.Random(20261130)
    for i in range(400):
        entrada, esperada, con_pii = _json_generado(rng)
        if i % 40 == 0:  # de vez en cuando, mas hondo de lo que `json.loads` recorre
            niveles = rng.choice([500, 12_000])
            entrada = "[" * niveles + entrada + "]" * niveles
            esperada = "[" * niveles + esperada + "]" * niveles
        if i % 50 == 1:  # y una cadena larga
            entrada = '["' + "x" * 200_000 + '",' + entrada + "]"
            esperada = '["' + "x" * 200_000 + '",' + esperada + "]"
        msgs = [{"role": "assistant", "tool_calls": [_llamada(entrada)]}]
        salida, hallazgos = apply_pii(msgs, "mask")
        enviados = salida[0]["tool_calls"][0]["function"]["arguments"]
        assert enviados == esperada, entrada[:300]
        assert hallazgos == con_pii, entrada[:300]
        enviados.encode("utf-8")
        if "[" * 5000 not in enviados:  # el parser de Python como juez, donde llega
            json.loads(enviados, parse_int=str, parse_float=str, parse_constant=str)
        if con_pii:
            with pytest.raises(GuardrailBlocked):
                apply_pii(msgs, "block")
        else:
            assert apply_pii(msgs, "block") == (msgs, 0)


@pytest.mark.parametrize(
    "argumentos",
    [
        '{"tel": 612345678,}',  # coma de mas
        "[612345678,]",
        '{"tel" 612345678}',  # falta el :
        '{"tel":: 612345678}',
        "{tel: 612345678}",  # clave sin comillas
        "[1 612345678]",  # falta la coma
        '{"a": 1} 612345678',  # algo detras del documento
        "612345678]",  # cierre sin abrir
        '{"tel": 612345678',  # sin cerrar: argumentos a medias
        '["a": 612345678]',  # : dentro de una lista
        '{"a", 612345678}',  # , donde va el :
        '{"a": 1, [612345678]}',  # un valor donde va una clave
        "{'tel': 612345678}",  # comillas simples
        '{"tel": 612345678} // nota',
        '{"a": "\\x", "tel": 612345678}',  # escape que JSON no tiene
    ],
)
def test_solo_lo_que_no_es_json_se_enmascara_como_texto(argumentos):
    """El camino de solo texto (sin comillas en el marcador) es para el JSON mal formado.

    Lo decide la gramatica, no un limite del parser: ver los tests de arriba.
    """
    msgs = [{"role": "assistant", "tool_calls": [_llamada(argumentos)]}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 1
    enviados = salida[0]["tool_calls"][0]["function"]["arguments"]
    assert enviados == argumentos.replace("612345678", "[TELEFONO]")
    with pytest.raises(GuardrailBlocked):
        apply_pii(msgs, "block")


@pytest.mark.parametrize("relleno", ["x", "ñ", "ab\\n"])
def test_una_cadena_de_millones_de_caracteres_no_dispara_la_memoria(relleno):
    """Las cadenas las recorre `scanstring`, en memoria lineal, no una expresion regular.

    Con la alternancia repetida de `re`, el motor guardaba estado de retroceso por
    caracter: una sola cadena de 4 millones de caracteres (cabe de sobra en una peticion)
    reservaba mas de 500 MiB y paraba el bucle de eventos. El tope es holgado (la
    entrada son 4 MiB) y no depende del reloj.
    """
    import tracemalloc

    argumentos = '{"nota": "' + relleno * (4_000_000 // len(relleno)) + '", "to": "ana@example.com"}'
    msgs = [{"role": "assistant", "tool_calls": [_llamada(argumentos)]}]
    tracemalloc.start()
    try:
        salida, hallazgos = apply_pii(msgs, "mask")
        pico = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert hallazgos == 1
    enviados = salida[0]["tool_calls"][0]["function"]["arguments"]
    assert enviados == argumentos.replace('"ana@example.com"', '"[EMAIL]"')
    assert pico < 64 * 2**20, f"{pico / 2**20:.0f} MiB"
