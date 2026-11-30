"""Detección y enmascarado de PII con expresiones regulares.

Cobertura: emails, teléfonos españoles, DNI/NIE (con validación de la letra de
control módulo 23 para reducir falsos positivos) e IBAN español (con checksum
mod-97). Modos por API key: off (no hacer nada) | mask (sustituir por
marcadores) | block (rechazar).

Se procesa tanto el contenido `str` como el multimodal (lista de partes): las
partes de texto se enmascaran y el resto (imágenes, etc.) pasa intacto. También
los argumentos de las llamadas a herramientas de los mensajes del asistente
(`tool_calls[].function.arguments` y el antiguo `function_call.arguments`), que
viajan al backend igual que el contenido.

El orden de aplicación importa: IBAN → email → DNI/NIE → teléfono, para que las
secuencias de dígitos de un IBAN ya enmascarado no disparen la regla de
teléfono.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from inferagate.guardrails import GuardrailBlocked
from inferagate.telemetry.metrics import GUARDRAIL_EVENTS

LETRAS_NIF = "TRWAGMYFPDXBNJZSQVHLCKE"

# Email: parte local + @ + dominio + TLD. No se usa con `sub` directamente, sino
# con `_enmascarar_emails`, que da el mismo resultado en tiempo lineal.
_LOCAL_EMAIL = "A-Za-z0-9._%+-"
_CUERPO_EMAIL = rf"[{_LOCAL_EMAIL}]+@[A-Za-z0-9.-]+\.[A-Za-z]{{2,}}"
RE_EMAIL = re.compile(_CUERPO_EMAIL)
# La misma expresión, pero solo donde empieza una racha de caracteres de parte
# local: el lookbehind descarta las posiciones interiores sin recorrerlas.
_RE_EMAIL_INICIO = re.compile(rf"(?<![{_LOCAL_EMAIL}]){_CUERPO_EMAIL}")
# IBAN español: ES + 2 dígitos de control + 20 dígitos, con separadores
# espacio/guion en cualquier agrupación; la validez la decide el mod-97.
RE_IBAN = re.compile(r"\bES\d{2}(?:[ -]{0,2}\d){20}\b")
# DNI: 8 dígitos + letra de control. NIE: X/Y/Z + 7 dígitos + letra.
# Separadores tolerantes ("12345678  Z", "12345678 - Z"); el módulo 23 filtra.
RE_DNI = re.compile(r"(?<![A-Za-z0-9])(\d{8})[ -]{0,3}([A-HJ-NP-TV-Za-hj-np-tv-z])(?![A-Za-z0-9])")
RE_NIE = re.compile(
    r"(?<![A-Za-z0-9])([XYZxyz])[ -]{0,3}(\d{7})[ -]{0,3}([A-Za-z])(?![A-Za-z0-9])"
)
# Teléfono ES: opcional +34/0034, 9 dígitos empezando por 6/7/8/9,
# con separadores espacio/punto/guion opcionales.
# Exactamente 9 dígitos (primer dígito 6-9), cada uno con separador opcional:
# cubre 612345678, 612 34 56 78, 612-345-678, +34 912 345 678, etc.
RE_TELEFONO = re.compile(r"(?<![\d\w])(?:(?:\+34|0034)[ .-]?)?[6789](?:[ .-]?\d){8}(?![\d\w])")


def letra_nif(numero: int) -> str:
    """Letra de control oficial (módulo 23) para DNI/NIE."""
    return LETRAS_NIF[numero % 23]


def dni_valido(numero: str, letra: str) -> bool:
    return letra_nif(int(numero)) == letra.upper()


def nie_valido(prefijo: str, numero: str, letra: str) -> bool:
    equivalencia = {"X": "0", "Y": "1", "Z": "2"}
    completo = equivalencia[prefijo.upper()] + numero
    return letra_nif(int(completo)) == letra.upper()


def iban_valido(iban: str) -> bool:
    """Checksum mod-97 (ISO 13616) sobre el IBAN sin separadores."""
    limpio = re.sub(r"[ -]", "", iban).upper()
    reordenado = limpio[4:] + limpio[:4]
    digitos = "".join(str(int(c, 36)) for c in reordenado)  # letras → 10..35
    return int(digitos) % 97 == 1


@dataclass
class PIIResult:
    """Resultado del análisis: texto enmascarado y conteo por categoría."""

    text: str
    findings: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.findings.values())


def _contar(resultado: PIIResult, categoria: str, n: int) -> None:
    if n:
        resultado.findings[categoria] = resultado.findings.get(categoria, 0) + n


def _enmascarar_emails(texto: str) -> tuple[str, int]:
    """Lo mismo que ``RE_EMAIL.subn("[EMAIL]", texto)``, en tiempo lineal.

    ``RE_EMAIL.subn`` es cuadrático en una racha larga de caracteres de parte
    local sin «@» (un bloque de letras o dígitos, un hash, una secuencia de
    ADN...): `re` prueba la expresión desde cada posición de la racha y en cada
    una recorre lo que queda de ella. 40 000 letras tardaban ~3 s y 400 000,
    varios minutos, y los guardarraíles corren en el bucle de eventos: una sola
    petición dentro de IG_MAX_REQUEST_BYTES congelaba el gateway entero.

    Una coincidencia que empieza dentro de una racha también empezaría una
    posición antes (la parte local admite ese carácter), así que la primera
    coincidencia a partir de ``pos`` empieza en ``pos`` o en el inicio de una
    racha. Se prueba ``pos`` anclado (cubre un email pegado al anterior) y, si
    no casa, la búsqueda con lookbehind, que salta las posiciones interiores.
    """
    partes: list[str] = []
    pos = total = 0
    while True:
        m = RE_EMAIL.match(texto, pos) or _RE_EMAIL_INICIO.search(texto, pos)
        if m is None:
            break
        partes.append(texto[pos : m.start()])
        partes.append("[EMAIL]")
        pos = m.end()
        total += 1
    if not total:
        return texto, 0
    partes.append(texto[pos:])
    return "".join(partes), total


def mask_text(texto: str) -> PIIResult:
    """Enmascara toda la PII detectada y devuelve los hallazgos por categoría."""
    resultado = PIIResult(text=texto)

    def _sub_iban(m: re.Match) -> str:
        if iban_valido(m.group(0)):
            _contar(resultado, "iban", 1)
            return "[IBAN]"
        return m.group(0)

    resultado.text = RE_IBAN.sub(_sub_iban, resultado.text)

    resultado.text, n = _enmascarar_emails(resultado.text)
    _contar(resultado, "email", n)

    def _sub_nie(m: re.Match) -> str:
        if nie_valido(m.group(1), m.group(2), m.group(3)):
            _contar(resultado, "nie", 1)
            return "[NIE]"
        return m.group(0)

    resultado.text = RE_NIE.sub(_sub_nie, resultado.text)

    def _sub_dni(m: re.Match) -> str:
        if dni_valido(m.group(1), m.group(2)):
            _contar(resultado, "dni", 1)
            return "[DNI]"
        return m.group(0)

    resultado.text = RE_DNI.sub(_sub_dni, resultado.text)

    resultado.text, n = RE_TELEFONO.subn("[TELEFONO]", resultado.text)
    _contar(resultado, "telefono", n)

    return resultado


def _mask_content(contenido: Any) -> tuple[Any, int]:
    """Enmascara contenido textual: str directo o partes de texto multimodales.

    Las partes que no son texto (imágenes, audio…) pasan intactas.
    """
    if isinstance(contenido, str):
        res = mask_text(contenido)
        return (res.text if res.total else contenido), res.total
    if isinstance(contenido, list):
        total = 0
        partes: list[Any] = []
        for parte in contenido:
            if isinstance(parte, str):
                res = mask_text(parte)
                total += res.total
                partes.append(res.text if res.total else parte)
            elif isinstance(parte, dict) and isinstance(parte.get("text"), str):
                res = mask_text(parte["text"])
                total += res.total
                partes.append({**parte, "text": res.text} if res.total else parte)
            else:
                partes.append(parte)
        return (partes if total else contenido), total
    return contenido, 0


# Un token JSON con los espacios que lleva delante: la comilla que abre una
# cadena (1), un número (2), un literal (3) o estructura (4). Es la gramática de
# ``json.loads`` (con NaN e Infinity, que también escribe ``json.dumps``), pero
# aquí nada se convierte ni se recorre en profundidad: ningún límite del parser
# decide si es JSON.
#
# La expresión solo reconoce lo corto y acotado. El cuerpo de las cadenas lo
# recorre el escáner de ``json`` (``raw_decode`` desde la comilla: el mismo
# ``scanstring`` en C de ``json.loads``, lineal en tiempo y memoria): con una
# alternativa repetida por carácter, ``re`` guarda estado de retroceso por cada
# uno, y una sola cadena de 4 millones de caracteres reservaba más de 500 MiB.
_RE_TOKEN_JSON = re.compile(
    r"[ \t\n\r]*(?:"
    r'(")'
    r"|(-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"|(true|false|null|NaN|-?Infinity)"
    r"|([\[\]{}:,])"
    r")"
)
_RE_ESPACIOS_JSON = re.compile(r"[ \t\n\r]*")
_CADENA_JSON = json.JSONDecoder().raw_decode  # sobre una comilla: (cadena, dónde acaba)
_ABRE_OBJETO, _ABRE_LISTA = ord("{"), ord("[")


# Un entero con más cifras no es un dato personal (un IBAN tiene 24 caracteres) y
# no se escribe entero: ``1e999999999`` reservaría gigas.
_MAX_CIFRAS_ENTERO = 40


def _cifras_si_entero(token: str) -> str | None:
    """Las cifras de un número JSON si vale exactamente un entero no negativo.

    Se decide sobre el literal, con aritmética decimal exacta: pasado por float,
    ``612345678.00000001`` se redondeaba a ``612345678.0`` y un importe se tomaba
    por un teléfono (enmascarado en mask; en block, una petición rechazada sin
    llevar datos personales).

    ``612345678``, ``612345678.0`` (lo que deja pandas), ``6.12345678e8`` y
    ``612345678e0`` valen lo mismo: la notación no cambia el número. Con
    decimales distintos de cero no es un entero, y con signo es una cantidad: en
    un número el guion no es puntuación, como sí puede serlo en un texto.
    """
    try:
        exacto = Decimal(token)
    except InvalidOperation:  # un exponente que Decimal no representa
        return None
    if exacto.is_signed() or exacto.adjusted() >= _MAX_CIFRAS_ENTERO:
        return None
    if exacto != exacto.to_integral_value():
        return None
    return str(int(exacto))


def _codificable(texto: str) -> bool:
    """False si lleva algo que UTF-8 no codifica: un surrogate suelto."""
    if texto.isascii():
        return True
    try:
        texto.encode()
    except UnicodeEncodeError:
        return False
    return True


def _json_texto(valor: Any) -> str:
    """JSON en texto: legible (sin escapar lo que no es ASCII) siempre que se pueda reenviar.

    Un surrogate suelto escapado en el original (``"\\ud83d"``, medio emoji de un
    texto troceado) queda literal al parsear y UTF-8 no lo codifica: la petición
    al backend fallaba con UnicodeEncodeError, un 500. Solo entonces se serializa
    con escapes ASCII, que lo dejan como llegó (lo mismo que hace
    ``_RespuestaBackend`` con las respuestas).
    """
    texto = json.dumps(valor, ensure_ascii=False)
    return texto if _codificable(texto) else json.dumps(valor)


def _mask_tokens(texto: str) -> tuple[str, int] | None:
    """Enmascara un JSON en su sitio: solo cambia las cadenas y números con PII.

    Devuelve None si el texto no es JSON. Lo decide este mismo recorrido, token a
    token y con una pila propia, no ``json.loads``: un entero de más de 4300
    cifras o un anidamiento por encima del límite de recursión son JSON válido
    que el parser de Python rechaza, y esos documentos caían al enmascarado de
    solo texto, que deja ``{"tel": [TELEFONO]}``, JSON inválido.

    Tampoco se vuelve a serializar el documento: eso reescribía lo que no era
    PII (``1234567890.123456789`` perdía decimales, ``1e400`` salía como
    ``Infinity``, cambiaban escapes y espacios). El resto del texto sale byte a
    byte como entró, claves repetidas incluidas.

    - Una cadena con PII, sea valor o clave (en un mapa como
      ``{"ana@example.com": "admin"}`` el dato va en la clave), se decodifica, se
      enmascara y se vuelve a escribir entera.
    - Un número que es PII (un teléfono sin comillas; ver ``_cifras_si_entero``)
      pasa a ser su marcador como cadena.
    - Una cadena que no se puede codificar (un surrogate suelto que llegó ya
      decodificado) se reescribe con su escape, para que lo enmascarado se pueda
      reenviar.
    """
    partes: list[str] = []
    copiado = pos = total = 0
    pila = bytearray()  # contenedores abiertos: un byte por nivel, por hondo que sea
    # Qué puede venir: v valor · V valor o ] · k clave · K clave o } · : · , (o cierre) · $ fin
    espera = "v"
    while (m := _RE_TOKEN_JSON.match(texto, pos)) is not None:
        pos = m.end()
        comilla, numero, literal, signo = m.groups()
        if signo is None:
            if comilla is not None and espera in "kK":
                espera = ":"
            elif espera in "vV":
                espera = "," if pila else "$"
            else:
                return None
            valor: str | None
            if comilla is not None:
                inicio = pos - 1
                try:
                    valor, pos = _CADENA_JSON(texto, inicio)
                except json.JSONDecodeError:  # sin cerrar, un escape que no existe...
                    return None
            elif numero is not None:
                inicio = pos - len(numero)
                valor = _cifras_si_entero(numero)
            else:  # true, false, null...
                continue
            if valor is None:
                continue
            res = mask_text(valor)
            # Sin PII el token no se toca, salvo que lleve un surrogate suelto literal,
            # que no se podría reenviar (si venía escapado, escapado se queda).
            if res.total or not (_codificable(valor) or _codificable(texto[inicio:pos])):
                total += res.total
                partes += (texto[copiado:inicio], _json_texto(res.text))
                copiado = pos
        elif signo in "{[":
            if espera not in "vV":
                return None
            pila.append(ord(signo))
            espera = "K" if signo == "{" else "V"
        elif signo in "}]":
            abre, vacio = (_ABRE_OBJETO, "K") if signo == "}" else (_ABRE_LISTA, "V")
            if not pila or pila[-1] != abre or espera not in (",", vacio):
                return None
            pila.pop()
            espera = "," if pila else "$"
        elif signo == ":":
            if espera != ":":
                return None
            espera = "v"
        else:  # una coma: solo tras un valor, y entonces la pila no está vacía
            if espera != ",":
                return None
            espera = "k" if pila[-1] == _ABRE_OBJETO else "v"
    if espera != "$" or _RE_ESPACIOS_JSON.fullmatch(texto, pos) is None:
        return None
    if not partes:
        return texto, 0
    partes.append(texto[copiado:])
    return "".join(partes), total


def _mask_arguments(argumentos: str) -> tuple[str, int]:
    """Argumentos de una llamada a herramienta (JSON en texto) sin PII.

    Solo si no son JSON (argumentos parciales, un modelo que no lo respeta) se
    enmascaran como texto.
    """
    resultado = _mask_tokens(argumentos)
    if resultado is None:
        res = mask_text(argumentos)
        return (res.text if res.total else argumentos), res.total
    return resultado


def _mask_function(funcion: Any) -> tuple[Any, int]:
    """``{"name": ..., "arguments": "<json>"}`` con los argumentos enmascarados.

    Hay clientes que mandan ``arguments`` como objeto en vez de como JSON en
    texto y backends que lo aceptan: se mira igual y sigue siendo un objeto, con
    lo que no es PII tal como se habría reenviado sin enmascarar. Solo si lleva
    un surrogate suelto, que como objeto no se puede reenviar, sale como el JSON
    en texto ya escapado. Sus números ya pasaron por float al parsear el cuerpo:
    aquí ``612345678.00000001`` llega como ``612345678.0``.
    """
    if not isinstance(funcion, dict):
        return funcion, 0
    argumentos = funcion.get("arguments")
    if isinstance(argumentos, dict | list):
        crudo = json.dumps(argumentos, ensure_ascii=False)
        texto, total = _mask_arguments(crudo)
        if total:
            argumentos = json.loads(texto) if _codificable(crudo) else texto
    elif isinstance(argumentos, str):
        argumentos, total = _mask_arguments(argumentos)
    else:
        return funcion, 0
    return ({**funcion, "arguments": argumentos} if total else funcion), total


def _mask_tool_calls(llamadas: Any) -> tuple[Any, int]:
    """``tool_calls`` de un mensaje del asistente con los argumentos enmascarados."""
    if not isinstance(llamadas, list):
        return llamadas, 0
    total = 0
    salida: list[Any] = []
    for llamada in llamadas:
        if isinstance(llamada, dict):
            funcion, n = _mask_function(llamada.get("function"))
            if n:
                llamada = {**llamada, "function": funcion}
                total += n
            # Herramientas `custom`: su argumento es texto libre en `custom.input`.
            custom = llamada.get("custom")
            if isinstance(custom, dict):
                entrada, n = _mask_content(custom.get("input"))
                if n:
                    llamada = {**llamada, "custom": {**custom, "input": entrada}}
                    total += n
        salida.append(llamada)
    return (salida if total else llamadas), total


def apply_pii(messages: list[dict[str, Any]], mode: str) -> tuple[list[dict[str, Any]], int]:
    """Aplica la política PII a los mensajes entrantes.

    - off   → sin cambios.
    - mask  → contenido enmascarado antes de llegar al backend.
    - block → GuardrailBlocked si hay cualquier hallazgo.

    Devuelve (mensajes resultantes, nº de hallazgos).
    """
    if mode == "off":
        return messages, 0

    total = 0
    salida: list[dict[str, Any]] = []
    for msg in messages:
        contenido, hallazgos = _mask_content(msg.get("content"))
        if hallazgos:
            msg = {**msg, "content": contenido}
        # Los argumentos de las llamadas a herramientas también llegan al
        # backend: sin mirarlos, el email o el teléfono de un
        # `send_email(to=...)` del historial pasaban en claro en modo mask y
        # no disparaban el bloqueo en modo block.
        llamadas, en_llamadas = _mask_tool_calls(msg.get("tool_calls"))
        if en_llamadas:
            msg = {**msg, "tool_calls": llamadas}
        funcion, en_funcion = _mask_function(msg.get("function_call"))
        if en_funcion:
            msg = {**msg, "function_call": funcion}
        total += hallazgos + en_llamadas + en_funcion
        salida.append(msg)

    if total == 0:
        return messages, 0

    if mode == "block":
        GUARDRAIL_EVENTS.labels(guardrail="pii", action="block").inc()
        raise GuardrailBlocked(
            "pii", f"la petición contiene {total} dato(s) personales y la clave exige bloqueo"
        )

    GUARDRAIL_EVENTS.labels(guardrail="pii", action="mask").inc()
    return salida, total


# TODO(jairo): moderación de contenido con Llama-Guard-3-1B (CPU, grupo `guard`,
# import lazy de transformers/torch) como tercera capa tras PII e injection.
