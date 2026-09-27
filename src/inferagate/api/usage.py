"""Registro de uso por petición: métricas Prometheus, liquidación de la reserva
de presupuesto y fila en la tabla usage (en threadpool, sin bloquear el loop)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from anyio import to_thread

from inferagate.api.image_size import (
    MAX_TOKENS_IMAGEN_HIGH,
    data_uri_dimensions,
    image_tokens_high,
)
from inferagate.auth.budget import BudgetLedger, Reservation
from inferagate.auth.middleware import AuthContext
from inferagate.db import Usage
from inferagate.telemetry import metrics

# Ninguna petición real se acerca a mil millones de tokens: por encima, el
# valor se trata como basura del backend (y no desborda coste ni métricas).
MAX_TOKENS_REPORTADOS = 1_000_000_000


def reported_tokens(uso: Any, campo: str) -> int | None:
    """Tokens que el backend dice haber usado, o None si no los reporta bien.

    ``usage`` ausente, ``null`` o con valores no numéricos (``true`` incluido),
    negativos, no enteros (``0.9`` se truncaba a 0 y dejaba la petición
    gratis; ``7.0`` sí vale), no finitos (``1e400`` se parsea como ``inf`` y
    ``int(inf)`` lanza OverflowError) o absurdamente grandes cuenta como «no
    reportado»: quien
    llama estima en ese caso. Facturar 0 dejaba gratis (y fuera del
    presupuesto) cualquier backend que omitiera usage, y un ``int(None)``
    reventaba la respuesta tras haber consumido el backend.
    """
    if not isinstance(uso, dict):
        return None
    valor = uso.get(campo)
    if isinstance(valor, bool) or not isinstance(valor, int | float):
        return None
    # Solo los float pasan por isfinite/is_integer: math.isfinite de un entero
    # enorme (400 dígitos, válido en JSON) lanza OverflowError al convertirlo
    # a float. La comparación de rango funciona con enteros de cualquier tamaño.
    if isinstance(valor, float) and (not math.isfinite(valor) or not valor.is_integer()):
        return None
    if not 0 <= valor <= MAX_TOKENS_REPORTADOS:
        return None
    return int(valor)



def _anular_no_finitos(valor: Any) -> Any:
    """Copia de ``valor`` con los float no finitos anulados, a cualquier nivel.

    Los enteros (aunque tengan cientos de dígitos) se dejan tal cual: nunca se
    convierten a float y JSON los serializa sin problema."""
    if isinstance(valor, float) and not math.isfinite(valor):
        return None
    if isinstance(valor, dict):
        return {clave: _anular_no_finitos(v) for clave, v in valor.items()}
    if isinstance(valor, list):
        return [_anular_no_finitos(v) for v in valor]
    return valor


def sanitize_usage(data: Any) -> Any:
    """Anula (``None``) los números no finitos de ``usage`` en una respuesta,
    también en sus detalles anidados (``prompt_tokens_details``...).

    ``1e400`` llega como ``inf`` al parsear; reenviarlo tal cual hace fallar
    la serialización JSON estricta de la respuesta (500 tras consumir el
    backend) y ensuciaría la caché. Sin valor, el cliente ve «no reportado»
    y la facturación estima, igual que :func:`reported_tokens`.
    """
    if isinstance(data, dict) and isinstance(data.get("usage"), dict | list):
        data["usage"] = _anular_no_finitos(data["usage"])
    return data


def _texto(valor: Any) -> str:
    """Texto facturable de un campo: tal cual si es str, JSON si es estructura."""
    if valor is None:
        return ""
    if isinstance(valor, str):
        return valor
    return json.dumps(valor, ensure_ascii=False)


# Campos de primer nivel que el backend inyecta en el prompt (definiciones de
# herramientas con sus JSON Schema, formato de respuesta forzado...).
_CAMPOS_PROMPT = ("tools", "functions", "tool_choice", "function_call", "response_format")


# Partes no textuales del prompt: nunca se tokeniza su base64 (una imagen en
# data: URI de 1 MB daba cientos de miles de tokens).
# Imágenes, regla de OpenAI: `detail: low` = 85 tokens. En high/auto se reduce
# a 2048×2048, luego (si sigue siendo mayor) el lado corto a 768 px, y cada
# tesela de 512 px cuesta 170 (+85). Una data: URI PNG/GIF/WebP/JPEG se mide
# leyendo solo su cabecera (image_size.py); si no hay dimensiones (URL,
# file_id, formato desconocido) se usa IG_BUDGET_ESTIMATE_IMAGE_TOKENS, cuyo
# valor por defecto es el máximo demostrado de esa misma regla (8 teselas,
# 1445): ninguna imagen, sea cual sea su proporción, cuesta más.
TOKENS_IMAGEN_LOW = 85
TOKENS_IMAGEN_REF = MAX_TOKENS_IMAGEN_HIGH
# Ficheros (`file`): heurística de cota superior, no una medida. Los bytes de
# transporte no acotan los tokens (un PDF comprimido o con imágenes extrae
# mucho más texto del que ocupa), así que todo fichero cuenta al menos
# IG_BUDGET_ESTIMATE_FILE_REF_TOKENS (8000 por defecto; súbelo si se envían
# documentos grandes). Con `file_data` en línea cuenta además
# max(esa cota, bytes decodificados / 4); con solo `file_id` (tamaño
# desconocido), la cota.
FICHERO_BYTES_POR_TOKEN = 4
TOKENS_FICHERO_REF = 8000
# Audio (`input_audio`, `audio.data` de salida o del historial): los bytes de
# transporte tampoco acotan los tokens (un audio a bajo bitrate dura mucho más
# de lo que ocupa), así que cuenta max(cota por bytes, esta cota), también
# heurística y configurable (IG_BUDGET_ESTIMATE_AUDIO_TOKENS; súbela si se
# envían audios largos).
TOKENS_AUDIO_REF = 8000


@dataclass(frozen=True)
class Cotas:
    """Cotas conservadoras configurables para contenido de tamaño desconocido."""

    fichero: int = TOKENS_FICHERO_REF
    audio: int = TOKENS_AUDIO_REF
    imagen: int = TOKENS_IMAGEN_REF


COTAS_POR_DEFECTO = Cotas()
# Audio/binarios: cota conservadora de ~200 bytes por token (≈20 tokens/s a
# 32 kbps; con PCM sobreestima, nunca factura 0).
AUDIO_BYTES_POR_TOKEN = 200


def _tokens_por_bytes(caracteres_base64: int) -> int:
    """Cota por bytes de una carga base64 de ``caracteres_base64`` caracteres."""
    return max(1, -(-(caracteres_base64 * 3 // 4) // AUDIO_BYTES_POR_TOKEN))


def _base64_de(valor: str) -> str:
    """Carga base64 de un data: URI (o el valor tal cual si no lo es)."""
    return valor.split(",", 1)[1] if valor.startswith("data:") and "," in valor else valor


def _tokens_audio(caracteres_base64: int, cota: int) -> int:
    """Audio en base64: nunca por debajo de la cota (bitrate desconocido)."""
    return max(cota, _tokens_por_bytes(caracteres_base64))


def _parte_fichero(parte: dict[str, Any], tokens_ref: int) -> int:
    """`file` (datos en `file`) o `input_file` (datos en la propia parte)."""
    fichero = parte.get("file")
    if not isinstance(fichero, dict):
        fichero = parte
    datos = fichero.get("file_data")
    if isinstance(datos, str) and datos:
        bytes_ = len(_base64_de(datos)) * 3 // 4
        return max(tokens_ref, -(-bytes_ // FICHERO_BYTES_POR_TOKEN))
    # Referencia opaca (file_id, file_url...): tamaño desconocido → la cota.
    return tokens_ref


def _parte_imagen(parte: dict[str, Any], tipo: str, cota: int) -> int:
    """Imagen: 85 en `detail: low`; en high/auto, por teselas si una data: URI
    deja leer sus dimensiones, y si no (URL, file_id...) la cota configurable."""
    imagen = parte.get(tipo)
    fuente = imagen if isinstance(imagen, dict) else parte
    if fuente.get("detail") == "low":
        return TOKENS_IMAGEN_LOW
    url = fuente.get("url", fuente.get("image_url"))
    if isinstance(imagen, str):
        url = imagen
    dimensiones = data_uri_dimensions(url) if isinstance(url, str) else None
    return image_tokens_high(*dimensiones) if dimensiones else cota


def _parte_no_textual(parte: dict[str, Any], cotas: Cotas) -> int:
    """Tokens fijos/por bytes de una parte de contenido que no es texto."""
    tipo = parte.get("type")
    if tipo in _TIPOS_FICHERO:
        return _parte_fichero(parte, cotas.fichero)
    if tipo in _TIPOS_IMAGEN:
        return _parte_imagen(parte, tipo, cotas.imagen)
    if tipo == "input_audio":
        audio = parte.get("input_audio")
        datos = audio.get("data") if isinstance(audio, dict) else None
        return _tokens_audio(len(datos) if isinstance(datos, str) else 0, cotas.audio)
    # Otros tipos: por bytes de su carga serializada.
    carga = parte.get(tipo) if isinstance(tipo, str) else None
    return _tokens_por_bytes(len(_texto(parte if carga is None else carga)))


# Partes de contenido con carga binaria (estimación fija o por bytes) y campos
# de texto de las demás partes (text, refusal, ...), que se tokenizan.
_TIPOS_FICHERO = frozenset({"file", "input_file"})
_TIPOS_IMAGEN = frozenset({"image_url", "image_file", "input_image"})
_TIPOS_BINARIOS = _TIPOS_FICHERO | _TIPOS_IMAGEN | {"input_audio"}
_CAMPOS_TEXTO_PARTE = ("text", "refusal", "transcript")


def _contenido(valor: Any, cotas: Cotas) -> tuple[str, int]:
    """(texto a tokenizar, tokens fijos) de un ``content`` str o lista de partes."""
    if not isinstance(valor, list):
        return _texto(valor), 0
    textos: list[str] = []
    fijos = 0
    for parte in valor:
        if isinstance(parte, str):
            textos.append(parte)
        elif isinstance(parte, dict) and parte.get("type") in _TIPOS_BINARIOS:
            fijos += _parte_no_textual(parte, cotas)
        elif isinstance(parte, dict):
            # `text`, `refusal` u otras partes con texto: se tokeniza; solo
            # lo que no trae texto alguno va a la estimación por bytes.
            con_texto = [
                parte[campo]
                for campo in _CAMPOS_TEXTO_PARTE
                if isinstance(parte.get(campo), str) and parte[campo]
            ]
            if con_texto or parte.get("type") == "text":
                textos.extend(con_texto)
            else:
                fijos += _parte_no_textual(parte, cotas)
        else:
            textos.append(_texto(parte))
    return " ".join(t for t in textos if t), fijos


def _prompt(
    mensajes: Any, payload: dict[str, Any] | None, cotas: Cotas
) -> tuple[str, int]:
    """Entrada facturable cuando no hay ``prompt_tokens``: (texto, tokens fijos).

    Además del ``content`` de cada mensaje cuenta lo que también ocupa prompt:
    ``role``, ``name``, ``tool_call_id``, ``tool_calls``/``function_call``, y
    del historial del asistente ``refusal``, el razonamiento
    (``reasoning_content``/``reasoning``/``reasoning_details``) y el
    ``audio`` previo; más las definiciones de herramientas del payload.
    Las partes multimodales (imágenes, audio, ficheros) van como tokens fijos o
    por bytes, sin tokenizar su base64. El enmarcado por mensaje lo añade
    :func:`estimate_prompt_tokens`.
    """
    partes: list[str] = []
    fijos = 0
    for m in mensajes or []:
        if not isinstance(m, dict):
            continue
        for campo in (
            "role", "content", "name", "tool_call_id", "tool_calls", "function_call", "refusal",
        ):
            if campo == "content":
                texto, extra = _contenido(m.get(campo), cotas)
                fijos += extra
            else:
                texto = _texto(m.get(campo))
            if texto:
                partes.append(texto)
        partes.extend(_razonamiento_texto(m))
        audio = m.get("audio")
        if isinstance(audio, dict):
            # Audio previo del asistente: transcripción como texto; datos por
            # bytes (nunca su base64 tokenizado) con la cota de audio; y una
            # referencia opaca `{"id": ...}` sin datos, que el backend resuelve
            # al audio completo de duración desconocida, también la cota.
            if isinstance(audio.get("transcript"), str) and audio["transcript"]:
                partes.append(audio["transcript"])
            if isinstance(audio.get("data"), str) and audio["data"]:
                fijos += _tokens_audio(len(audio["data"]), cotas.audio)
            elif isinstance(audio.get("id"), str) and audio["id"]:
                fijos += cotas.audio
            if isinstance(audio.get("id"), str):
                partes.append(audio["id"])
        elif audio is not None:
            partes.append(_texto(audio))
    for campo in _CAMPOS_PROMPT:
        texto = _texto((payload or {}).get(campo))
        if texto:
            partes.append(texto)
    return " ".join(partes), fijos


# Enmarcado de la plantilla de chat (fórmula del cookbook de OpenAI): unos 4
# tokens por mensaje (separadores de inicio/fin y rol) más 3 del cebado de la
# respuesta del asistente. Sin esto, muchos mensajes cortos o vacíos se
# estimaban como ~1 token en total.
TOKENS_POR_MENSAJE = 4
TOKENS_CEBADO_RESPUESTA = 3


def estimate_prompt_tokens(
    mensajes: Any,
    payload: dict[str, Any] | None,
    model: str,
    estimador: Callable[[str, str], int],
    cotas: Cotas = COTAS_POR_DEFECTO,
) -> int:
    """Tokens de entrada estimados de un chat: texto facturable + enmarcado.

    Una sola fórmula para la reserva de presupuesto y para la liquidación sin
    ``prompt_tokens`` (no streaming y streaming). ``cotas`` son los mínimos
    configurables de ficheros y audio.
    """
    texto, fijos = _prompt(mensajes, payload, cotas)
    n = sum(1 for m in mensajes or [] if isinstance(m, dict))
    contenido = estimador(texto, model) if texto else 0
    return contenido + fijos + n * TOKENS_POR_MENSAJE + TOKENS_CEBADO_RESPUESTA


def _llamadas_texto(fuente: dict[str, Any]) -> list[str]:
    """``id``, ``type``, nombre y argumentos de ``tool_calls`` y del legado
    ``function_call`` (el enmarcado por llamada lo suma :class:`CompletionEstimate`)."""
    partes: list[str] = []
    funciones: list[Any] = []
    for c in fuente.get("tool_calls") or []:
        if isinstance(c, dict):
            partes.extend(c[campo] for campo in ("id", "type") if isinstance(c.get(campo), str))
            funciones.append(c.get("function"))
    funciones.append(fuente.get("function_call"))
    for f in funciones:
        if isinstance(f, dict):
            for campo in ("name", "arguments"):
                if isinstance(f.get(campo), str):
                    partes.append(f[campo])
    return partes


def _razonamiento_texto(fuente: dict[str, Any]) -> list[str]:
    """Razonamiento generado: ``reasoning_content``/``reasoning`` (texto) o, si
    no vienen, ``reasoning_details`` (lista de bloques; mismo razonamiento en
    otro formato, así que no se suma dos veces)."""
    partes = [
        texto
        for texto in (fuente.get("reasoning_content"), fuente.get("reasoning"))
        if isinstance(texto, str) and texto
    ]
    if partes:
        return partes
    detalles = fuente.get("reasoning_details")
    for bloque in detalles if isinstance(detalles, list) else []:
        if not isinstance(bloque, dict):
            continue
        textos = [
            bloque[campo]
            for campo in ("text", "summary")
            if isinstance(bloque.get(campo), str) and bloque[campo]
        ]
        # Bloque sin texto legible (p. ej. cifrado): se cuenta serializado,
        # mejor sobreestimar que dejar ese razonamiento sin facturar.
        partes.extend(textos or [_texto(bloque)])
    return partes


def completion_text(mensaje: Any) -> str:
    """Texto generado de un ``message`` (o ``delta``) salvo el audio: contenido,
    refusal, razonamiento y tool calls.

    Una respuesta solo de tool calls, de negativa o con razonamiento trae el
    texto fuera de ``content``; sin contarlo se facturaban 0 tokens de salida
    (o solo la respuesta final, sin el razonamiento). El audio lo cuenta
    :class:`CompletionEstimate`.
    """
    if not isinstance(mensaje, dict):
        return ""
    # `refusal` (negativa del modelo, con `content: null`) también es salida.
    partes = [
        texto for texto in (mensaje.get("content"), mensaje.get("refusal"))
        if isinstance(texto, str)
    ]
    return "".join(partes + _razonamiento_texto(mensaje) + _llamadas_texto(mensaje))


# Enmarcado de cada tool call generada (tokens especiales, JSON de la llamada)
# que no aparece como texto: cota conservadora por llamada.
TOKENS_POR_LLAMADA = 12


class _Eleccion:
    """Salida acumulada de una elección (``choices[i]``)."""

    def __init__(self) -> None:
        self.texto: list[str] = []
        self.transcripcion: list[str] = []
        self.audio_base64 = 0  # caracteres base64 de audio.data
        # Llamadas distintas: en streaming una llamada llega troceada en varios
        # deltas con el mismo `index`, y debe contar su enmarcado una sola vez.
        self.llamadas: set[Any] = set()


class CompletionEstimate:
    """Acumula la salida generada (``message`` o ``delta``, por elección) para
    estimar ``completion_tokens`` cuando el backend no los reporta.

    El texto se estima con el tokenizador, más ``TOKENS_POR_LLAMADA`` por cada
    tool call distinta (o ``function_call``). El audio de cada elección cuenta
    como el máximo entre su transcripción tokenizada y la cota por bytes de
    ``audio.data`` (nunca por debajo de ``cotas.audio``): son la misma
    salida en dos formas, así que no se suman,
    pero la transcripción (más corta) no debe tapar el audio, y la de una
    elección no afecta a los datos de otra.
    """

    def __init__(self, cotas: Cotas = COTAS_POR_DEFECTO) -> None:
        self._elecciones: dict[Any, _Eleccion] = {}
        self._cotas = cotas

    def add(self, mensaje: Any, indice: Any = 0) -> None:
        if not isinstance(mensaje, dict):
            return
        clave = indice if isinstance(indice, int) and not isinstance(indice, bool) else 0
        eleccion = self._elecciones.setdefault(clave, _Eleccion())
        texto = completion_text(mensaje)
        if texto:
            eleccion.texto.append(texto)
        llamadas = mensaje.get("tool_calls")
        for posicion, llamada in enumerate(llamadas if isinstance(llamadas, list) else []):
            if isinstance(llamada, dict):
                idx = llamada.get("index")
                if isinstance(idx, int) and not isinstance(idx, bool):
                    eleccion.llamadas.add(("tool", idx))
                else:  # mensaje completo (no streaming): una llamada por elemento
                    eleccion.llamadas.add(("tool", len(eleccion.llamadas), posicion))
        if isinstance(mensaje.get("function_call"), dict):
            eleccion.llamadas.add(("function_call",))
        audio = mensaje.get("audio")
        if not isinstance(audio, dict):
            return
        if isinstance(audio.get("transcript"), str) and audio["transcript"]:
            eleccion.transcripcion.append(audio["transcript"])
        if isinstance(audio.get("data"), str):
            eleccion.audio_base64 += len(audio["data"])

    def tokens(self, model: str, estimador: Callable[[str, str], int]) -> int:
        total = 0
        for eleccion in self._elecciones.values():
            texto = "".join(eleccion.texto)
            total += estimador(texto, model) if texto else 0
            total += TOKENS_POR_LLAMADA * len(eleccion.llamadas)
            transcripcion = "".join(eleccion.transcripcion)
            por_texto = estimador(transcripcion, model) if transcripcion else 0
            por_bytes = (
                _tokens_audio(eleccion.audio_base64, self._cotas.audio)
                if eleccion.audio_base64
                else 0
            )
            total += max(por_texto, por_bytes)
        return total


class UsageRecorder:
    """Persiste el uso de cada petición y publica su telemetría asociada."""

    def __init__(self, session_factory, ledger: BudgetLedger) -> None:
        self.session_factory = session_factory
        self.ledger = ledger

    async def record(
        self,
        auth: AuthContext,
        *,
        alias: str,
        backend: str,
        model: str,
        tokens_in: int,
        tokens_out: int,
        cost_eur: float,
        latency_ms: float,
        cached: bool = False,
        ab_group: str | None = None,
        reservation: Reservation | None = None,
    ) -> None:
        """Persiste la fila de uso en threadpool (no bloquea el event loop).

        La reserva (si la hay) se liquida con el coste real antes de escribir;
        mientras la fila no está confirmada, el coste vive como gasto pendiente
        en el ledger para que el corte de presupuesto lo vea aunque la
        escritura tarde.
        """

        def _insertar() -> None:
            with self.session_factory() as session:
                session.add(
                    Usage(
                        key_id=auth.key_id,
                        alias=alias,
                        backend=backend,
                        model=model,
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        cost_eur=cost_eur,
                        latency_ms=latency_ms,
                        cached=cached,
                        ab_group=ab_group,
                    )
                )
                session.commit()

        if reservation is not None and reservation.open:
            reservation.settle(cost_eur)
        else:
            self.ledger.add_pending(auth.key_id, cost_eur)
        try:
            await to_thread.run_sync(_insertar)
        finally:
            self.ledger.discard_pending(auth.key_id, cost_eur)

    @staticmethod
    def observe(
        alias: str,
        backend: str,
        *,
        status: str,
        latency_s: float,
        tokens_in: int,
        tokens_out: int | None,
        cost_eur: float,
    ) -> None:
        """Métricas de una petición resuelta contra un backend.

        `tokens_out=None` omite la dirección de salida (embeddings), igual
        que antes de extraer este bloque.
        """
        metrics.REQUEST_LATENCY.labels(alias=alias, backend=backend).observe(latency_s)
        metrics.REQUESTS_TOTAL.labels(alias=alias, backend=backend, status=status).inc()
        metrics.TOKENS_TOTAL.labels(alias=alias, backend=backend, direction="in").inc(tokens_in)
        if tokens_out is not None:
            metrics.TOKENS_TOTAL.labels(alias=alias, backend=backend, direction="out").inc(
                tokens_out
            )
        metrics.COST_EUR_TOTAL.labels(alias=alias, backend=backend).inc(cost_eur)

    @staticmethod
    def count_error(alias: str, backend: str) -> None:
        """Petición fallida contra un backend (sin latencia: no llegó a completar)."""
        metrics.REQUESTS_TOTAL.labels(alias=alias, backend=backend, status="error").inc()

    @staticmethod
    def count_cached(alias: str, origen: str) -> None:
        """Petición servida desde caché (exact | semantic)."""
        metrics.REQUESTS_TOTAL.labels(
            alias=alias, backend=f"cache-{origen}", status="cached"
        ).inc()
