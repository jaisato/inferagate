"""Registro de uso por petición: métricas Prometheus, liquidación de la reserva
de presupuesto y fila en la tabla usage (en threadpool, sin bloquear el loop)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from anyio import to_thread

from inferagate.auth.budget import BudgetLedger, Reservation
from inferagate.auth.middleware import AuthContext
from inferagate.db import Usage
from inferagate.telemetry import metrics


def reported_tokens(uso: Any, campo: str) -> int | None:
    """Tokens que el backend dice haber usado, o None si no los reporta bien.

    ``usage`` ausente, ``null`` o con valores no numéricos/negativos cuenta
    como «no reportado»: quien llama estima en ese caso. Facturar 0 dejaba
    gratis (y fuera del presupuesto) cualquier backend que omitiera usage, y
    un ``int(None)`` reventaba la respuesta tras haber consumido el backend.
    """
    if not isinstance(uso, dict):
        return None
    valor = uso.get(campo)
    if isinstance(valor, bool) or not isinstance(valor, int | float):
        return None
    return int(valor) if valor >= 0 else None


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


def prompt_text(mensajes: Any, payload: dict[str, Any] | None = None) -> str:
    """Texto de entrada para estimar tokens cuando no hay ``prompt_tokens``.

    Además del ``content`` de cada mensaje cuenta lo que también ocupa prompt:
    ``role``, ``name``, ``tool_call_id``, ``tool_calls``/``function_call`` de
    los mensajes del asistente y las definiciones de herramientas del payload.
    Solo contar ``content`` infraestimaba (y liberaba casi toda la reserva de)
    peticiones con tools. El enmarcado por mensaje lo añade
    :func:`estimate_prompt_tokens`.
    """
    partes: list[str] = []
    for m in mensajes or []:
        if not isinstance(m, dict):
            continue
        for campo in ("role", "content", "name", "tool_call_id", "tool_calls", "function_call"):
            texto = _texto(m.get(campo))
            if texto:
                partes.append(texto)
    for campo in _CAMPOS_PROMPT:
        texto = _texto((payload or {}).get(campo))
        if texto:
            partes.append(texto)
    return " ".join(partes)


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
) -> int:
    """Tokens de entrada estimados de un chat: texto facturable + enmarcado.

    Una sola fórmula para la reserva de presupuesto y para la liquidación sin
    ``prompt_tokens`` (no streaming y streaming).
    """
    texto = prompt_text(mensajes, payload)
    n = sum(1 for m in mensajes or [] if isinstance(m, dict))
    contenido = estimador(texto, model) if texto else 0
    return contenido + n * TOKENS_POR_MENSAJE + TOKENS_CEBADO_RESPUESTA


def _llamadas_texto(fuente: dict[str, Any]) -> list[str]:
    """Nombre y argumentos de ``tool_calls`` y del legado ``function_call``."""
    partes: list[str] = []
    funciones = [
        c.get("function") for c in fuente.get("tool_calls") or [] if isinstance(c, dict)
    ]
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
    """Texto generado de un ``message`` (o ``delta``): contenido, refusal,
    razonamiento y tool calls.

    Una respuesta solo de tool calls, de negativa o con razonamiento trae el
    texto fuera de ``content``; sin contarlo se facturaban 0 tokens de salida
    (o solo la respuesta final, sin el razonamiento).
    """
    if not isinstance(mensaje, dict):
        return ""
    # `refusal` (negativa del modelo, con `content: null`) también es salida.
    partes = [
        texto for texto in (mensaje.get("content"), mensaje.get("refusal"))
        if isinstance(texto, str)
    ]
    audio = mensaje.get("audio")
    transcripcion = audio.get("transcript") if isinstance(audio, dict) else None
    if isinstance(transcripcion, str):
        partes.append(transcripcion)  # salida de audio: su transcripción
    return "".join(partes + _razonamiento_texto(mensaje) + _llamadas_texto(mensaje))


# Audio generado sin transcripción: cota conservadora de ~200 bytes de audio
# por token (≈20 tokens/s a 32 kbps; con PCM sobreestima, nunca factura 0).
AUDIO_BYTES_POR_TOKEN = 200


class CompletionEstimate:
    """Acumula la salida generada (``message`` o ``delta``) para estimar
    ``completion_tokens`` cuando el backend no los reporta.

    Texto (contenido, refusal, razonamiento, tool calls, transcripción del
    audio) se estima con el tokenizador; el audio que solo llega como
    ``audio.data`` (base64) se estima por bytes, y solo si no hubo
    transcripción para no contar dos veces la misma salida.
    """

    def __init__(self) -> None:
        self._partes: list[str] = []
        self._bytes_audio = 0
        self._con_transcripcion = False

    def add(self, mensaje: Any) -> None:
        texto = completion_text(mensaje)
        if texto:
            self._partes.append(texto)
        audio = mensaje.get("audio") if isinstance(mensaje, dict) else None
        if not isinstance(audio, dict):
            return
        if isinstance(audio.get("transcript"), str) and audio["transcript"]:
            self._con_transcripcion = True
        datos = audio.get("data")
        if isinstance(datos, str):
            self._bytes_audio += len(datos) * 3 // 4  # base64 → bytes

    def tokens(self, model: str, estimador: Callable[[str, str], int]) -> int:
        texto = "".join(self._partes)
        total = estimador(texto, model) if texto else 0
        if self._bytes_audio and not self._con_transcripcion:
            total += max(1, -(-self._bytes_audio // AUDIO_BYTES_POR_TOKEN))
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
