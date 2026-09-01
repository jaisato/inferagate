"""IG_LOG_PROMPTS respetada (privacy by default) y redondeo del coste en €."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import respx
from httpx import ASGITransport, AsyncClient, Response

from inferagate.app import create_app
from inferagate.config import ModelPrice, PricesConfig
from inferagate.telemetry.cost import PriceBook
from tests.conftest import DummyRedis, chat_response, crear_clave

SECRETO = "palabra-secretisima-42"


class _Captura(logging.Handler):
    """Handler propio sobre `inferagate.api`: setup_logging() reconfigura el
    root logger al crear la app y barrería el handler de caplog."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.mensajes: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.mensajes.append(record.getMessage())


def _peticion() -> dict:
    return {"model": "fast", "messages": [{"role": "user", "content": f"di {SECRETO}"}]}


@asynccontextmanager
async def _chat_capturando(app) -> AsyncIterator[list[str]]:
    """Lanza un chat contra la app dada capturando los logs de inferagate.api."""
    captura = _Captura()
    logger_api = logging.getLogger("inferagate.api")
    nivel_previo = logger_api.level
    logger_api.addHandler(captura)
    logger_api.setLevel(logging.DEBUG)
    try:
        clave = crear_clave(app, name="clave-log")
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://gateway.test") as client:
            with respx.mock(assert_all_called=True) as mock:
                mock.post("http://backend-a.test/v1/chat/completions").mock(
                    return_value=Response(200, json=chat_response())
                )
                r = await client.post(
                    "/v1/chat/completions", json=_peticion(),
                    headers={"Authorization": f"Bearer {clave}"},
                )
        assert r.status_code == 200
        yield captura.mensajes
    finally:
        logger_api.removeHandler(captura)
        logger_api.setLevel(nivel_previo)


async def test_prompts_not_logged_by_default(test_settings):
    app = create_app(test_settings, redis_client=DummyRedis())  # log_prompts=False
    async with _chat_capturando(app) as mensajes:
        pass
    assert all(SECRETO not in m for m in mensajes)  # privacy by default


async def test_prompts_logged_at_debug_when_enabled(test_settings):
    ajustes = test_settings.model_copy(update={"log_prompts": True})
    app = create_app(ajustes, redis_client=DummyRedis())
    async with _chat_capturando(app) as mensajes:
        pass
    assert any(SECRETO in m for m in mensajes)  # con la flag activa sí se registra


def test_cost_rounded_to_six_decimals():
    libro = PriceBook(
        PricesConfig(
            prices={"m": ModelPrice(input_eur_per_million=0.3333333333, output_eur_per_million=0.0)}
        )
    )
    assert libro.cost_eur("m", 1000, 0) == 0.000333  # sin redondear sería 0.0003333333333
    exacto = PriceBook(
        PricesConfig(
            prices={"m": ModelPrice(input_eur_per_million=1.0, output_eur_per_million=2.0)}
        )
    )
    assert exacto.cost_eur("m", 1000, 500) == 0.002  # ya en 6 decimales: intacto
