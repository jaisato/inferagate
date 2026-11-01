"""Casos límite del presupuesto mensual: cortes exactos, frontera de mes,
reserva del coste estimado bajo concurrencia real y aviso de precios a cero."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone

import pytest
import respx
import yaml
from httpx import Response

from inferagate.auth.budget import BudgetExceeded, BudgetLedger
from inferagate.config import load_prices_config
from inferagate.db import ApiKey, Usage
from tests.conftest import chat_response, crear_clave
from tests.test_streaming import SSE_CHUNKS


def _key_id(app, name: str) -> int:
    with app.state.session_factory() as session:
        return session.query(ApiKey).filter(ApiKey.name == name).one().id


def _gastar(app, key_id: int, cost_eur: float, ts: datetime | None = None) -> None:
    """Inserta una fila de uso con el coste (y timestamp opcional) indicados."""
    with app.state.session_factory() as session:
        fila = Usage(key_id=key_id, alias="fast", backend="backend-a", model="model-a",
                     tokens_in=10, tokens_out=10, cost_eur=cost_eur, latency_ms=100.0)
        if ts is not None:
            fila.ts = ts
        session.add(fila)
        session.commit()


async def test_budget_exactly_100_percent_returns_429(app, client):
    clave = crear_clave(app, name="justa", budget=10.0)
    _gastar(app, _key_id(app, "justa"), 10.0)
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "budget_exhausted"


async def test_budget_99_percent_allows_request(app, client):
    clave = crear_clave(app, name="al-99", budget=10.0)
    _gastar(app, _key_id(app, "al-99"), 9.9)
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 200


async def test_budget_warning_at_exactly_80_percent(app, client):
    clave = crear_clave(app, name="al-80", budget=10.0)
    _gastar(app, _key_id(app, "al-80"), 8.0)
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 200
    assert r.headers.get("x-inferagate-budget-warning") == "80%"


async def test_budget_check_respects_month_boundary(app, client):
    clave = crear_clave(app, name="mes-pasado", budget=1.0)
    mes_anterior = (
        datetime.now(timezone.utc).replace(tzinfo=None).replace(day=1) - timedelta(days=1)
    )
    _gastar(app, _key_id(app, "mes-pasado"), 5.0, ts=mes_anterior)
    r = await client.get("/v1/models", headers={"Authorization": f"Bearer {clave}"})
    assert r.status_code == 200
    assert "x-inferagate-budget-warning" not in r.headers


def _gasto_persistido(app, key_id: int) -> float:
    with app.state.session_factory() as session:
        return sum(fila.cost_eur for fila in session.query(Usage).filter(Usage.key_id == key_id))


# model-a: 1 €/1M in + 2 €/1M out. Un prompt de 40 caracteres son 10 tokens con
# la heurística (≈4 chars/token) y max_tokens=1000 acota la salida: la reserva
# estima 10e-6 + 2000e-6 = 0.00201 € y el backend factura exactamente eso.
_PROMPT_40 = "0123456789" * 4
_COSTE_PETICION = 0.00201


def _peticion_acotada(**extra) -> dict:
    base = {
        "model": "fast",
        "messages": [{"role": "user", "content": _PROMPT_40}],
        "max_tokens": 1000,
    }
    base.update(extra)
    return base


async def test_concurrent_requests_do_not_exceed_budget(app, client):
    """Seis peticiones simultáneas de una clave con saldo para dos.

    Sin reserva todas pasaban: cada una leía el gasto (0 €) antes de que
    ninguna hubiera terminado. Con reserva, la tercera ya no cabe y el gasto
    persistido nunca supera el presupuesto.
    """
    clave = crear_clave(app, name="paralela", budget=0.005)
    key_id = _key_id(app, "paralela")
    en_vuelo = 0
    maximo_simultaneas = 0

    async def backend_lento(request):
        nonlocal en_vuelo, maximo_simultaneas
        en_vuelo += 1
        maximo_simultaneas = max(maximo_simultaneas, en_vuelo)
        await asyncio.sleep(0.1)  # la respuesta tarda: el gasto real aún no existe
        en_vuelo -= 1
        return Response(200, json=chat_response(pt=10, ct=1000))

    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            side_effect=backend_lento
        )
        respuestas = await asyncio.gather(
            *[
                client.post(
                    "/v1/chat/completions",
                    json=_peticion_acotada(),
                    headers={"Authorization": f"Bearer {clave}"},
                )
                for _ in range(6)
            ]
        )

    assert sorted(r.status_code for r in respuestas) == [200, 200, 429, 429, 429, 429]
    assert ruta.call_count == 2  # las rechazadas nunca llegan al backend
    assert maximo_simultaneas == 2  # las dos admitidas volaron a la vez
    for r in respuestas:
        if r.status_code == 429:
            assert r.json()["error"]["code"] == "budget_insufficient"
    assert _gasto_persistido(app, key_id) == pytest.approx(2 * _COSTE_PETICION)
    assert _gasto_persistido(app, key_id) <= 0.005
    assert app.state.budget.in_flight(key_id) == 0.0  # todo liquidado


async def test_reservation_rejects_request_that_cannot_fit(app, client):
    """Con saldo pero menos que la estimación: 429 sin llamar al backend."""
    clave = crear_clave(app, name="corta", budget=0.001)
    with respx.mock(assert_all_called=False) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response())
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion_acotada(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "budget_insufficient"
    assert r.json()["error"]["type"] == "insufficient_quota"
    assert not ruta.called


async def test_estimate_uses_max_tokens_and_priciest_backend_in_chain(app):
    """La estimación acota la salida con max_tokens y cobra al backend más caro."""
    gw = app.state.gateway
    chain, _ = gw.router.chain_for("fast")  # model-a (1/2 €) y model-b (0.5/1.5 €)
    mensajes = [{"role": "user", "content": _PROMPT_40}]
    # Entrada: "user " + 40 chars → 45 tokens (heurística por defecto: un token
    # por carácter ASCII) + 4 de enmarcado del mensaje + 3 de cebado de la
    # respuesta = 52 tokens a 1 €/1M.
    entrada = 52e-6
    assert gw._estimate_chat(chain, {"max_tokens": 1000}, mensajes) == pytest.approx(
        entrada + 1000 * 2e-6
    )
    # n multiplica la salida; max_completion_tokens tiene prioridad sobre max_tokens.
    assert gw._estimate_chat(
        chain, {"max_tokens": 1000, "max_completion_tokens": 100, "n": 2}, mensajes
    ) == pytest.approx(entrada + 200 * 2e-6)
    # Sin límite explícito (o inválido) se usa IG_BUDGET_ESTIMATE_MAX_TOKENS.
    por_defecto = gw.settings.budget_estimate_max_tokens
    assert gw._estimate_chat(chain, {}, mensajes) == pytest.approx(
        entrada + por_defecto * 2e-6
    )
    assert gw._estimate_chat(chain, {"max_tokens": "muchos"}, mensajes) == pytest.approx(
        entrada + por_defecto * 2e-6
    )


async def test_reservation_released_when_all_backends_fail(app, client):
    clave = crear_clave(app, name="liberada", budget=1.0)
    key_id = _key_id(app, "liberada")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(503, text="down")
        )
        mock.post("http://backend-b.test/v1/chat/completions").mock(
            return_value=Response(502, text="down")
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion_acotada(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 502
    assert app.state.budget.in_flight(key_id) == 0.0
    assert _gasto_persistido(app, key_id) == 0.0


async def test_reservation_released_on_4xx_passthrough(app, client):
    clave = crear_clave(app, name="cuatrocientos", budget=1.0)
    key_id = _key_id(app, "cuatrocientos")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(400, json={"error": {"message": "max_tokens inválido"}})
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion_acotada(),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 400
    assert app.state.budget.in_flight(key_id) == 0.0


async def test_streaming_settles_reservation_with_real_usage(app, client):
    clave = crear_clave(app, name="stream-reserva", budget=1.0)
    key_id = _key_id(app, "stream-reserva")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(
                200, content=SSE_CHUNKS, headers={"content-type": "text/event-stream"}
            )
        )
        r = await client.post(
            "/v1/chat/completions", json=_peticion_acotada(stream=True),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    assert app.state.budget.in_flight(key_id) == 0.0
    # usage del último chunk: 7 in + 2 out con model-a → 7e-6 + 4e-6
    assert _gasto_persistido(app, key_id) == pytest.approx(11e-6)


async def test_streaming_budget_rejection_is_json_not_sse(app, client):
    clave = crear_clave(app, name="stream-corta", budget=0.001)
    with respx.mock(assert_all_called=False) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions")
        r = await client.post(
            "/v1/chat/completions", json=_peticion_acotada(stream=True),
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 429
    assert r.headers["content-type"].startswith("application/json")
    assert r.json()["error"]["code"] == "budget_insufficient"
    assert not ruta.called


async def test_guarded_stream_releases_reservation_if_never_iterated(app):
    """Si Starlette nunca itera el generador (cliente ya ido), la reserva se libera igual."""
    from inferagate.api.streaming import GuardedStreamResponse

    liberada = []

    async def nunca_iterado():
        yield "nunca"

    async def send_roto(message):
        raise ConnectionError("cliente desconectado")

    async def receive():
        return {"type": "http.disconnect"}

    respuesta = GuardedStreamResponse(nunca_iterado(), on_close=lambda: liberada.append(True))
    # Scope HTTP mínimo pero conforme a ASGI: sse-starlette lee `method` para
    # no abrir el stream en las peticiones HEAD.
    with pytest.raises(ConnectionError):
        await respuesta({"type": "http", "method": "POST"}, receive, send_roto)
    assert liberada == [True]


async def test_cache_hit_is_served_without_reservation(app, client):
    """Un acierto de caché no cuesta nada, así que no exige saldo para la estimación."""
    clave = crear_clave(app, name="cacheada", budget=0.003)
    key_id = _key_id(app, "cacheada")
    peticion = _peticion_acotada(temperature=0.0)  # cacheable
    with respx.mock(assert_all_called=True) as mock:
        ruta = mock.post("http://backend-a.test/v1/chat/completions").mock(
            return_value=Response(200, json=chat_response(pt=10, ct=1000))
        )
        r1 = await client.post(
            "/v1/chat/completions", json=peticion, headers={"Authorization": f"Bearer {clave}"}
        )
        # Quedan 0.003 - 0.00201 < 0.00201: una segunda llamada real no cabría…
        r2 = await client.post(
            "/v1/chat/completions", json=peticion, headers={"Authorization": f"Bearer {clave}"}
        )
    assert r1.status_code == 200 and r1.headers["x-inferagate-cache"] == "miss"
    assert r2.status_code == 200 and r2.headers["x-inferagate-cache"] == "hit-exact"
    assert ruta.call_count == 1
    assert _gasto_persistido(app, key_id) == pytest.approx(_COSTE_PETICION)


async def test_embeddings_reserve_and_settle(app, client):
    clave = crear_clave(app, name="embed-reserva", budget=1.0)
    key_id = _key_id(app, "embed-reserva")
    respuesta = {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
        "model": "model-emb",
        "usage": {"prompt_tokens": 8, "total_tokens": 8},
    }
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://backend-emb.test/v1/embeddings").mock(
            return_value=Response(200, json=respuesta)
        )
        r = await client.post(
            "/v1/embeddings", json={"model": "embed", "input": ["hola", "mundo"]},
            headers={"Authorization": f"Bearer {clave}"},
        )
    assert r.status_code == 200
    assert app.state.budget.in_flight(key_id) == 0.0


async def test_ledger_rereads_spend_if_a_row_is_committed_during_the_read(app):
    """Si una fila se confirma mientras se lee la BD, la lectura se repite.

    Sin esto, el coste podía quedar fuera de la suma: la SELECT no lo veía aún
    y el ledger ya lo había descartado de `pending` al volver al loop.
    """
    ledger: BudgetLedger = app.state.budget
    key_id = 4242
    ledger.add_pending(key_id, 0.5)
    loop = asyncio.get_running_loop()
    lecturas = []

    def gasto_falso(_key_id: int) -> float:
        lecturas.append(True)
        if len(lecturas) == 1:
            # La fila se confirma justo después de que la SELECT (que no la
            # incluía) haya terminado: el ledger la descarta de pendiente.
            loop.call_soon_threadsafe(ledger.discard_pending, key_id, 0.5)
            time.sleep(0.02)
            return 0.0
        return 0.5  # segunda lectura: la fila ya está en la suma

    ledger._gasto_mensual = gasto_falso  # type: ignore[method-assign]
    lectura = await ledger.snapshot(key_id)
    assert len(lecturas) == 2
    assert lectura.total_eur == pytest.approx(0.5)


async def test_reservation_settle_and_release_are_idempotent(app):
    ledger: BudgetLedger = app.state.budget
    reserva = await ledger.reserve(99, budget_eur=1.0, estimate_eur=0.25)
    assert ledger.in_flight(99) == pytest.approx(0.25)
    reserva.settle(0.1)
    assert ledger.reserved(99) == 0.0
    assert ledger.pending(99) == pytest.approx(0.1)
    reserva.release()  # ya liquidada: no toca nada
    reserva.settle(5.0)
    assert ledger.pending(99) == pytest.approx(0.1)
    ledger.discard_pending(99, 0.1)
    assert ledger.in_flight(99) == 0.0

    with pytest.raises(BudgetExceeded) as exc:
        await ledger.reserve(99, budget_eur=1.0, estimate_eur=1.5)
    assert exc.value.remaining_eur == pytest.approx(1.0)
    sin_limite = await ledger.reserve(99, budget_eur=0.0, estimate_eur=1.5)  # sin presupuesto
    sin_limite.release()
    assert ledger.in_flight(99) == 0.0


async def test_zero_price_default_warns_at_startup(tmp_path, caplog):
    con_aviso = tmp_path / "prices_cero.yaml"
    con_aviso.write_text(
        yaml.safe_dump({"default": {"input_eur_per_million": 0.0, "output_eur_per_million": 0.0}}),
        encoding="utf-8",
    )
    sin_aviso = tmp_path / "prices_ok.yaml"
    sin_aviso.write_text(
        yaml.safe_dump({"default": {"input_eur_per_million": 1.0, "output_eur_per_million": 2.0}}),
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING, logger="inferagate.config"):
        load_prices_config(con_aviso)
    assert any("precio por defecto a 0" in m for m in caplog.messages)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="inferagate.config"):
        load_prices_config(sin_aviso)
    assert caplog.messages == []
