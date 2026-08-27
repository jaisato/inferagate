"""Cálculo de coste € desde prices.yaml: casos exactos."""

import pytest

from inferagate.config import PricesConfig
from inferagate.telemetry.cost import PriceBook
from tests.conftest import PRICES_TEST


@pytest.fixture
def pricebook() -> PriceBook:
    return PriceBook(PricesConfig.model_validate(PRICES_TEST))


def test_coste_exacto_model_a(pricebook):
    # model-a: 1 €/1M in, 2 €/1M out → 1000 in + 500 out = 0.001 + 0.001 = 0.002 €
    assert pricebook.cost_eur("model-a", 1000, 500) == pytest.approx(0.002)


def test_coste_exacto_model_solo(pricebook):
    # model-solo: 10 €/1M in, 30 €/1M out → 1M in + 1M out = 40 €
    assert pricebook.cost_eur("model-solo", 1_000_000, 1_000_000) == pytest.approx(40.0)


def test_modelo_local_cuesta_cero(pricebook):
    assert pricebook.cost_eur("qwen-local", 500_000, 500_000) == 0.0


def test_modelo_desconocido_usa_default(pricebook):
    # default a 0 € en la config de test
    assert pricebook.cost_eur("modelo-fantasma", 123_456, 654_321) == 0.0


def test_cero_tokens_cero_coste(pricebook):
    assert pricebook.cost_eur("model-solo", 0, 0) == 0.0
