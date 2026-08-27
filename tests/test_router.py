"""Resolución de alias y A/B ponderado."""

import random

import pytest
import yaml

from inferagate.config import ModelsConfig
from inferagate.routing.ab import order_chain
from inferagate.routing.router import Router, UnknownAliasError
from tests.conftest import MODELS_TEST


@pytest.fixture
def router() -> Router:
    return Router(ModelsConfig.model_validate(MODELS_TEST))


def test_alias_se_resuelve_a_cadena_priorizada(router):
    chain, ab = router.chain_for("fast")
    assert [b.name for b in chain] == ["backend-a", "backend-b"]
    assert chain[0].model == "model-a"
    assert ab is None  # el alias fast no tiene A/B activo


def test_alias_desconocido_lanza_error(router):
    with pytest.raises(UnknownAliasError) as exc:
        router.chain_for("no-existe")
    assert "no-existe" in str(exc.value)
    assert "fast" in exc.value.disponibles


def test_listado_de_aliases(router):
    assert router.aliases == ["abtest", "embed", "fast", "solo"]


def test_ab_peso_1_siempre_grupo_a(router):
    cfg = router.alias_config("abtest")  # weight_first = 1.0
    for _ in range(20):
        chain, grupo = order_chain(cfg, random.Random())
        assert grupo == "A"
        assert chain[0].name == "backend-a"


def test_ab_peso_0_siempre_grupo_b(router):
    cfg = router.alias_config("abtest").model_copy(deep=True)
    cfg.ab.weight_first = 0.0
    for _ in range(20):
        chain, grupo = order_chain(cfg, random.Random())
        assert grupo == "B"
        # El segundo backend pasa a primario y el primero queda de fallback.
        assert [b.name for b in chain] == ["backend-b", "backend-a"]


def test_models_yaml_invalido_falla_validacion():
    data = yaml.safe_load("aliases:\n  vacio:\n    backends: []\n")
    with pytest.raises(ValueError):
        ModelsConfig.model_validate(data)
