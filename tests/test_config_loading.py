"""Errores de carga de la configuración declarativa (models.yaml / prices.yaml)."""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from inferagate.config import load_models_config, load_prices_config


def test_models_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_models_config(tmp_path / "no-existe.yaml")


def test_models_config_invalid_yaml_raises(tmp_path):
    ruta = tmp_path / "models.yaml"
    ruta.write_text("aliases: [sin cerrar", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        load_models_config(ruta)


def test_models_config_empty_aliases_rejected(tmp_path):
    ruta = tmp_path / "models.yaml"
    ruta.write_text(yaml.safe_dump({"aliases": {}}), encoding="utf-8")
    with pytest.raises(ValidationError, match="al menos un alias"):
        load_models_config(ruta)


def test_prices_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_prices_config(tmp_path / "no-existe.yaml")


def test_prices_config_malformed_structure_raises(tmp_path):
    ruta = tmp_path / "prices.yaml"
    ruta.write_text(yaml.safe_dump({"prices": [1, 2, 3]}), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_prices_config(ruta)
