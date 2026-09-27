"""Carga y validación de la configuración declarativa (models.yaml y prices.yaml).

`models.yaml` define alias lógicos ("fast", "quality", "cheap", "local-only")
que se resuelven a una lista priorizada de backends OpenAI-compatible.
`prices.yaml` define el precio en €/1M tokens (entrada/salida) por modelo real.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("inferagate.config")


class BackendConfig(BaseModel):
    """Un backend OpenAI-compatible (Ollama, vLLM, Groq, Mistral, OpenRouter…)."""

    name: str
    base_url: str  # p. ej. http://ollama:11434/v1 (debe incluir /v1)
    api_key_env: str | None = None  # variable de entorno con la clave del proveedor
    model: str  # modelo real que se envía al backend
    timeout: float = 60.0  # segundos
    max_context: int = 8192  # tokens de contexto admitidos (informativo/routing)
    # Parámetro con que el gateway inyecta el límite de salida cuando el
    # cliente no fija ninguno. None = el global IG_BUDGET_INJECTED_LIMIT_PARAM.
    # Los modelos de razonamiento de OpenAI exigen "max_completion_tokens".
    injected_limit_param: Literal["max_tokens", "max_completion_tokens"] | None = None

    @field_validator("base_url")
    @classmethod
    def _sin_barra_final(cls, v: str) -> str:
        return v.rstrip("/")


class ABConfig(BaseModel):
    """A/B ponderado opcional entre los dos primeros backends de un alias."""

    enabled: bool = False
    weight_first: float = Field(default=0.9, ge=0.0, le=1.0)  # probabilidad del grupo A


class AliasConfig(BaseModel):
    """Alias lógico → cadena priorizada de backends (fallback en orden)."""

    description: str = ""
    backends: list[BackendConfig]
    ab: ABConfig = Field(default_factory=ABConfig)

    @field_validator("backends")
    @classmethod
    def _al_menos_uno(cls, v: list[BackendConfig]) -> list[BackendConfig]:
        if not v:
            raise ValueError("cada alias necesita al menos un backend")
        return v


class ModelsConfig(BaseModel):
    """Raíz de models.yaml."""

    aliases: dict[str, AliasConfig]

    @field_validator("aliases")
    @classmethod
    def _no_vacio(cls, v: dict[str, AliasConfig]) -> dict[str, AliasConfig]:
        if not v:
            raise ValueError("models.yaml debe declarar al menos un alias")
        return v


class ModelPrice(BaseModel):
    """Precio de un modelo en euros por millón de tokens."""

    input_eur_per_million: float = 0.0
    output_eur_per_million: float = 0.0


class PricesConfig(BaseModel):
    """Raíz de prices.yaml. `default` aplica a modelos no listados."""

    prices: dict[str, ModelPrice] = Field(default_factory=dict)
    default: ModelPrice = Field(default_factory=ModelPrice)


def load_models_config(path: str | Path) -> ModelsConfig:
    """Lee y valida models.yaml. Lanza ValidationError si el YAML es inválido."""
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return ModelsConfig.model_validate(data)


def load_prices_config(path: str | Path) -> PricesConfig:
    """Lee y valida prices.yaml. Avisa si la configuración anula el presupuesto."""
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not data:
        logger.warning(
            "prices.yaml vacío o sin datos (%s): se aplicará el precio por defecto "
            "a todos los modelos",
            path,
        )
    config = PricesConfig.model_validate(data)
    default = config.default
    if default.input_eur_per_million == 0.0 and default.output_eur_per_million == 0.0:
        logger.warning(
            "precio por defecto a 0 €/1M tokens (%s): los modelos no listados computan "
            "coste 0 y el corte de presupuesto mensual no aplica a su uso",
            path,
        )
    return config
