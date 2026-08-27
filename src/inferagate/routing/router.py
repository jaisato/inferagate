"""Resolución de alias lógicos a cadenas priorizadas de backends."""

from __future__ import annotations

import random

from inferagate.config import AliasConfig, BackendConfig, ModelsConfig
from inferagate.routing.ab import order_chain


class UnknownAliasError(Exception):
    """El alias solicitado no existe en models.yaml."""

    def __init__(self, alias: str, disponibles: list[str]) -> None:
        self.alias = alias
        self.disponibles = disponibles
        super().__init__(f"alias desconocido: {alias!r}; disponibles: {disponibles}")


class Router:
    """Resuelve alias → backends aplicando (si procede) el A/B ponderado."""

    def __init__(self, config: ModelsConfig, rng: random.Random | None = None) -> None:
        self._config = config
        self._rng = rng or random.Random()

    @property
    def aliases(self) -> list[str]:
        return sorted(self._config.aliases.keys())

    def alias_config(self, alias: str) -> AliasConfig:
        try:
            return self._config.aliases[alias]
        except KeyError:
            raise UnknownAliasError(alias, self.aliases) from None

    def chain_for(self, alias: str) -> tuple[list[BackendConfig], str | None]:
        """Cadena priorizada para el alias y etiqueta A/B (si está activo)."""
        return order_chain(self.alias_config(alias), self._rng)
