"""Cálculo de coste en euros a partir de prices.yaml.

El coste se calcula siempre sobre el *modelo real* del backend elegido
(no sobre el alias), con precios €/1M tokens de entrada y salida.
"""

from __future__ import annotations

import logging

from inferagate.config import ModelPrice, PricesConfig

logger = logging.getLogger("inferagate.cost")


class PriceBook:
    """Tarifario en memoria construido desde PricesConfig."""

    def __init__(self, config: PricesConfig) -> None:
        self._prices = config.prices
        self._default = config.default
        self._avisados: set[str] = set()

    def price_for(self, model: str) -> ModelPrice:
        """Precio del modelo; si no está listado se usa `default` (y se avisa una vez)."""
        price = self._prices.get(model)
        if price is None:
            if model not in self._avisados:
                self._avisados.add(model)
                logger.warning(
                    "modelo sin precio en prices.yaml, aplicando default",
                    extra={"model": model},
                )
            return self._default
        return price

    def cost_eur(self, model: str, tokens_in: int, tokens_out: int) -> float:
        """Coste en euros de una petición: (in*p_in + out*p_out) / 1e6.

        Redondeado a 6 decimales (precisión micro-€) para que la suma de
        muchas peticiones pequeñas no arrastre deriva de coma flotante.
        """
        p = self.price_for(model)
        bruto = (
            tokens_in * p.input_eur_per_million + tokens_out * p.output_eur_per_million
        ) / 1_000_000.0
        return round(bruto, 6)
