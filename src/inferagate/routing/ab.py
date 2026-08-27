"""A/B ponderado opcional entre los dos primeros backends de un alias.

Si `ab.enabled` es true y hay >= 2 backends, se elige el primero con
probabilidad `weight_first` (grupo "A") o el segundo (grupo "B"); el resto de
la cadena queda como fallback en su orden original. La etiqueta del grupo se
persiste en la tabla `usage` para análisis posterior.

TODO(jairo): análisis A/B automático (informe de calidad/latencia por grupo).
"""

from __future__ import annotations

import random

from inferagate.config import AliasConfig, BackendConfig


def order_chain(
    alias_cfg: AliasConfig, rng: random.Random | None = None
) -> tuple[list[BackendConfig], str | None]:
    """Devuelve (cadena priorizada de backends, etiqueta A/B o None)."""
    backends = list(alias_cfg.backends)
    ab = alias_cfg.ab
    if not ab.enabled or len(backends) < 2:
        return backends, None

    rng = rng or random.Random()
    if rng.random() < ab.weight_first:
        return backends, "A"
    # Grupo B: el segundo backend pasa a ser primario; el primero, fallback.
    reordenado = [backends[1], backends[0], *backends[2:]]
    return reordenado, "B"
