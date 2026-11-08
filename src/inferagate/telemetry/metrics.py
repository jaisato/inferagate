"""Métricas Prometheus del gateway.

Se definen a nivel de módulo (registro por proceso). Expuestas en GET /metrics.
Estados del circuit breaker en la gauge: 0=closed, 1=half-open, 2=open.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUEST_LATENCY = Histogram(
    "inferagate_request_latency_seconds",
    "Latencia total de la petición por alias y backend",
    ["alias", "backend"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0),
)

TTFT = Histogram(
    "inferagate_ttft_seconds",
    "Time-to-first-token en streaming por alias y backend",
    ["alias", "backend"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
)

REQUESTS_TOTAL = Counter(
    "inferagate_requests_total",
    "Peticiones por alias, backend y resultado (ok|error|cached|overloaded)",
    ["alias", "backend", "status"],
)

TOKENS_TOTAL = Counter(
    "inferagate_tokens_total",
    "Tokens procesados por alias, backend y dirección (in|out)",
    ["alias", "backend", "direction"],
)

COST_EUR_TOTAL = Counter(
    "inferagate_cost_eur_total",
    "Coste acumulado en euros por alias y backend",
    ["alias", "backend"],
)

CACHE_EVENTS = Counter(
    "inferagate_cache_events_total",
    "Eventos de caché por tipo (exact|semantic) y resultado (hit|miss|error)",
    ["cache", "result"],
)

CACHE_SAVED_EUR = Counter(
    "inferagate_cache_saved_eur_total",
    "Euros ahorrados acumulados gracias a la caché",
)

BREAKER_STATE = Gauge(
    "inferagate_breaker_state",
    "Estado del circuit breaker por backend (0=closed, 1=half-open, 2=open)",
    ["backend"],
)

GUARDRAIL_EVENTS = Counter(
    "inferagate_guardrail_events_total",
    "Eventos de guardarraíles por tipo (pii|injection) y acción (mask|block|log)",
    ["guardrail", "action"],
)

BUDGET_REJECTIONS = Counter(
    "inferagate_budget_rejections_total",
    "Peticiones rechazadas por presupuesto (exhausted=100 % gastado, "
    "insufficient=la estimación no cabe en el saldo restante)",
    ["reason"],
)
