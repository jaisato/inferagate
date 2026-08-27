"""Guardarraíles aplicados al prompt entrante: PII y prompt injection.

Moderación de contenido con Llama-Guard: TODO(jairo) — grupo opcional `guard`
(transformers/torch, import lazy) con inferencia CPU.
"""


class GuardrailBlocked(Exception):
    """La petición se bloquea por política de guardarraíles (→ HTTP 400)."""

    def __init__(self, guardrail: str, detail: str) -> None:
        self.guardrail = guardrail
        self.detail = detail
        super().__init__(f"{guardrail}: {detail}")
