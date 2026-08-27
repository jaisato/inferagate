# ADR-0002 — Passthrough httpx vs SDKs de proveedor

- **Estado**: aceptada
- **Fecha**: 2026-08-01

## Contexto

Para hablar con los backends hay dos enfoques: (a) usar el SDK oficial de cada
proveedor (openai-python, mistralai, groq…) o (b) reenviar el JSON crudo con un
cliente HTTP (httpx) contra los endpoints `/v1` OpenAI-compatible.

## Decisión

**Passthrough con httpx** (`routing/providers/openai_like.py`): el gateway
reenvía el payload del cliente tal cual, reescribiendo únicamente `model`
(alias → modelo real), y devuelve la respuesta del backend sin transformar.
En streaming se reenvían los eventos `data:` SSE uno a uno.

## Justificación

1. **Fidelidad del contrato**: si el cliente envía `response_format`,
   `tools`, `logprobs` o cualquier campo nuevo del contrato OpenAI, el gateway
   no necesita conocerlo para reenviarlo. Con SDKs tipados, cada campo nuevo
   exige actualizar dependencias y mapear tipos: el gateway se convierte en el
   cuello de botella de compatibilidad.
2. **Un solo cliente async**: un `httpx.AsyncClient` compartido con pooling y
   timeouts por backend. Los SDKs traen N clientes con N políticas de reintento
   propias que interfieren con las del gateway (los reintentos deben vivir en
   el router, junto al circuit breaker, no escondidos en el SDK).
3. **Streaming transparente**: reemitir chunks SSE crudos garantiza que
   cualquier SDK cliente (openai-python, LangChain…) funcione sin cambios;
   parsear→reserializar con un SDK introduce riesgo de pérdida de campos.
4. **Testeabilidad**: respx mockea el transporte httpx de forma uniforme para
   todos los backends; con SDKs habría que mockear N interfaces distintas.

## Consecuencias

- Los backends no OpenAI-compatible (Anthropic nativo, Bedrock…) requieren un
  adaptador; se hará con el **SDK de litellm** como capa opcional
  (TODO(jairo)), manteniendo openai_like como camino rápido.
- El gateway extrae de la respuesta solo lo mínimo (usage, model) para
  telemetría; si un backend no reporta `usage` en streaming se estima
  (≈4 chars/token, documentado) hasta integrar el tokenizer real.
