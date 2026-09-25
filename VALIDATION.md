# Validación de correcciones

157 pruebas. Las peticiones multimodales y los mensajes con metadatos de herramientas omiten ambas cachés de texto para evitar respuestas de otra petición. Las entradas Redis no UTF-8 o JSON no objeto se tratan como fallos de caché.

Ejecutar `PYTHONPATH=src python -m pytest -q` con las dependencias de desarrollo. Se utilizaron los dobles de servicios y muestras locales de las suites; sin inferencia ni APIs de pago.

## Revisión 2026-09-09

165 pruebas superadas. Se valida el esquema de entradas de ambas cachés y los contadores/costes antes de devolver respuestas o registrar uso. Los datos corruptos se tratan como un miss. La caché semántica admite `query_points` y conserva compatibilidad con el cliente anterior. Se comprobó el ciclo store/lookup con Qdrant local en memoria (qdrant-client 1.19.0), sin descargar modelos.

Comando: `PYTHONPATH=src python -m pytest -q` con dependencias de desarrollo y `qdrant-client` instalado; Ruff sobre los cuatro archivos modificados. La prueba real de Qdrant se omite si el paquete opcional no está instalado.
