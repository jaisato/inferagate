# Validación de correcciones

157 pruebas. Las peticiones multimodales y los mensajes con metadatos de herramientas omiten ambas cachés de texto para evitar respuestas de otra petición. Las entradas Redis no UTF-8 o JSON no objeto se tratan como fallos de caché.

Ejecutar `PYTHONPATH=src python -m pytest -q` con las dependencias de desarrollo. Se utilizaron los dobles de servicios y muestras locales de las suites; sin inferencia ni APIs de pago.
