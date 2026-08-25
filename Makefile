# InferaGate — atajos de desarrollo y operación
.PHONY: up down test lint typecheck migrate bench canary load logs seed

# Levanta el stack base (añade PROFILES="--profile semantic --profile gpu" si procede)
up:
	docker compose $(PROFILES) up -d --build

down:
	docker compose --profile semantic --profile gpu down

test:
	pytest

lint:
	ruff check src tests scripts benchmarks

typecheck:
	mypy src

# Aplica las migraciones pendientes (usa IG_DATABASE_URL del entorno/.env)
migrate:
	alembic upgrade head

# Benchmark TTFT/TPS contra el gateway local (exporta IG_KEY con tu clave)
bench:
	python benchmarks/bench.py --base-url http://localhost:8000 \
		--api-key $(IG_KEY) --model cheap --n 10 --concurrency 2

# Evals canarias contra el gateway local
canary:
	python -m inferagate.evals.canary_runner --base-url http://localhost:8000 \
		--api-key $(IG_KEY) --alias cheap --report canary_report.md

# Test de carga k6 dockerizado (BASE_URL e IG_KEY exportadas)
load:
	docker run --rm -i --network host \
		-e BASE_URL=$${BASE_URL:-http://localhost:8000} -e IG_KEY=$(IG_KEY) \
		-v $(PWD)/load:/scripts grafana/k6 run /scripts/k6_chat.js

logs:
	docker compose logs -f gateway

# Crea la clave demo y muestra curls listos
seed:
	python scripts/seed_demo.py
