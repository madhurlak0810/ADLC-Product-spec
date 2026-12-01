.PHONY: install deps test lint run-edge run-gateway compile-basekit

install:
	pip install -e '.[dev]'

deps:
	docker compose up -d

test:
	python -m pytest -q

lint:
	ruff check src tests

run-edge:
	uvicorn adlc.edge.app:app --app-dir src --port 8080 --reload

run-gateway:
	uvicorn adlc.model.gateway.app:app --app-dir src --port 8090 --reload

compile-basekit:
	PYTHONPATH=src python -m adlc.control.basekit.cli examples/base-kit.yaml
