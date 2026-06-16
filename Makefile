PKG := picm_mmd
SMOKE := patterns/build/_smoke.toml
MAIN := patterns/build/main.toml

.PHONY: help install dev lint type test smoke docker clean

help:
	@echo "install  install the package"
	@echo "dev      install with development extras"
	@echo "lint     ruff + black + isort checks"
	@echo "type     mypy --strict on $(PKG)"
	@echo "test     run the proofing suite"
	@echo "smoke    two-step training on the smoke pattern"
	@echo "docker   build the container image"
	@echo "clean    remove caches and run artifacts"

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

lint:
	ruff check .
	black --check .
	isort --check-only .

type:
	mypy $(PKG)

test:
	pytest

smoke:
	python -m $(PKG).bench fire --config $(SMOKE) --device cpu --steps 2 --checkpoint runs/smoke.pt

docker:
	docker build -t $(PKG):latest .

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache runs
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
