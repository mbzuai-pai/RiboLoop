.PHONY: install smoke test lint format typecheck clean

install:
	python -m pip install -e '.[dev,test]'

smoke:
	pytest tests/smoke --no-cov

test:
	pytest -m "not slow and not gpu"

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

format:
	ruff check --fix src tests scripts
	ruff format src tests scripts

typecheck:
	mypy src

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
