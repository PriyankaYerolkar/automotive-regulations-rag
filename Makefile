PDF ?= data/raw/fmvss_571-208_occupant-crash-protection_2024-09-01.pdf
CHUNKS ?= data/processed/fmvss_571_208_chunks.json

.PHONY: install test lint format parse index app

install:
	uv sync --extra dev --extra app

test:
	uv run pytest

lint:
	uv run ruff check src tests
	uv run black --check src tests

format:
	uv run black src tests
	uv run ruff check --fix src tests

parse:
	uv run regcite-parse $(PDF) --out $(CHUNKS) --inspect 10

index:
	uv run regcite-index $(CHUNKS) --persist data/chroma

app:
	uv run python app.py
