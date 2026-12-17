.PHONY: install features train app test

install:
	uv sync

features:
	uv run python -m src.features

train:
	uv run python -m src.train

app:
	uv run streamlit run app/streamlit_app.py

test:
	uv run pytest
