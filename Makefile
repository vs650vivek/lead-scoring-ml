.PHONY: install train serve test lint chart docker

install:
	pip install -e ".[dev]"

train:
	python -m lead_scoring.train --rows 20000 --out artifacts

serve:
	MODEL_PATH=artifacts/model.joblib uvicorn lead_scoring.api:app --reload

test:
	pytest -v

lint:
	ruff check .

chart:
	python scripts/plot_lift.py artifacts/lift_table.csv docs/lift_chart.png

docker:
	docker build -t lead-scoring . && docker run -p 8000:8000 lead-scoring
