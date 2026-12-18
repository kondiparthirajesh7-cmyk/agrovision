PYTHON ?= python
PIP ?= pip

.PHONY: help install lock lint format test cov eda split train-baseline train-transfer compare evaluate retrain app docker-build docker-run clean

help:
	@echo "AgroVision Makefile Targets:"
	@echo "  install         Install dependencies from requirements.txt"
	@echo "  lock            Pin exact installed package versions to requirements.lock"
	@echo "  lint            Run ruff static checks"
	@echo "  format          Auto-fix lint/import formatting with ruff"
	@echo "  test            Run full pytest suite"
	@echo "  cov             Run pytest with coverage report for data, inference, and memory"
	@echo "  eda             Run Phase 2 EDA and write reports/"
	@echo "  split           Run Phase 3 leakage-free stratified split"
	@echo "  train-baseline  Train Phase 4 baseline 3-block CNN"
	@echo "  train-transfer  Train Phase 5 MobileNetV2 transfer model"
	@echo "  compare         Run Phase 6 baseline vs transfer comparison"
	@echo "  evaluate        Run Phase 7 test evaluation, calibration, and Grad-CAM"
	@echo "  retrain         Run Phase 13 hindsight retraining on approved corrections"
	@echo "  app             Launch Streamlit web application"
	@echo "  docker-build    Build production Docker image"
	@echo "  docker-run      Run containerized Streamlit app with mounted models/ and data/"
	@echo "  clean           Remove local Python caches"

install:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

lock:
	$(PIP) freeze > requirements.lock

lint:
	ruff check .

format:
	ruff check --fix .

test:
	pytest -v

cov:
	pytest --cov=src.data --cov=src.inference --cov=src.memory --cov-report=term-missing

eda:
	$(PYTHON) -m src.data.eda

split:
	$(PYTHON) -m src.data.split

train-baseline:
	$(PYTHON) -m src.training.train --model baseline

train-transfer:
	$(PYTHON) -m src.training.train --model transfer

compare:
	$(PYTHON) -m src.training.tracker

evaluate:
	$(PYTHON) -m src.evaluation.metrics

retrain:
	$(PYTHON) -m src.memory.retrain

app:
	streamlit run app/app.py

docker-build:
	docker build -t agrovision:latest .

docker-run:
	docker run --rm -p 8501:8501 \
		-v "$(PWD)/models:/app/models" \
		-v "$(PWD)/data:/app/data" \
		-v "$(PWD)/corrections:/app/corrections" \
		agrovision:latest

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
