.PHONY: install lint typecheck test format data-download train docs

install:
	poetry install --with dev

lint:
	nox -s lint

typecheck:
	nox -s typecheck

test:
	nox -s tests

format:
	nox -s format

data-download:
	poetry run python scripts/data_acquisition/download_dataset.py

train:
	poetry run python scripts/training/train_mobilevit.py --config configs/train/baseline.yaml

docs:
	poetry run python scripts/docs/build_docs.py
