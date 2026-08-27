PY := ./.venv/Scripts/python.exe

.PHONY: help setup data features pretrain probes ablation all test console demo clean

help:
	@echo "make setup     create .venv and install dependencies"
	@echo "make data      capture the webhook stream (gateway + receiver + driver)"
	@echo "make features  webhook stream -> point-in-time feature rows"
	@echo "make pretrain  masked-feature pretraining, then freeze the encoder"
	@echo "make probes    train every built-in probe, report held-out metrics"
	@echo "make ablation  frozen encoder vs raw features vs gradient boosting"
	@echo "make all       data -> features -> pretrain -> probes -> ablation"
	@echo "make console   launch the risk console at http://127.0.0.1:8500"
	@echo "make test      run the test suite (leakage tests included)"

setup:
	py -3.12 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -r requirements.txt
	cp -n .env.example .env || true

data:
	$(PY) -m kavach.ingest.capture --fresh

features:
	$(PY) -m kavach.data.featurize

pretrain:
	$(PY) -m kavach.model.pretrain

probes:
	$(PY) -m kavach.probes.train_all

ablation:
	$(PY) -m kavach.eval.ablation

all: data features pretrain probes ablation

console:
	$(PY) -m kavach.serve

# Kept as an alias: `make demo` is muscle memory from the Streamlit build.
demo: console

test:
	$(PY) -m pytest

clean:
	rm -f data/raw/*.jsonl data/processed/*.parquet data/decisions.db
	rm -f artifacts/*.pt artifacts/*.json artifacts/*.npz
	rm -rf artifacts/probes
