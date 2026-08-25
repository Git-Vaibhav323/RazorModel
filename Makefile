PY := ./.venv/Scripts/python.exe

.PHONY: help setup data features pretrain probes all test demo clean

help:
	@echo "make setup     create .venv and install dependencies"
	@echo "make data      capture the webhook stream (gateway + receiver + driver)"
	@echo "make features  webhook stream -> point-in-time feature rows"
	@echo "make pretrain  masked-feature pretraining, then freeze the encoder"
	@echo "make probes    train every built-in probe, report held-out metrics"
	@echo "make all       data -> features -> pretrain -> probes"
	@echo "make demo      launch the Streamlit UI"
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

all: data features pretrain probes

demo:
	$(PY) -m streamlit run kavach/app/streamlit_app.py

test:
	$(PY) -m pytest

clean:
	rm -f data/raw/*.jsonl data/processed/*.parquet
	rm -f artifacts/*.pt artifacts/*.json artifacts/*.npz
	rm -rf artifacts/probes
