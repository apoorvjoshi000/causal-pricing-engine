.PHONY: help install test naive causal hetero optimize backtest report app clean

PY := PYTHONPATH=src python3

help:
	@echo "make install   install dependencies"
	@echo "make test      run the test suite"
	@echo "make causal    naive vs causal (IV + DML) elasticity"
	@echo "make hetero    elasticity by segment"
	@echo "make optimize  profit-maximizing price"
	@echo "make backtest  counterfactual profit on a holdout"
	@echo "make report    run everything + write charts and out/report.json"
	@echo "make app       launch the Streamlit dashboard"

install:
	python3 -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

naive:
	$(PY) -m pricing.cli naive

causal:
	$(PY) -m pricing.cli causal

hetero:
	$(PY) -m pricing.cli hetero

optimize:
	$(PY) -m pricing.cli optimize

backtest:
	$(PY) -m pricing.cli backtest

report:
	$(PY) -m pricing.cli all

app:
	$(PY) -m streamlit run app/pricing.py

clean:
	rm -rf out .pytest_cache **/__pycache__
