.PHONY: data test notebook budget compile

data:
	python -m cforge.data.build --out data/v1 --n-per-trait 250 --seed 0

test:
	python -m pytest -q

compile:
	python -m compileall -q cforge scripts

notebook:
	python scripts/make_notebook.py

budget:
	python -m cforge.analysis.cost
