PY ?= python3
export PYTHONPATH := src:.

.PHONY: run test bench docker-run docker-test

run:            ## end-to-end: price sample book, curve/Z-spread, demand elasticity, 1M-bond benchmark (~15 s)
	$(PY) -m bondengine --bench-n 1000000

test:           ## unit + edge-case + invariant suite (~20 s)
	$(PY) -m unittest discover -s tests -t . -v

bench:
	$(PY) -m bondengine --bench-n 5000000

docker-run:
	docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine

docker-test:
	docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine python -m unittest discover -s tests -t .
