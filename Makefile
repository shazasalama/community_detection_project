# One command: `make all`  (needs python3.12, g++, pdflatex; ~12 min on one core)
PY=python3
all: community data tests tune eval ablation stats paper
community: src/community.cpp
	g++ -O3 -std=c++17 -o community src/community.cpp
data:
	$(PY) src/prepare_data.py
tests: community data
	$(PY) src/test_correctness.py | tee results/test_log.txt
tune: tests
	$(PY) src/tune.py
eval: tune
	$(PY) src/evaluate.py real && $(PY) src/evaluate.py lfrheld && $(PY) src/evaluate.py lfrmu
	for n in 1000 2000 5000 10000 20000 50000 100000 200000; do $(PY) src/evaluate.py lfrsize lfrsize_n$$n; done
ablation: eval
	$(PY) src/ablation.py && $(PY) src/ablation_lpa.py
stats: ablation
	$(PY) src/stats.py > results/stats_log.txt
paper: stats
	cd paper && pdflatex -interaction=nonstopmode paper.tex >/dev/null && pdflatex -interaction=nonstopmode paper.tex >/dev/null && pdfinfo paper.pdf | grep Pages
.PHONY: all community data tests tune eval ablation stats paper
