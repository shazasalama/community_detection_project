# Community detection: Leiden vs Louvain vs Label Propagation (course topic 8)
`pip install -r requirements.txt && make all` regenerates every table, figure and the paper PDF (needs g++, pdflatex, internet for the 4 real graphs from GitHub).
- `src/community.cpp` own C++17 Louvain and LPA (textbook baselines), `src/configs.py` tuning grids, `src/tune.py` tuning on TRAINING instances only,
  `src/evaluate.py` held-out evaluation (7 reps), `src/ablation*.py`, `src/stats.py` Holm-corrected Wilcoxon tests on independent LFR graphs, `src/test_correctness.py` 24 checks.
- Seeds: training LFR 101-105, held-out 201-215 (mu=0.3) and 301-315 (mu=0.5), series 7+n; run seeds 1000+rep; tuning seeds 5000+rep.
- Paper: `paper/paper.tex` (LIPIcs class included), `paper/paper.pdf`.
See the paper's Limitations section for what the study does not show.
