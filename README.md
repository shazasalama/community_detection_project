Community Detection: Leiden vs Louvain vs Label Propagation

Course Topic: 8 — Community Detection

An experimental study comparing community detection algorithms in terms of quality, execution time, scalability, and implementation sensitivity.

Project Overview

This project evaluates three community detection algorithms:

* Leiden
* Louvain
* Label Propagation (LPA)

It also includes custom C++17 implementations of Louvain and Label Propagation as textbook baselines.

The experiments cover synthetic LFR benchmark graphs and real-world network datasets, with separate training and held-out evaluation instances.

Repository Structure

community-detection-project/
│
├── paper/
│   ├── paper.tex
│   ├── paper.pdf
│   └── LIPIcs class and required files
│
├── results/
│   ├── CSV result tables
│   ├── statistical test results
│   ├── figures
│   └── LaTeX tables
│
├── src/
│   ├── community.cpp
│   ├── common.py
│   ├── configs.py
│   ├── prepare_data.py
│   ├── tune.py
│   ├── evaluate.py
│   ├── ablation.py
│   ├── ablation_lpa.py
│   ├── stats.py
│   └── test_correctness.py
│
├── requirements.txt
├── Makefile
├── README.md
└── .gitignore

Dataset

The project uses synthetic LFR benchmark graphs and four real-world network datasets.

The real-world graphs are downloaded automatically from GitHub during execution.

Additional dataset files:

Download Dataset

Replace the link above with the Google Drive sharing link for the dataset archive.

Algorithms and Implementation

* src/community.cpp: Custom C++17 implementations of Louvain and Label Propagation.
* src/configs.py: Algorithm tuning configurations and parameter grids.
* src/tune.py: Parameter tuning using training instances only.
* src/evaluate.py: Held-out evaluation using 7 repetitions.
* src/ablation.py and src/ablation_lpa.py: Ablation experiments.
* src/stats.py: Wilcoxon signed-rank tests with Holm correction on independent LFR graphs.
* src/test_correctness.py: 24 correctness checks.

Experimental Design

The experiments use separate random seeds to maintain reproducibility:

Experiment	Seeds
Training LFR	101–105
Held-out LFR (μ = 0.3)	201–215
Held-out LFR (μ = 0.5)	301–315
Scaling series	7 + n
Evaluation runs	1000 + rep
Tuning runs	5000 + rep

Parameter tuning is performed exclusively on training instances. Held-out instances are reserved for evaluation.

Requirements

* Python 3
* C++17 compiler (g++)
* pdflatex
* Internet connection for downloading the four real-world graphs

Install the Python dependencies:

pip install -r requirements.txt

Running the Project

To regenerate the experimental results, tables, figures, and paper PDF:

make all

Note: This command reruns the complete experimental pipeline and may overwrite existing results.

To run the correctness checks separately:

python src/test_correctness.py

Results and Paper

The results/ directory contains the experimental outputs, including:

* Algorithm performance tables.
* LFR benchmark results.
* Real-world network results.
* Scaling experiments.
* Ablation results.
* Statistical test outputs.
* Experimental figures.

The complete research paper is available here:

* Paper PDF
* LaTeX Source

Please refer to the paper’s Limitations section for the scope and limitations of the study.

Reproducibility

The project uses fixed random seeds and separates training, tuning, and held-out evaluation to support reproducibility and reduce evaluation bias.
