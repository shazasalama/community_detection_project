# Community Detection: Leiden vs Louvain vs Label Propagation

**Course Topic:** 8 — Community Detection

An experimental study comparing Leiden, Louvain, and Label Propagation algorithms in terms of community detection quality, execution time, scalability, and implementation sensitivity.

## Project Overview

This project investigates the performance of three community detection algorithms:

- **Leiden**
- **Louvain**
- **Label Propagation (LPA)**

In addition to the library-based algorithms, the project includes custom C++17 implementations of Louvain and Label Propagation as textbook baselines.

The experimental evaluation uses synthetic LFR benchmark graphs and real-world network datasets. The study separates training instances from held-out evaluation instances to avoid tuning on test data.

## Repository Structure

```text
community-detection-project/
│
├── paper/
│   ├── paper.tex
│   ├── paper.pdf
│   ├── lipics-v2021.cls
│   ├── cc-by.pdf
│   ├── lipics-logo-bw.pdf
│   └── orcid.pdf
│
├── results/
│   ├── ablation.csv
│   ├── ablation_lpa.csv
│   ├── raw_lfrheld.csv
│   ├── raw_lfrmu.csv
│   ├── raw_real.csv
│   ├── table_lfrheld.csv
│   ├── table_real.csv
│   ├── table_scaling.csv
│   ├── table_tuning_effect.csv
│   ├── wilcoxon_holm.csv
│   ├── scaling_slopes.json
│   ├── tuning_raw.csv
│   ├── tuning_summary.csv
│   ├── tuned.json
│   ├── stats_log.txt
│   ├── test_log.txt
│   ├── figures
│   └── generated LaTeX tables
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
```

## Dataset

The project uses two types of network datasets:

1. **Synthetic datasets:** LFR benchmark graphs generated with controlled community structures and mixing parameters.
2. **Real-world datasets:** Four real-world network graphs downloaded automatically from GitHub during execution.

The additional dataset files used in the experiments are available here:

**[Download Dataset]([ADD_GOOGLE_DRIVE_LINK_HERE](https://drive.google.com/file/d/1Yu5YFdiDIaL2ZF7BQcjQe3vDmLBp9IEt/view?usp=sharing])**

Replace the placeholder above with the Google Drive sharing link to the dataset archive.

## Algorithms and Implementation

### Leiden

A community detection algorithm designed to improve community connectivity and partition quality.

### Louvain

A modularity-based community detection algorithm.

### Label Propagation (LPA)

A community detection algorithm that assigns labels based on the labels of neighboring nodes.

### Custom C++ Implementations

The project also provides custom C++17 implementations:

- `src/community.cpp`: Own Louvain and Label Propagation implementations.
- `src/configs.py`: Algorithm configurations and tuning grids.
- `src/common.py`: Shared utilities used by the experimental pipeline.

## Experimental Pipeline

The project is organized into separate stages:

| File | Description |
|---|---|
| `src/prepare_data.py` | Prepares the datasets used in the experiments. |
| `src/tune.py` | Performs parameter tuning using training instances only. |
| `src/evaluate.py` | Evaluates the algorithms on held-out instances using 7 repetitions. |
| `src/ablation.py` | Runs Louvain ablation experiments. |
| `src/ablation_lpa.py` | Runs Label Propagation ablation experiments. |
| `src/stats.py` | Performs statistical analysis using Holm-corrected Wilcoxon tests on independent LFR graphs. |
| `src/test_correctness.py` | Runs 24 correctness checks. |

## Experimental Design and Random Seeds

Fixed random seeds are used to support reproducibility.

| Experiment | Seeds |
|---|---|
| Training LFR | 101–105 |
| Held-out LFR (μ = 0.3) | 201–215 |
| Held-out LFR (μ = 0.5) | 301–315 |
| Scaling series | 7 + n |
| Evaluation runs | 1000 + rep |
| Tuning runs | 5000 + rep |

Parameter tuning is performed on training instances only. Held-out instances are reserved for the final evaluation.

## Requirements

The following tools are required:

- Python 3
- C++17 compiler (`g++`)
- `pdflatex`
- Internet connection to download the four real-world graphs from GitHub

Python dependencies are listed in `requirements.txt`.

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd community-detection-project
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## Running the Experiments

To regenerate all experimental results, tables, figures, and the paper PDF, run:

```bash
make all
```

**Important:** This command regenerates the complete experimental pipeline and may overwrite existing results.

To run the correctness checks separately:

```bash
python src/test_correctness.py
```

The test suite contains 24 correctness checks.

## Results

The `results/` directory contains the outputs of the experiments, including:

- LFR held-out evaluation results.
- Real-world network evaluation results.
- Scaling experiment results.
- Ablation experiment results.
- Parameter tuning results.
- Wilcoxon statistical tests with Holm correction.
- Generated tables and figures.
- Execution logs and scaling statistics.

## Research Paper

The complete research paper is included in the `paper/` directory.

- **PDF:** `paper/paper.pdf`
- **LaTeX source:** `paper/paper.tex`

The paper presents the experimental methodology, results, statistical analysis, and discussion.

Please refer to the **Limitations** section of the paper for what the study does and does not demonstrate.

## Reproducibility

The experiments use fixed random seeds and separate training, tuning, and held-out evaluation instances.

This separation helps prevent data leakage from held-out instances into parameter tuning and supports reproducible comparisons.

## License and Acknowledgments

The paper uses the included LIPIcs document class and its associated files. Please refer to the original licenses and notices included in the `paper/` directory.
