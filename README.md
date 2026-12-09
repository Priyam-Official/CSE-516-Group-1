# Interpretable Risk-Factor Dependency Modeling for Lung Cancer Prediction Using Probabilistic Graphical Models

[![Course](https://img.shields.io/badge/Course-CSE%20516%20%7C%20Applied%20AI-blue)]()
[![Language](https://img.shields.io/badge/Language-Python-3776AB?logo=python&logoColor=white)]()
[![Methods](https://img.shields.io/badge/Methods-PC%20Algorithm%20%7C%20Bayesian%20Networks-purple)]()

A research-oriented implementation of **Probabilistic Graphical Models (PGMs)** for modelling dependencies among lung-cancer survey variables. The project learns a conditional-independence structure using the **PC algorithm**, constructs a **Bayesian Network (BN)**, performs exact posterior inference, and evaluates the resulting model against conventional machine-learning baselines.

> **Important:** This is an academic research project based on a small, observational, self-reported survey dataset. It is not a clinically validated diagnostic system and must not be used to diagnose, screen, or make treatment decisions.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Research Objectives](#research-objectives)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Models and Evaluation](#models-and-evaluation)
- [Key Results](#key-results)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the Experiments](#running-the-experiments)
- [Understanding the Outputs](#understanding-the-outputs)
- [Reproducibility and Configuration](#reproducibility-and-configuration)
- [Limitations](#limitations)
- [Milestones and Documentation](#milestones-and-documentation)
- [Team](#team)
- [References](#references)

---

## Project Overview

Traditional discriminative classifiers estimate an outcome from a fixed set of input features. While effective for prediction, they do not directly expose the dependency structure among the input variables or naturally support posterior queries when only part of the evidence is available.

This project investigates the use of PGMs to represent relationships among demographic, behavioural, and symptom-related variables in a lung-cancer survey. The central model is a PC-learned Bayesian Network that represents a joint probability distribution over the observed variables.

The project evaluates two distinct capabilities:

1. **Predictive modelling:** estimating the probability of the `LUNG_CANCER` target and comparing the BN with conventional classifiers.
2. **Partial-evidence inference:** estimating the posterior probability of the target when only a subset of the input variables is observed, by marginalizing variables for which evidence is unavailable.

The work is organized across four course milestones (M1–M4), progressing from project scoping and pipeline development to repeated evaluation, robustness analysis, and additional inference validation.

## Research Objectives

- Learn a dependency structure among lung-cancer survey variables using conditional-independence testing.
- Convert the learned structure into a directed acyclic graph suitable for Bayesian Network parameterization.
- Estimate conditional probability tables (CPTs) using Dirichlet smoothing.
- Implement exact inference using variable elimination.
- Compare the BN against Logistic Regression, an RBF-kernel Support Vector Machine, and a Multi-Layer Perceptron.
- Evaluate discrimination, class-specific performance, probability quality, calibration, structural stability, and robustness.
- Examine whether exact marginalization provides a useful alternative to imputing missing evidence.

## Dataset

**Source:** [Lung Cancer Survey Dataset – Kaggle](https://www.kaggle.com/datasets/nancyalaswad90/lung-cancer)

The repository includes a copy at `Dataset/survey lung cancer.csv`.

| Property | Value |
|---|---:|
| Original observations | 309 |
| Variables | 16 |
| Input variables | 15 |
| Target variable | `LUNG_CANCER` |
| Exact duplicate rows removed | 33 |
| Observations after de-duplication | 276 |
| `YES` target records | 238 |
| `NO` target records | 38 |
| Age range | 21–87 |

The input variables cover gender, age, smoking, yellow fingers, anxiety, peer pressure, chronic disease, fatigue, allergy, wheezing, alcohol consumption, coughing, shortness of breath, swallowing difficulty, and chest pain.

### Preprocessing

The implementation performs the following operations:

- Normalizes column names, including whitespace and aliases in the source CSV.
- Encodes `GENDER` as a binary variable.
- Encodes `LUNG_CANCER` as `YES = 1` and `NO = 0`.
- Encodes the binary survey responses into integer categories.
- Converts `AGE` to numeric values.
- Removes exact duplicate records before model evaluation.
- Places `LUNG_CANCER` last in the variable ordering used by the BN implementation.
- Discretizes `AGE` into three bins for the discrete Bayesian Network.

For cross-validation experiments, age discretization boundaries for the BN are learned from the training fold and then applied to the corresponding test fold. The discriminative baselines use a training-fold preprocessing pipeline with median imputation and standardization for `AGE`; the encoded binary inputs are passed through.

The target is imbalanced: approximately 86.2% of the de-duplicated records are `YES`. Consequently, accuracy alone is not a sufficient measure of model quality.

## Methodology

### 1. Conditional-Independence Structure Learning

The PC algorithm is used to estimate an undirected dependency skeleton.

- Conditional-independence tests use the likelihood-ratio **G-test**.
- The default significance level is `alpha = 0.05`.
- The maximum conditioning-set size is `3`.
- The algorithm removes an edge when the conditional-independence test supports independence at the selected significance level.
- Separating sets are retained for subsequent edge orientation.

The implementation then applies collider orientation and Meek orientation rules to obtain a CPDAG. A deterministic acyclic extension is constructed for Bayesian Network parameterization.

The learned graph is an observational dependency representation. Its directed edges must not be interpreted as established causal effects.

### 2. Protected-Edge Variant

Alongside the plain PC model, the experiments include a protected-edge variant that retains four pre-specified relationships involving `SMOKING`:

- `SMOKING` — `WHEEZING`
- `SMOKING` — `COUGHING`
- `SMOKING` — `YELLOW_FINGERS`
- `SMOKING` — `CHRONIC_DISEASE`

These constraints are a modelling choice motivated by domain considerations and are explicitly distinguished from edges selected solely by the conditional-independence procedure. The project evaluates whether retaining these relationships changes predictive performance.

### 3. Bayesian Network Parameter Learning

After obtaining a DAG, the implementation estimates a CPT for each node conditioned on its parent configuration.

- The network uses discrete variables.
- `AGE` has three states after discretization.
- The remaining variables are binary.
- CPTs use Dirichlet smoothing with a default prior parameter of `1.0`.

### 4. Exact Inference

The BN supports posterior queries of the form:

\[
P(\texttt{LUNG\_CANCER}\mid E=e)
\]

where \(E\) can contain any observed subset of the input variables.

Exact inference is implemented using **variable elimination**. The implementation also provides brute-force posterior enumeration, which is used as an independent correctness check for the variable-elimination results.

When an input variable is unobserved, it can be marginalized out of the posterior calculation rather than being assigned an imputed value.

### 5. Additional Analysis

Across the milestones, the repository includes experiments for:

- Repeated stratified cross-validation.
- Protected-edge ablation.
- Significance-level (`alpha`) sensitivity.
- Bootstrap edge stability.
- Structure learning at different sample sizes.
- Graphical Lasso comparison.
- Test-time missingness and feature-noise robustness.
- Confusion-matrix and error analysis.
- Inference runtime and numerical agreement with brute-force enumeration.
- Held-out joint negative log-likelihood.
- Exact marginalization versus train-statistic imputation under simulated missing evidence.
- Paired statistical comparisons with Holm adjustment.

---

## Models and Evaluation

### Predictive Models

The M3/M4 predictive evaluation compares the following models using the same repeated stratified folds:

| Model | Configuration |
|---|---|
| Logistic Regression | Balanced class weights; maximum 3,000 iterations |
| SVM (RBF) | RBF kernel; `C = 1.0`; balanced class weights; probability estimates |
| Neural Network (MLP) | Hidden layers `(32, 16)`; `alpha = 0.01`; early stopping |
| PC-learned Bayesian Network (plain) | PC structure learning without protected edges |
| PC-learned Bayesian Network (protected) | PC structure learning with four protected `SMOKING` edges |

No claim is made that the MLP represents the Neural Graphical Models (NGMs) discussed in the reference literature. An NGM implementation is not included in this repository.

### Cross-Validation Protocol

The principal predictive comparison uses:

- **5-fold stratified cross-validation**
- **5 repeats**
- **Random seed: `516`**
- Identical data splits across the compared models
- Training-fold-only fitting of learned preprocessing and BN structure/parameters

Out-of-fold predictions are pooled within each repeat. The reported mean and standard deviation are calculated across the five repeat-level observations. The reports also include 95% t-intervals.

### Evaluation Metrics

| Metric | Interpretation | Preferred direction |
|---|---|---|
| AUROC | Ranking/discrimination across thresholds | Higher |
| AUPRC | Precision-recall performance | Higher |
| F1 (NO) | F1 score for the `NO` class at threshold 0.5 | Higher |
| Brier score | Mean squared probability error | Lower |
| Log-loss | Penalized probabilistic prediction error | Lower |
| ECE | Expected calibration error using 10 equal-width bins | Lower |
| Accuracy | Fraction of correctly classified observations | Higher |

`F1 (NO)` is specifically calculated with `NO` as the positive label and a probability threshold of `0.5`. The threshold is not optimized in the reported primary comparison.

### Statistical Analysis

Paired comparisons are performed over repeat-level metrics using paired t-tests and Wilcoxon signed-rank tests. The M4 extension recomputes paired comparisons and applies Holm adjustment to Wilcoxon p-values within each reference-model/metric family.

These tests are exploratory. Repeated cross-validation reuses the same 276 observations; the five repeats are not five independent external datasets. With only five paired observations, the smallest attainable two-sided Wilcoxon signed-rank p-value is `0.0625`.

---

## Key Results

The following values are reported by the M3/M4 project reports for the repeated 5-fold, 5-repeat evaluation. Values are mean ± standard deviation across the five repeats.

| Model | AUROC ↑ | AUPRC ↑ | F1 (NO) ↑ | Brier ↓ | Log-loss ↓ | ECE ↓ | Accuracy ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | **0.938 ± 0.009** | **0.990 ± 0.002** | **0.623 ± 0.027** | 0.091 ± 0.005 | 0.301 ± 0.013 | 0.118 ± 0.003 | 0.864 ± 0.008 |
| SVM (RBF) | 0.912 ± 0.020 | 0.984 ± 0.005 | 0.508 ± 0.072 | **0.079 ± 0.005** | **0.253 ± 0.016** | 0.052 ± 0.011 | **0.882 ± 0.011** |
| PC-BN (plain) | 0.822 ± 0.008 | 0.967 ± 0.003 | 0.187 ± 0.080 | 0.099 ± 0.004 | 0.316 ± 0.010 | 0.043 ± 0.005 | 0.854 ± 0.015 |
| PC-BN (protected) | 0.820 ± 0.009 | 0.967 ± 0.003 | 0.170 ± 0.080 | 0.100 ± 0.003 | 0.317 ± 0.010 | **0.040 ± 0.006** | 0.854 ± 0.008 |
| Neural Network (MLP) | 0.566 ± 0.127 | 0.883 ± 0.051 | 0.085 ± 0.121 | 0.191 ± 0.021 | 0.572 ± 0.045 | 0.268 ± 0.034 | 0.843 ± 0.015 |

### Interpretation

- Logistic Regression achieves the highest AUROC, AUPRC, and `F1 (NO)` in the reported comparison.
- The RBF-SVM achieves the lowest Brier score and log-loss, and the highest accuracy.
- The plain PC-BN achieves the lowest ECE among the compared models, but its Brier score and log-loss are not the best.
- The BN has substantially weaker `NO`-class detection at the default threshold of 0.5.
- The protected-edge variant does not show a measurable predictive improvement over the plain PC-BN.
- The results do not establish that a PGM is a better classifier than the discriminative baselines. The principal contribution of the BN is its explicit dependency representation and ability to answer exact posterior queries under partial evidence.

### Structural and Inference Findings

The M3 report records 18 edges among 16 nodes for the plain full-data PC skeleton at `alpha = 0.05`; the protected variant contains 22 edges. The learned structure changes with the significance threshold and sample size, and bootstrap analysis indicates that not all edges are equally stable.

The M4 report validates variable elimination against brute-force enumeration for evidence sizes from zero through fifteen. The maximum reported absolute posterior difference is approximately `1.11 × 10^-16`, consistent with numerical floating-point precision.

The supplementary M4 missing-evidence comparison uses one stratified 80/20 holdout. It compares exact BN marginalization over unobserved features with imputation based on training-set statistics at 10% and 20% simulated missingness. These are supplementary, single-split results and should not be confused with the repeated cross-validation estimates.

For full interpretation, assumptions, confidence intervals, figures, and caveats, consult the milestone reports in the repository.

---

## Repository Structure

```text
CSE-516-Group-1/
│
├── Base_Paper/
│   └── PGM _paper.pdf
│
├── Dataset/
│   └── survey lung cancer.csv
│
├── G1_Project Summary_Done/
│   └── G1_Project Summary_Done.pdf
│
├── M1/
│   ├── Readme.md
│   ├── Report/
│   └── Video_and_PPT/
│
├── M2/
│   ├── Code/
│   │   └── Code.py
│   ├── Report/
│   ├── Results/
│   └── Video/
│
├── M3/
│   ├── code/
│   │   ├── code_M2.py
│   │   ├── code_M3.py
│   │   ├── data/
│   │   └── results_m3/
│   └── report/
│
├── M4/
│   ├── Code/
│   │   ├── Code.py
│   │   ├── config.py
│   │   ├── main.py
│   │   ├── m3_experiments.py
│   │   └── m4_experiments.py
│   ├── Results/
│   │   ├── M3/
│   │   └── M4/
│   │       └── Statistical_Analysis/
│   ├── Report/
│   └── Video and PPT/
│
├── M4_Updated/
│   ├── M4_G1_Report.pdf
│   └── M4_G1_Report.tex
│
└── README.md
```

The repository retains milestone-specific code, reports, presentations, and generated result artifacts. Some milestone folders contain their own copies of the dataset and experiment outputs.

---

## Requirements

The Python experiment scripts use the following libraries:

- Python 3.10 or later
- NumPy
- pandas
- SciPy
- scikit-learn
- Matplotlib
- NetworkX

The repository does not currently provide a pinned `requirements.txt`; the commands below install the required packages directly.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Priyam-Official/CSE-516-Group-1.git
cd CSE-516-Group-1
```

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy scikit-learn matplotlib networkx
```

---

## Running the Experiments

The M3 and M4 experiment scripts are the most complete evaluation pipeline in the repository. The following commands run the scripts directly and pass the dataset and output locations explicitly.

### M3: Repeated-CV and robustness experiments

From the repository root:

```bash
python M4/Code/m3_experiments.py \
  --data "Dataset/survey lung cancer.csv" \
  --out "M4/Results/M3" \
  --seed 516 \
  --folds 5 \
  --repeats 5 \
  --bootstrap 100 \
  --alpha 0.05 \
  --max-cond 3
```

On Windows PowerShell, the same command can be entered on one line:

```powershell
python M4\Code\m3_experiments.py --data "Dataset\survey lung cancer.csv" --out "M4\Results\M3" --seed 516 --folds 5 --repeats 5 --bootstrap 100 --alpha 0.05 --max-cond 3
```

### M4: Additional inference and statistical analysis

Run M3 first so that `repeat_level_metrics.csv` exists. Then run:

```bash
python M4/Code/m4_experiments.py \
  --data "Dataset/survey lung cancer.csv" \
  --m3-results "M4/Results/M3" \
  --out "M4/Results/M4/Statistical_Analysis" \
  --seed 516 \
  --alpha 0.05 \
  --max-cond 3 \
  --queries-per-size 3
```

PowerShell one-line equivalent:

```powershell
python M4\Code\m4_experiments.py --data "Dataset\survey lung cancer.csv" --m3-results "M4\Results\M3" --out "M4\Results\M4\Statistical_Analysis" --seed 516 --alpha 0.05 --max-cond 3 --queries-per-size 3
```

### Running a particular milestone implementation

The repository also contains milestone-specific implementations:

- M2 implementation: `M2/Code/Code.py`
- M3 implementation and experiment runner: `M3/code/code_M2.py`, `M3/code/code_M3.py`
- M4 implementation and experiment runners: `M4/Code/Code.py`, `M4/Code/m3_experiments.py`, `M4/Code/m4_experiments.py`

These scripts are retained to preserve the milestone workflow. Their relative paths and expected working directories may differ; inspect the script arguments and run from the appropriate directory when using a milestone-specific copy.

> **Note about `M4/Code/main.py`:** The checked-in entry point currently constructs paths under `M4/Data/` and `M4/Results/`, while the dataset in this repository is under the top-level `Dataset/` directory. The direct M3/M4 commands above pass the actual paths explicitly and avoid relying on those hard-coded defaults. The `main.py` path configuration should be reconciled before using it as the one-command entry point.

---

## Understanding the Outputs

The experiment output directories contain machine-readable tables, configuration files, graph representations, and plots.

### M3 outputs

Typical outputs under `M4/Results/M3/` include:

| Output | Description |
|---|---|
| `kpi_summary_mean_sd_ci95.csv` | Summary of predictive metrics, standard deviations, and confidence intervals |
| `repeat_level_metrics.csv` | Metrics pooled at the repeat level |
| `fold_level_metrics.csv` | Fold-level predictive metrics |
| `out_of_fold_predictions.csv` | Out-of-fold probabilities and ground-truth labels |
| `pc_skeleton_edges.csv` | Edges in the learned PC skeleton |
| `cpdag.json` | Directed and undirected CPDAG edge representation |
| `bn_dag_edges_with_orientation_status.csv` | BN DAG edges and orientation information |
| `pc_alpha_sensitivity.csv` | Sensitivity of the learned structure to alpha |
| `pc_bootstrap_edge_stability.csv` | Bootstrap edge stability results |
| `sample_size_structure_robustness.csv` | Structure behaviour at different sample sizes |
| `robustness_metrics.csv` | Predictive robustness results |
| `graphical_lasso_edges.csv` | Graphical Lasso comparison edges |
| `error_analysis_confusion_matrices.csv` | Confusion-matrix analysis |
| `reproducibility_config.json` | Run configuration and dataset audit metadata |

The output directory also contains plots for KPI comparisons, calibration, graph structure, edge stability, sample-size behaviour, and robustness.

### M4 outputs

Typical outputs under `M4/Results/M4/Statistical_Analysis/` include:

| Output | Description |
|---|---|
| `paired_statistical_tests_recomputed.csv` | Recomputed paired tests with Holm-adjusted Wilcoxon p-values |
| `inference_validation_0_15.csv` | Variable-elimination versus brute-force validation by evidence size |
| `inference_validation_graph.json` | Graph used for the inference validation |
| `heldout_joint_bn_nll.csv` | Joint negative log-likelihood on the supplementary holdout |
| `missing_evidence_marginalization_vs_imputation.csv` | Comparison of exact marginalization and imputation |
| `m4_extension_config.json` | M4 run metadata and methodological notes |

Existing output files in the repository are the results of previously executed runs. Re-running the scripts may replace files in the selected output directory.

---

## Reproducibility and Configuration

The default experiment settings are defined in `M4/Code/config.py`:

| Parameter | Default |
|---|---:|
| Random seed | `516` |
| Cross-validation folds | `5` |
| Cross-validation repeats | `5` |
| Bootstrap runs | `100` |
| PC significance level | `0.05` |
| Maximum conditioning-set size | `3` |
| Dirichlet prior | `1.0` |
| Inference queries per evidence size | `3` |

The experiment runners also expose command-line arguments for the dataset path, output directory, seed, folds, repeats, bootstrap count, PC alpha, conditioning-set size, and inference query count.

For reproducible comparisons, keep the dataset version, random seed, preprocessing, and experiment settings fixed. The JSON configuration files saved with the outputs record key run details.

---

## Limitations

1. **Small dataset:** The final de-duplicated dataset contains 276 observations.
2. **Class imbalance:** Only 38 records belong to the `NO` class, limiting the reliability of minority-class estimates.
3. **Self-reported observational data:** Survey associations do not establish causal relationships.
4. **Structure sensitivity:** PC structure learning depends on the significance threshold, conditioning-set limit, and available sample size.
5. **Protected edges are imposed:** The four protected `SMOKING` relationships are modelling constraints, not purely data-discovered edges.
6. **Exploratory statistical tests:** Repeated cross-validation reuses the same observations, and five repeat-level pairs provide limited statistical power.
7. **Single-holdout M4 extensions:** Joint NLL and missing-evidence comparisons use one stratified 80/20 split and should be treated as supplementary evidence.
8. **No external validation:** The reported results do not demonstrate generalization to independent clinical populations.
9. **Not a clinical tool:** The dataset and models are not sufficient for medical decision-making.
10. **NGM not implemented:** Neural Graphical Models are discussed as related work, but this repository implements a conventional PC-learned Bayesian Network rather than an NGM.

---

## Milestones and Documentation

| Milestone | Focus | Repository contents |
|---|---|---|
| M1 | Problem formulation, motivation, scope, and project plan | `M1/` |
| M2 | Dataset processing, PC structure learning, BN construction, and preliminary evaluation | `M2/` |
| M3 | Repeated evaluation, model comparison, calibration, robustness, and structural analysis | `M3/` |
| M4 | Final evaluation, exact-inference validation, joint NLL, and missing-evidence analysis | `M4/`, `M4_Updated/` |

Reports, presentations, and video-link text files are stored with their respective milestone directories. The consolidated final report is available in `M4_Updated/M4_G1_Report.pdf`.

---

## Team

**Team:** G1 — Group 1  
**Course:** CSE 516 — Applied AI  
**Institution:** Ahmedabad University

### Students

- **Rushin Modi** — [@Rushin-Mod](https://github.com/Rushin-Mod)
- **Priyam Modi** — [@Priyam-Official](https://github.com/Priyam-Official)
- **Jash Odedara** — [@JashOd-30](https://github.com/JashOd-30)

### Mentors

- **Dr. Dhaval K. Patel**
- **Kashish Shah**

---

## References

1. H. Shrivastava and U. Chajewska, “Neural Graphical Models,” *arXiv:2210.00453*, 2022. [https://arxiv.org/abs/2210.00453](https://arxiv.org/abs/2210.00453)
2. N. Alaswad, “Lung Cancer Dataset,” Kaggle. [https://www.kaggle.com/datasets/nancyalaswad90/lung-cancer](https://www.kaggle.com/datasets/nancyalaswad90/lung-cancer)

---

## License

No explicit license file was present in the inspected repository. Unless a license is added by the project owners, the repository should be treated as **all rights reserved**; do not assume that reuse, redistribution, or modification is permitted.