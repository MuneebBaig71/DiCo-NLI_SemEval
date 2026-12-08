# DiCo-NLI (SemEval-2027 Task 2): Assignments 1–3

CS-878 Deep Learning, Track 1 (English). Group 1: Muhammad Muneeb Baig, Syed Kamran Ali Shah, Kashaf Ali Haroon.

## Assignment 3: Experiments, Analysis and Research Paper

- **Paper:** `report_a3/main.pdf` (LaTeX `report_a3/main.tex`, BibTeX `report_a3/references.bib`).
- **Results:** `results_exp/` (new runs and analysis) and `results_a2/` (frozen A2 runs). `results_exp/MANIFEST.md` maps every number in the paper to a file.
- **Final system:** E3 (NLI-pretrained DeBERTa-v3-large) + M1 (DeBERTa-v3-base) probability ensemble, struct_full decoding, chosen on validation only. Dev: W-F1 0.939, SoftCons 1.0, HardCons 0.928. Without the dataset-specific structural rules (symmetric decoding): W-F1 0.855, HardCons 0.884. Final paper: `report_a3/main.pdf` (git tag `v5-final`).
- **Training runs on Colab (T4):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MuneebBaig71/DiCo-NLI_SemEval/blob/main/a3_experiments_colab.ipynb)

### Demo (presentation)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MuneebBaig71/DiCo-NLI_SemEval/blob/main/demo_colab.ipynb) `demo_colab.ipynb`, helpers in `src/demo.py`.

- **Part A, live:** one E1 model (trained once, ~3.5 min on a T4, then loaded from Drive) scores any two typed phrases in both directions, with argmax and symmetric decoding only. The structural rules are not applied to typed pairs, which have no dataset `pair_id`.
- **Part B, final system:** the E3+M1 ensemble on real dev pairs from the saved probabilities (no GPU), under argmax, symmetric and struct_full.
- **Kaggle:** `demo_kaggle.ipynb` is the same demo for Kaggle (Settings: GPU T4 x2, Internet on). The model is saved under `/kaggle/working/DiCo_demo`; to reuse it in a later session, save a version and attach its output as input.
- **Fallback:** the notebook saves everything it prints to `MyDrive/DiCo_demo/demo_fallback.txt`; Part B's output is also committed in `demo_fallback/part_b_final_system.txt`.

### Reproducing the paper

Everything in the paper except the training itself runs on a CPU in a few minutes from the saved probabilities. Run from the repo root, in this order:

| Step | Command | Needs | Output | Time |
|---|---|---|---|---|
| 1. Train A2 systems M0–M3 | `a2_colab.ipynb` | T4 GPU | `results_a2/predictions/`, `results_a2/runs/` | ~40 min |
| 2. Train E1, E3 (and E2) | `a3_experiments_colab.ipynb`, cells 1–3 (and 6) | T4 GPU | `results_exp/predictions/`, `results_exp/runs/` | ~40 min (+30 for E2) |
| 3. Frozen-encoder probe | cell 5, or `python 11_frozen_probe.py --large` then `python 12_frozen_analysis.py` | T4 GPU | `results_exp/predictions/F_*`, `results_exp/analysis/frozen_probe_*.csv` | ~8 min |
| 4. Summary over systems and ensembles | `python 08_exp_summary.py results_exp results_a2` | CPU | `results_exp/exp_summary.csv`, `exp_ensembles.csv` | <1 min |
| 5. Final-system tie-break (validation only) | `python 10_tiebreak.py` | CPU | `results_exp/analysis/tiebreak.csv`; prints `selected: E3+M1` | seconds |
| 6. Bootstrap, per-class, error types, final errors | `python 09_a3_analysis.py` | CPU | `results_exp/analysis/*.csv`; asserts local metrics equal the official scorer | ~5 min |
| 7. Subset analysis | `python 13_subgroups.py` | CPU | `results_exp/analysis/subgroups_a3.csv` | seconds |
| 7b. Multiple comparisons | `python 12_frozen_analysis.py` then `python 14_multiplicity.py` | CPU | `results_exp/analysis/multiplicity.csv` | <1 min |
| 8. Paper | `cd report_a3 && latexmk -pdf main.tex` | LaTeX | `report_a3/main.pdf` | – |

Steps 1–3 are already done: their outputs are committed, so steps 4–8 can be run directly after cloning.

**Environment.** Training: Colab, Python 3.13, PyTorch 2.14.1, Transformers 5.22.1, scikit-learn 1.6.1, NVIDIA T4 (16 GB), fp32. Analysis: any Python ≥3.10 with `requirements.txt`. If DeBERTa's tokenizer fails with "incompatible Protobuf Gencode/Runtime versions", run notebook cell 4b (`pip install -U protobuf sentencepiece`) and restart the session.

**Data and splits.** `data/` holds the organisers' Track 1–4 files unchanged. The train/dev split is the organisers'. The validation split is made inside `src/train_a2.py` (`group_split`, 10% of train grouped by `pair_id`, seed 2027), so it is identical for every run and needs no extra file.

**Checkpoints.** Model weights are not saved or redistributed (0.7–1.7 GB each); see `results_exp/MANIFEST.md`. All reported numbers are reproducible from the committed probabilities, and the weights by retraining from the public Hugging Face checkpoints.

| A3 file | What it does |
|---|---|
| `09_a3_analysis.py` | Paired cluster bootstrap, CIs, joint vs symmetric decoding, per-class P/R/F1, error types, final-system errors |
| `10_tiebreak.py` | Validation-only tie-break among the tied ensembles |
| `11_frozen_probe.py`, `12_frozen_analysis.py` | Frozen-encoder probe (generic vs NLI-pretrained DeBERTa-v3) and its bootstrap |
| `13_subgroups.py` | Accuracy and W-F1 by subset (paired/single rows, length, overlap) |
| `14_multiplicity.py` | Two-sided bootstrap p-values and Holm correction over the paper's 38 tests |
| `15_overlap_softcons.py` | Train-dev text overlap sensitivity; SoftCons/HardCons for every system and rule (appendix) |
| `docs/reference_sheet.pdf` | One-page sheet: every headline number, its meaning and its source |
| `a3_experiments_colab.ipynb` | Training driver for E1–E3, frozen probe, E2 collapse check |
| `demo_colab.ipynb`, `src/demo.py` | Presentation demo: live E1 model and the final system on dev |


## Assignment 2: Proposed Approach and Experimental Design

- **Report:** `report_a2/main.pdf` (LaTeX source `report_a2/main.tex`, `report_a2/references.bib`).
- **Results:** `results_a2/`. `results_a2/MANIFEST.md` maps every reported number to its configuration and files.
- **Run everything on Colab (T4 GPU):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MuneebBaig71/DiCo-NLI_SemEval/blob/main/a2_colab.ipynb)

| File | What it does |
|---|---|
| `src/train_a2.py` | Pair-aware fine-tuning (DeBERTa-v3 / RoBERTa), consistency loss, Neg weighting, validation-based epoch selection, checkpoint save/load |
| `src/decoding.py` | Decoding rules: argmax, symmetric, struct_pair, struct_full |
| `06_decoding_experiments.py` | Scores every saved run under every decoding rule with the official scorer |
| `07_a2_analysis.py` | Paired cluster bootstrap CIs, subgroup accuracy, per-class P/R/F1, confusion matrices (`results_a2/analysis/`) |
| `a2_colab.ipynb` | Training runs (M0-M3, seeds 13/42/87), scoring, Codabench submission file, checkpoint check |
| `multilingual/` | Single-seed pilot for Tracks 2-4 (reported as preliminary in the A3 paper) |

Best tested system (dev, development phase): M3 three-seed ensemble with struct_full decoding, W-F1 0.936, SoftCons 1.0, HardCons 0.924 (Codabench submission 1042178). The struct rules rely on a property of the released train/dev data; see the report.

## Assignment 1

Task formulation, selective EDA and baselines.

All scores are on the official dev split, computed with the organizers' official scorer.

## Report

- `report/G1_DL_report.pdf` is the submitted report.
- `report/main.tex` and `report/references.bib` are the LaTeX source (Overleaf, BibTeX). The figures are in `report/figures/`.
- `results_v2/eda_plots.pdf` is the EDA plots PDF submitted with the report.

The numbers in the report come from `results_v2/`.

## How to run

The environment is managed with [uv](https://docs.astral.sh/uv/) (Python 3.12). A `requirements.txt` is also provided.

```bash
uv sync
uv run python -m spacy download en_core_web_sm
```

The full pipeline is in **`assignment1_dico_nli_v2.ipynb`**: data checks, EDA, classical baselines, BERT/RoBERTa fine-tuning with 3 seeds (13, 42, 87), the results table and error analysis. Outputs are written to `results_v2/`.

- `RUN_TRANSFORMERS = False` in the first cell gives a quick run (about 1 minute) without fine-tuning.
- `assignment1_dico_nli_v2_colab.ipynb` is the same notebook set up for Colab (CUDA):

  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MuneebBaig71/DiCo-NLI_SemEval/blob/main/assignment1_dico_nli_v2_colab.ipynb)

The individual steps are also available as scripts, run from the repo root:

| Script | What it does |
|---|---|
| `02_eda.py` | Dataset checks and EDA, writes `eda_plots.pdf` and `eda_stats.txt` |
| `01_classical_baselines.py` | Majority, length-only, overlap-only, engineered-feature, TF-IDF and TF-IDF + feature LR baselines |
| `04_error_analysis.py` | Confusion matrices, error categories and error samples for prediction files |
| `05_results_table.py` | Combines all scores into a CSV and a LaTeX table |

The fine-tuning step runs inside the notebook. `notebooks/03_finetune_transformers_colab.ipynb` is a standalone Colab version of it.

### Multilingual pilot (Tracks 2–4)

Pilot runs on Spanish, Basque and mixed-language pairs with mDeBERTa-v3-base. Code and details are in [`multilingual/`](multilingual/README.md):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MuneebBaig71/DiCo-NLI_SemEval/blob/main/multilingual/multilingual_colab.ipynb)

## Layout

```
assignment1_dico_nli_v2.ipynb         Main notebook (3 seeds), results in results_v2/
assignment1_dico_nli_v2_colab.ipynb   Same notebook, set up for Colab
assignment1_dico_nli.ipynb            First version (1 seed), results in results/
01_ ... 05_*.py                       Individual pipeline steps as scripts
src/data.py                           Data loading, prediction writing, official scoring
src/features.py                       Hand-crafted pair features (EDA and feature baseline)
data/                                 Track 1-4 train/dev CSVs (unchanged from the organizers' repo)
multilingual/                         Multilingual pilot (Tracks 2-4): code and Colab notebook
evaluation_functions/                 Official scorer (unchanged from the organizers' repo)
literature/                           Task proposal, pilot paper, BibTeX
results_v2/                           Final results used in the A1 report
results_a2/, results_exp/             A2 runs; A3 runs and analysis
report_a2/, report_a3/                A2 report; A3 paper
results/                              First run (1 seed), kept for reference
report/                               Submitted report, LaTeX source and figures
```

`results/` holds the first single-seed run. It includes a DeBERTa-v3 run whose loss went to NaN on Apple MPS, so the model collapsed (W-F1 0.110). That is why DeBERTa-v3 is not among the reported models.

## Design choices

- **No re-splitting.** The organizers' split is grouped by `pair_id`, so a pair and its flipped copy never end up on different sides of train/dev.
- **Directional features.** FORWARD and BACKWARD differ only in direction, so symmetric features such as Jaccard cannot separate them. We add signed length difference and one-sided containment/coverage.
- **Shortcut probes.** Length-only and overlap-only LRs measure how far shallow cues go.
- **No tuning on dev.** The transformers use fixed hyperparameters (`results_v2/transformer_config.json`) and a fixed number of epochs.
