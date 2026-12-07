# Assignment 3 experiment manifest

Every number in the A3 paper (`report_a3/main.pdf`) can be traced to a file listed here.
All scores are recomputed from saved dev probabilities with the organisers' official scorer
(`evaluation_functions/`); `09_a3_analysis.py` asserts that local metrics equal the scorer's.

## Shared setup

Same protocol as Assignment 2 (`results_a2/MANIFEST.md`): Track 1 train minus a 10% validation
split grouped by `pair_id` (`split_seed=2027`, identical for every run), AdamW, 6 epochs, best
epoch by validation argmax W-F1, seeds 13/42/87, fp32, max 64 tokens, 8 pairs per batch.
Dev is never used for training, epoch selection or ensemble selection.

| ID | Starting checkpoint | lr | Loss | Prediction files | Time per run (T4) |
|---|---|---|---|---|---|
| E1 | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (NLI head replaced by a new 4-way head) | 2e-5 | M3 recipe: consistency loss λ=1, Neg weight 2 | `predictions/E1_nli_base_seed{13,42,87}_{dev,dev_probs,val_probs}.csv` | 200 s |
| E3 | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (head replaced) | 1e-5 | M3 recipe | `predictions/E3_nli_large_seed*` | 547 s |
| E2 | `microsoft/deberta-v3-large` | 1e-5 | M3 recipe | `predictions/E2_large_seed*` (run after the final system was fixed; not in the ensemble search) | 533–547 s |
| G  | frozen encoders + logistic regression (`11_frozen_probe.py`) | – | – | `predictions/F_*` | 35–71 s per encoder |

M0–M3 (RoBERTa, DeBERTa-v3-base variants) are the frozen Assignment 2 runs in `results_a2/`.

## Final system

E3 + M1 probability ensemble (6 models), struct_full decoding. Chosen on validation only by
`10_tiebreak.py` (rule: validation W-F1, then validation HardCons, then validation log-loss);
result in `analysis/tiebreak.csv`. Dev: W-F1 0.939, SoftCons 1.0, HardCons 0.928.

## Analysis outputs (`analysis/`)

| File | Produced by | Paper |
|---|---|---|
| `bootstrap_comparisons.csv`, `bootstrap_cis.csv` | `09_a3_analysis.py` (2,000 pair_id cluster resamples, seed 2027) | Table 3 |
| `per_class_prf.csv`, `confusion_final_struct_full.csv` | `09_a3_analysis.py` | Sections 6–7 |
| `decoding_variants.csv` | `09_a3_analysis.py` (joint vs struct_full; both use the pair-structure shortcut) | Table 6, ablation K |
| `argmax_error_types.csv` | `09_a3_analysis.py` | Table 7 |
| `final_errors.csv` | `09_a3_analysis.py` (every wrong row of the final system) | Tables 8–9 |
| `subgroups_a3.csv` | `13_subgroups.py` | Table 5 |
| `tiebreak.csv` | `10_tiebreak.py` | Section 5 |
| `multiplicity.csv` | `14_multiplicity.py` (two-sided bootstrap p, Holm over the 38 tests of Table 3) | Table 3 daggers, Section 5 |
| `overlap_sensitivity.csv` | `15_overlap_softcons.py` (train-dev text overlap: 7 exact / 15 case-insensitive rows; scores without them) | Section 3, threat (8) |
| `softcons_all.csv`, `softcons_table.tex` | `15_overlap_softcons.py` | Appendix Table 11 |
| `../exp_summary.csv`, `../exp_ensembles.csv` | `08_exp_summary.py` (all systems; ensemble search on validation) | Table 2, Section 5 |
| `frozen_probe_results.csv`, `frozen_probe_bootstrap.csv` | `12_frozen_analysis.py` (one fit per encoder: intervals cover dev-pair sampling only) | Table 4, ablation G |

## Checkpoints

Model weights are not saved by default (`save_checkpoint=False`) and are not redistributed
(each is 0.7–1.7 GB). Every reported number is reproducible from the saved probabilities
without a GPU; the weights themselves are reproduced by retraining (about 1.7 GPU-hours, 103 minutes, for all
English runs). All starting checkpoints are public on the Hugging Face Hub.

## p-values

`p_WF1` / `p_Hard` in the bootstrap CSVs are ONE-sided: the share of resamples whose difference
has the opposite sign to the observed one. The paper uses two-sided values (2 × one-sided,
floored at 1/2000) with Holm's correction over all 38 tests, computed by `14_multiplicity.py`.
