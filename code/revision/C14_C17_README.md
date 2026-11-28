# Additional analyses for Reviewer 2, Comments 14 and 17

Input: BBB_Label_Evidence_Reproducibility_v1.0.zip (original, unchanged). Unzip the original release first. Run:

```bash
python run_analysis.py --root /path/to/BBB_Label_Evidence_Reproducibility_v1.0 --out results
```

Dependencies: Python, NumPy, pandas, SciPy, scikit-learn, statsmodels, RDKit. Exact versions and SHA256 input hashes are recorded in `results/analysis_manifest.json`. The original three-run calibration means and all four archived raw PAMPA metrics are verified by assertions. The original SMARTS rule and 62/229 hit distribution and group mean difference are verified against Stage V, and score ranges against Stage IV. Frozen descriptor values are retained. No model retraining or change to original files.

## Comment 14
- `c14_models.csv`: unadjusted and adjusted fragment coefficients, HC3 robust t-based intervals and nominal p-values; Holm-adjusted p-values for the two encoders within each model specification. Unadjusted HC3 p-values are not the original permutation p-values.
- `c14_coefficients.csv`: complete models (continuous descriptors z-standardized with population SD; quadratic model adds squared standardized terms).
- `c14_vif.csv`, `c14_descriptor_by_fragment.csv`: collinearity and descriptive diagnostics.
- `c14_bootstrap.csv`: 5,000 molecule-level bootstrap percentile intervals for the adjusted coefficient (fixed predictions).
- `c14_scaffold_cluster_sensitivity.csv`: scaffold-cluster robust standard errors; acyclic molecules have separate clusters. This is an additional sensitivity check, not a full chemical-dependence model.
- `c14_inputs.csv`: 582 encoder-by-molecule rows used in the models.

The fragment is frozen SMARTS bit 456, `[#6]-[#6](=[#8])-[#8]`. The outcome is H/V/I score range, not BBB permeability. All analyses are exploratory, conditional on frozen predictions. The two encoder-specific estimates are not a formal test of an encoder-by-fragment interaction.

## Comment 17
- `c17_raw_metrics.csv`: archived raw metrics re-evaluated on clipped seed-mean scores; also log loss.
- `c17_per_split_metrics.csv`, `c17_metric_summary.csv`: five metrics per target and split; mean, sample SD, min/max over original 3, first 20, and all 50 splits.
- `c17_brier_differences_by_split.csv`, `c17_brier_difference_summary.csv`: paired Integrated minus Hard Brier differences and absolute-gap attenuation.
- `c17_ece_differences_by_split.csv`: corresponding ECE comparisons.
- `c17_oof_predictions.csv`, `c17_fold_assignments.csv`, `c17_fold_calibrator_parameters.csv`: full reproducible out-of-fold record, shared fold assignments, fitted coefficients.
- `c17_prevalence_baseline_per_split.csv`: training-fold prevalence-only reference predictions evaluated out-of-fold. This is a descriptive baseline; pooled foldwise prevalence predictions may have nontrivial AUROC/AP due to small fold prevalence differences.

Fifty five-fold stratified assignments (seeds 42–91) include the original seeds 42–44. The parent_ik-sorted order and unclipped raw mean scores reproduce the originally reported calibration values. The fold assignments are shared across H/V/I. Reported SDs and ranges measure fold-assignment variation on the same 317 parents, not uncertainty across independent datasets. No base-model retraining or independent calibration validation.
