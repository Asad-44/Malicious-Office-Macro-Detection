# Member B — Executed results

Completed 87 actual model fits, including 60 primary CV folds and 12 external DS2 tests. Inputs: supplied numerical features (DS1: 16,673 × 123; DS2: 2,885 × 123). Runtime used Python 3.13.2, scikit-learn 1.7.1, NumPy 2.4.1.

## Primary results

| Model | Features | FAR mean | Precision mean | Recall mean | Accuracy mean | F1 mean ± SD | DS2 detection rate | DS2 detected / total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RF | Obfuscation | 8.846% | 98.132% | 99.396% | 97.943% | 98.760% ± 0.288% | 91.681% | 2645 / 2885 |
| RF | Keywords | 1.225% | 99.737% | 99.519% | 99.388% | 99.628% ± 0.122% | 85.546% | 2468 / 2885 |
| RF | Combined | 1.531% | 99.672% | 99.658% | 99.448% | 99.665% ± 0.097% | 95.875% | 2766 / 2885 |
| SVM | Obfuscation | 20.414% | 95.652% | 96.068% | 93.163% | 95.858% ± 0.429% | 79.861% | 2304 / 2885 |
| SVM | Keywords | 2.280% | 99.509% | 98.813% | 98.621% | 99.160% ± 0.081% | 78.787% | 2273 / 2885 |
| SVM | Combined | 2.790% | 99.403% | 99.235% | 98.878% | 99.319% ± 0.110% | 81.733% | 2358 / 2885 |
| KNN | Obfuscation | 9.356% | 98.007% | 98.435% | 97.061% | 98.220% ± 0.213% | 79.168% | 2284 / 2885 |
| KNN | Keywords | 2.008% | 99.569% | 99.192% | 98.980% | 99.380% ± 0.173% | 75.737% | 2185 / 2885 |
| KNN | Combined | 2.654% | 99.431% | 99.185% | 98.860% | 99.307% ± 0.163% | 73.484% | 2120 / 2885 |
| MLP | Obfuscation | 10.991% | 97.659% | 97.969% | 96.389% | 97.812% ± 0.490% | 65.685% | 1895 / 2885 |
| MLP | Keywords | 1.259% | 99.730% | 99.490% | 99.358% | 99.610% ± 0.096% | 79.341% | 2289 / 2885 |
| MLP | Combined | 6.470% | 98.656% | 99.461% | 98.416% | 99.050% ± 0.863% | 91.820% | 2649 / 2885 |

## Comparison to paper

| Model | Features | Paper F1 | Reproduced F1 | Δ F1 (pp) | Paper DS2 | Reproduced DS2 | Δ DS2 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| RF | Obfuscation | 98.800% | 98.760% | -0.040 | 92.300% | 91.681% | -0.619 |
| RF | Keywords | 99.600% | 99.628% | +0.028 | 85.600% | 85.546% | -0.054 |
| RF | Combined | 99.700% | 99.665% | -0.035 | 95.300% | 95.875% | +0.575 |
| SVM | Obfuscation | 95.900% | 95.858% | -0.042 | 79.900% | 79.861% | -0.039 |
| SVM | Keywords | 99.100% | 99.160% | +0.060 | 78.800% | 78.787% | -0.013 |
| SVM | Combined | 99.300% | 99.319% | +0.019 | 81.700% | 81.733% | +0.033 |
| KNN | Obfuscation | 98.200% | 98.220% | +0.020 | 79.200% | 79.168% | -0.032 |
| KNN | Keywords | 99.400% | 99.380% | -0.020 | 75.700% | 75.737% | +0.037 |
| KNN | Combined | 99.300% | 99.307% | +0.007 | 73.500% | 73.484% | -0.016 |
| MLP | Obfuscation | 97.500% | 97.812% | +0.312 | 73.900% | 65.685% | -8.215 |
| MLP | Keywords | 99.600% | 99.610% | +0.010 | 79.300% | 79.341% | +0.041 |
| MLP | Combined | 99.300% | 99.050% | -0.250 | 90.700% | 91.820% | +1.120 |

Best observed primary F1: **RF / Combined**, 99.665%. Best observed external detection rate: **RF / Combined**, 95.875%. This describes measured results, not selection or tuning using DS2.

## RF Combined supplementary validation

| Protocol | Seed | F1 mean ± SD | FAR mean | Accuracy mean |
|---|---:|---:|---:|---:|
| primary_cv | 42 | 99.665% ± 0.097% | 1.531% | 99.448% |
| repeat_cv | 43 | 99.658% ± 0.054% | 1.701% | 99.436% |
| repeat_cv | 44 | 99.672% ± 0.056% | 1.633% | 99.460% |
| grouped_cv | 42 | 99.607% ± 0.167% | 2.753% | 99.367% |

Across 3 stratified CV seed means: F1 99.665% ± 0.007% (SD across seed means). This is separate from the SD within a five-fold run.

Grouped folds have unequal total/benign counts because identical vectors must stay together. The unweighted mean FAR is therefore not the same as pooled out-of-fold FAR: **1.837%**. Pooled F1 is **99.603%**. The standard row-level RF Combined pooled FAR is 1.531%.

## Execution and limitations

- Fits with recorded warnings: 0. See `training_log.jsonl` for their exact text and MLP iteration counts.
- Paper Table 7 uses five-fold cross-validation; seed, shuffling and unspecified settings were independently chosen or defaults. SVM/KNN standardisation was fitted inside each fold. MLP was not standardised; paper described SVM/KNN scaling only.
- DS2 is entirely malicious; the Table 8 metric described as precision is interpreted here as detection rate / recall. It does not estimate specificity or real-world precision.
- DS1 has 6,387 distinct combined feature vectors among 16,673 rows. Standard row-level CV is retained for fidelity, while grouped CV separates identical vectors. Identical features do not prove identical documents; no document identifiers/family labels were provided.
- The authors’ notebook source cells could not be inspected; the code is independently reconstructed from the paper. The results are an approximate experimental reproduction; not a claim of exact agreement.
- Input matrices were structurally validated against each other, but original Excel-to-CSV conversion provenance was not independently verified.
- Original citation: Chen, X., Wang, W., and Han, W. (2023), *Malicious Office Macro Detection: Combined Features with Obfuscation and Suspicious Keywords*, Applied Sciences 13(22), 12101, DOI https://doi.org/10.3390/app132212101.
- Disclose AI assistance and verify the methodology yourself before submitting.
