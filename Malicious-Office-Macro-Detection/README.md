# Member B: Malicious Office Macro Detection — Reproduction

This is an independently implemented, paper-aligned academic reproduction based on the numerical CSVs supplied by Member A. It performs static feature classification only; do not execute macros or open raw malware. Cite Chen, Wang & Han, Applied Sciences 13 (2023), 12101, DOI: https://doi.org/10.3390/app132212101. The authors' repository is https://gitee.com/chensheng101/macro_fc. Its notebook listing was verified, but the original notebook cells and Excel files were not accessible here; this is not an exact code-level reproduction.

## Dataset prerequisites (not redistributed)

Obtain the seven prepared CSVs from Member A (the same dataset/ folder used for this run). They must be arranged as:

```
dataset/
  ds1_prepared.csv
  combined_features.csv
  obfuscation_features.csv
  suspicious_features.csv
  ds2_combined.csv
  ds2_obfuscation.csv
  ds2_suspicious.csv
```

The script re-reads and checks every matrix for column names, row alignment, nonnegative integer counts, dimensions and label counts. It uses 16,673 labeled DS1 rows (2,939 benign, 13,734 malicious), 77 obfuscation columns and 46 suspicious-keyword columns, and 2,885 DS2 rows. DS2 is all malicious per the paper; its CSV inputs contain no labels. The data provenance beyond Member A's conversion has not been independently verified. SHA-256 hashes of each input, software versions and settings are saved in results/run_config.json so the exact run can be identified. Original data and trained models containing data are deliberately excluded from this archive.

## Run locally

Create an environment with Python 3.11+; the measured run used Python 3.13.2. From the extracted project directory:

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_pipeline
python run_experiments.py --dataset /path/to/dataset --output results --workers 4
python plot_results.py --results results
python verify_results.py --results results
```

On Windows, use for example `--dataset "C:\Users\Marsad\Downloads\hafiz ml\dataset"`. Run the Python script directly (rather than copying its multiprocessing cells into an interactive shell). Lower `--workers` on low-memory machines; 2 is appropriate for many Colab sessions. `--primary-only` skips supplementary RF experiments (60 CV fits + 12 external fits). A full run takes 87 fits; runtime depends on the machine and MLP convergence. To avoid overwriting delivered results, choose a new output directory such as `results_rerun`.

## Google Colab

Extract the ZIP; upload `run_experiments.py`, `plot_results.py`, `test_pipeline.py`, `requirements.txt`, the notebook and the seven CSVs to a folder in Google Drive or to the Colab runtime. Open `Member_B_ML_Experiments.ipynb` in Colab, set PROJECT and DATASET paths, then execute the cells. The notebook is a runnable frontend for the same tested CLI, not a separate implementation. On a free CPU runtime, use 2 workers.

## Protocol

1. DS1: 5-fold stratified shuffled cross-validation, seed 42; same splits for all four classifiers and three feature sets. No feature selection, oversampling, changes to labels or removal of repeated rows. The paper's 80/20 description is treated as five folds (each 80/20), matching Table 7.
2. RF 100 trees; SVM RBF kernel, C=1, gamma=scale; KNN 3 neighbors, uniform weights; MLP 150 hidden units, maximum 500 iterations. Unspecified parameters use scikit-learn defaults; RF/MLP use random_state=seed. SVM/KNN have StandardScaler inside a Pipeline, fitted on training samples only. MLP is unscaled, as the paper explicitly mentions standardising SVM/KNN only. This can affect convergence; warnings are recorded. SVM cache 128 MB changes resource usage, not mathematical settings.
3. DS1 metrics: FAR, binary precision, recall, accuracy, F1, confusion matrix counts. The reported CV mean is the unweighted mean of five fold scores, SD is sample standard deviation (ddof=1). Sum of out-of-fold confusion counts is also reported.
4. Fit each model/feature configuration on full DS1; test DS2 once at default prediction threshold. Report TP, FN and TP/2885 = positive-class detection rate, not conventional precision or FAR. Table 8 calls this precision; we identify the interpretation.
5. Extra RF Combined (chosen a priori from paper's best result): repeat stratified CV seeds 43 and 44, and group-based five-fold using exact full-vector identity (seed 42). This extra grouped protocol is not the original Table 7 protocol; it protects against identical feature vectors spanning train and test, but not necessarily duplicate documents or families. No model or preprocessing tuned on DS2.
6. All classifier training is performed from scratch, six parallel workers in the measured run; numeric arrays only.

## Outputs

- `results/run_config.json`: exact input hashes and experiment settings.
- `results/training_log.jsonl`: fit-by-fit evidence, timing, warnings, MLP iterations, metrics and counts.
- `results/fold_and_external_metrics.csv`: all primary CV, external and supplementary rows.
- `results/summary.csv`: 12 main model/feature configurations with mean ± SD, aggregated confusion counts and DS2 detection rates.
- `results/paper_comparison.csv`: published vs reproduced results with signed/absolute differences (72 comparisons).
- `results/rf_robustness.csv`: three CV seeds and grouped CV RF Combined.
- `results/paper_vs_reproduced.png`, `results/rf_robustness.png`: interpretable comparison charts.
- `results/RESULTS.md`: measured results and limitations.
- `results/unit_tests.txt`, `results/validation_checks.txt`: passed implementation and saved-result checks.

The measured run completed all 87 model fits in 126.6 seconds after data loading and split construction, with no recorded warnings.

## Academic integrity

The authors' paper, input dataset and authors' repository must be cited. Disclose AI assistance as required by the assignment. Explain that notebook internals were not verified; if Member A has the original ZIP, compare its exact split, scaler, estimator defaults, label provenance and metric aggregation with this independent implementation. Do not represent these results as a new deployed malware detector or exact replication. DS2 is not a balanced external sample and cannot establish benign false alarms; high primary scores may be influenced by repeated representations. No live macros are needed.
