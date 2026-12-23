# Malicious Office Macro Detection Using Machine Learning

An academic implementation and reproduction of a research paper that explores how machine learning can identify malicious Microsoft Office macros using **obfuscation features** and **suspicious keywords**.

The project evaluates four machine learning algorithms across three feature sets and compares the results with those reported in the original research paper.

> **Project type:** Academic Research / Machine Learning  
> **Task:** Binary Classification (Benign vs. Malicious)  
> **Language:** Python  
> **Framework:** Scikit-learn

---

## 1. About the Project

Microsoft Office macros can contain malicious code that may be used to compromise computer systems. Detecting suspicious macros is therefore an important part of malware analysis.

This project implements a machine learning-based approach to classify Office macro samples using numerical features extracted from macro code.

It investigates three feature representations:

- **Obfuscation Features:** Features that describe techniques used to hide or disguise macro code.
- **Suspicious Keyword Features:** Features based on the presence and frequency of potentially suspicious keywords.
- **Combined Features:** A combination of both feature groups.

Four machine learning algorithms are evaluated to understand how effectively each can distinguish between benign and malicious samples.

**Important:** This project performs static feature-based classification. It does not execute macros or open malware samples.

## 2. Research Paper

This implementation is based on the following research paper:

**Chen, Wang, and Han (2023).** *Malicious Office Macro Detection: Combined Features with Obfuscation and Suspicious Keywords.*

- Journal: Applied Sciences, Volume 13, Issue 22, Article 12101
- DOI: https://doi.org/10.3390/app132212101
- Authors' repository: https://gitee.com/chensheng101/macro_fc

This is an independent, paper-aligned implementation. It is not an exact code-level reproduction because the original notebook contents and Excel files were not available for verification.

## 3. Machine Learning Algorithms

The following four classifiers are implemented:

| Algorithm | Description |
|---|---|
| Random Forest (RF) | Combines multiple decision trees to make predictions. |
| Support Vector Machine (SVM) | Finds a decision boundary between classes. |
| K-Nearest Neighbors (KNN) | Classifies samples based on their nearest neighbors. |
| Multi-Layer Perceptron (MLP) | A neural-network-based classifier. |

Each algorithm is evaluated using all three feature sets, resulting in **12 main experimental configurations**.

## 4. Dataset

The experiments use two prepared datasets.

### Dataset 1 — Training and Cross-Validation

- Total samples: **16,673**
- Benign samples: **2,939**
- Malicious samples: **13,734**
- Obfuscation features: **77**
- Suspicious keyword features: **46**
- Combined features: **123**

### Dataset 2 — External Evaluation

- Total samples: **2,885**
- Samples are malicious, as described in the research paper.
- Contains 123 combined features, with separate obfuscation and keyword feature files.

Dataset 2 is used to evaluate how many malicious samples each trained model can identify.

**Dataset availability:** The original and prepared datasets are not included in this repository. The seven prepared CSV files must be obtained separately.

Arrange them in the following structure:

```text
dataset/
├── ds1_prepared.csv
├── combined_features.csv
├── obfuscation_features.csv
├── suspicious_features.csv
├── ds2_combined.csv
├── ds2_obfuscation.csv
└── ds2_suspicious.csv
```

The experiment scripts check the dataset dimensions, feature columns, row alignment, numerical values, and label counts before training.

## 5. Project Structure

```text
Malicious-Office-Macro-Detection/
│
├── run_experiments.py
├── plot_results.py
├── verify_results.py
├── test_pipeline.py
├── requirements.txt
├── Macro_Detection_Experiments.ipynb.ipynb
├── README.md
│
├── results/
│   ├── summary.csv
│   ├── paper_comparison.csv
│   ├── fold_and_external_metrics.csv
│   ├── training_log.jsonl
│   ├── run_config.json
│   ├── rf_robustness.csv
│   ├── RESULTS.md
│   ├── paper_vs_reproduced.png
│   ├── rf_robustness.png
│   ├── unit_tests.txt
│   └── validation_checks.txt
│
└── Project_Report.docx
```

The `results/` directory contains the experimental results, comparison charts, configuration information, and validation records.

The dataset files are intentionally excluded.

## 6. Installation and Setup

You need Python 3.11 or later.

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Malicious-Office-Macro-Detection.git
cd Malicious-Office-Macro-Detection
```

Replace `YOUR_USERNAME` with your GitHub username.

### Step 2: Install the required libraries

```bash
python -m pip install -r requirements.txt
```

### Step 3: Place the seven CSV files

Create a `dataset` folder in the project directory and place all seven prepared CSV files inside it.

### Step 4: Run the unit tests

```bash
python -m unittest -v test_pipeline
```

### Step 5: Run the experiments

```bash
python run_experiments.py --dataset dataset --output results --workers 4
```

### Step 6: Generate comparison charts

```bash
python plot_results.py --results results
```

### Step 7: Verify the results

```bash
python verify_results.py --results results
```

The scripts can also be run with a different output directory, such as `results_rerun`, to avoid overwriting the existing results.

For computers with limited memory, reduce the number of workers to `2`.

## 7. Running on Google Colab

The project also includes a Jupyter Notebook for running the experiments in Google Colab.

1. Open Google Colab.
2. Upload `Member_B_ML_Experiments.ipynb`.
3. Upload the required Python scripts and `requirements.txt`.
4. Upload the seven prepared CSV files.
5. Set the project and dataset paths in the notebook.
6. Execute the notebook cells.

For a free Colab CPU runtime, using two workers is recommended.

The notebook provides a convenient interface for running the same experiment pipeline.

## 8. Experimental Methodology

The experiments follow a consistent evaluation procedure.

### Cross-Validation

- Five-fold stratified shuffled cross-validation is performed on Dataset 1.
- Random seed: `42`.
- The same data splits are used across all classifiers and feature sets.
- Repeated feature rows are retained; no samples are removed.
- No oversampling or feature selection is performed.

### Model Configuration

| Model | Configuration |
|---|---|
| Random Forest | 100 trees |
| SVM | RBF kernel, C = 1, gamma = scale |
| KNN | 3 neighbors, uniform weights |
| MLP | 150 hidden units, maximum 500 iterations |

StandardScaler is applied to SVM and KNN inside their training pipelines. Scaling is fitted only on the training portion of each fold. MLP is used without scaling, following the paper's stated approach.

### Evaluation Metrics

The following metrics are calculated:

- **False Alarm Rate (FAR):** Percentage of benign samples incorrectly classified as malicious.
- **Precision:** Percentage of samples predicted as malicious that are actually malicious.
- **Recall:** Percentage of actual malicious samples correctly identified.
- **Accuracy:** Overall percentage of correct predictions.
- **F1-Score:** Harmonic mean of precision and recall.

The mean and sample standard deviation of the five cross-validation folds are reported.

### External Evaluation

After cross-validation, each model is trained on the complete Dataset 1 and evaluated on Dataset 2.

Since Dataset 2 contains only malicious samples, its evaluation reports the **malicious detection rate**:

```text
Detection Rate = Correctly Detected Malicious Samples / 2885 × 100
```

This result should not be interpreted as conventional precision or false alarm rate because Dataset 2 does not contain benign samples.

### Additional Robustness Experiment

Random Forest with combined features is evaluated further using:

- Stratified cross-validation with seed 43.
- Stratified cross-validation with seed 44.
- Group-based five-fold cross-validation using identical full feature vectors.

The grouped experiment helps investigate the effect of identical feature representations appearing in both training and validation folds. It does not necessarily identify duplicate documents or malware families.

## 9. Results

The main experiment evaluates 12 combinations of classifiers and feature sets.

**Best-performing configuration: Random Forest with Combined Features**

| Metric | Result |
|---|---:|
| Mean F1-Score | 99.665% |
| F1-Score Standard Deviation | 0.097% |
| Mean Accuracy | 99.448% |
| Mean Precision | 99.672% |
| Mean Recall | 99.658% |
| Mean False Alarm Rate | 1.531% |
| Dataset 2 Detection Rate | 95.875% |
| Malicious Samples Detected | 2,766 / 2,885 |

### Comparison with the Research Paper

The reproduced results are also compared with the corresponding results reported in the original paper.

The comparison covers all 12 model and feature-set configurations, including F1-score and Dataset 2 detection results.

See the following files for detailed results:

- `results/paper_comparison.csv`
- `results/paper_vs_reproduced.png`
- `results/summary.csv`

### Random Forest Robustness

Additional experiments examine the stability of the Random Forest combined-feature configuration across different random seeds and grouped cross-validation.

Detailed results are available in:

- `results/rf_robustness.csv`
- `results/rf_robustness.png`

## 10. Experiment Validation

The implementation includes automated tests and result-verification checks.

**Unit tests:** All six tests passed.

These tests cover:

- All expected model configurations.
- Feature-set partitions.
- Cross-validation fold coverage.
- Evaluation metric calculations.
- Model parameter settings.
- Training-only feature scaling.

The saved experiment results were also checked for:

- Correct execution records.
- Expected cross-validation and external evaluation counts.
- Metric calculations.
- Paper comparison values.
- Result consistency.

The completed experiment recorded **87 model fits**, with no recorded warnings. The measured run took approximately 126.6 seconds, excluding data loading and split construction.

## 11. Limitations

A few limitations should be considered when interpreting the results:

1. **Independent implementation:** The project follows the research paper's methodology but is not an exact reproduction of its original source code.
2. **Dataset provenance:** The data preparation and conversion were performed separately; the original dataset provenance has not been independently verified.
3. **Dataset 2 limitations:** Since all Dataset 2 samples are malicious, benign false alarm performance cannot be evaluated on it.
4. **Repeated feature representations:** Identical feature vectors exist in Dataset 1. Additional grouped cross-validation was performed to investigate their possible influence.
5. **Static analysis only:** The project does not execute macros or evaluate their runtime behavior.

These limitations should be considered before generalizing the results to real-world malware detection systems.

## 12. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Google Colab
- Git and GitHub

## 13. References

Chen, Wang, and Han (2023). *Malicious Office Macro Detection: Combined Features with Obfuscation and Suspicious Keywords.* Applied Sciences, 13(22), 12101.

https://doi.org/10.3390/app132212101

Original research repository:

https://gitee.com/chensheng101/macro_fc

---

**Note:** This repository presents an academic machine learning experiment and research-paper reproduction. It is not a production-ready malware detection solution or a deployed security product.
