# Gallstone Prediction

Can a few routine lab results and health conditions predict whether a person has gallstones?
This project answers that question with the public UCI **Gallstone** dataset, using
**logistic regression** and a small **decision tree**. It started as my MSDA 665 (data mining)
Project 1, done in Google Colab. The original notebook is kept in [`notebooks/`](notebooks), and a
small Python package, [`gallstone/`](gallstone), repeats the same analysis from the command line.

> **Medical disclaimer:** This is a coursework and portfolio project, not a medical device.
> The models are not validated for clinical use and must not be used to diagnose, screen for,
> or make decisions about gallstone disease. Talk to a qualified clinician about any health concern.

## The question

Using five predictors that are easy to measure without imaging:

* Hyperlipidemia (high blood fats: 0 = no, 1 = yes)
* Hypothyroidism (underactive thyroid: 0 = no, 1 = yes)
* Triglyceride level
* Vitamin D level
* C-Reactive Protein (CRP), a marker of inflammation

can we classify each person's **gallstone status** (1 = gallstones, 0 = no gallstones)?

## Data

| | |
| --- | --- |
| Source | [UCI Machine Learning Repository: Gallstone (ID 1150)](https://archive.ics.uci.edu/dataset/1150/gallstone-1) |
| Size | 319 people, 38 features plus the target, no missing values |
| Target balance | 161 without gallstones (0), 158 with gallstones (1) |
| File | [`data/dataset_uci.csv`](data/dataset_uci.csv) |

**Citation:** Esen, I., Arslan, H., Aktürk, S., Gülşen, M., Kültekin, N., & Özdemir, O. (2024).
*Gallstone* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.1097/md.0000000000037258

**Introductory paper:** Esen, İ., Arslan, H., Aktürk Esen, S., Gülşen, M., Kültekin, N., & Özdemir, O. (2024).
Early prediction of gallstone disease with a machine learning-based method from bioimpedance and
laboratory data. *Medicine, 103*(8), e37258. https://doi.org/10.1097/MD.0000000000037258

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and is
included here unchanged, with attribution. See [`data/README.md`](data/README.md) for details,
including a note on how the target is coded.

## Method

1. **Load and prepare** (`gallstone/data.py`): read the CSV and cast the coded 0/1 columns to
   `category`, as the notebook does. Keep the five predictors and one-hot encode the two binary
   ones with `drop_first=True`, which gives `Hyperlipidemia_1` and `Hypothyroidism_1`.
2. **Split** (`gallstone/model.py`): an 80/20 train/test split (255 training, 64 test rows).
3. **Logistic regression**: `LogisticRegression()` with scikit-learn defaults, split with `random_state=90`.
4. **Decision tree**: `DecisionTreeClassifier(criterion="entropy", max_depth=3)`, split with `random_state=90`.
5. **Evaluate**: accuracy, confusion matrix, and precision/recall from the classification report, plus ROC AUC.

## Results

Test set of 64 people, split with `random_state=90`, as in the final notebook:

| Model | Accuracy | Precision (gallstones) | Recall (gallstones) | Precision (no gallstones) | Recall (no gallstones) | ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | **73.4%** (47/64) | 0.78 | 0.71 | 0.69 | 0.76 | 0.76 |
| Decision tree (depth 3) | **71.9%** (46/64) | 0.79 | 0.66 | 0.66 | 0.79 | 0.76 |
| Majority-class baseline | 45.3% | n/a | n/a | n/a | n/a | n/a |

Confusion matrices (rows = actual, columns = predicted):

| Logistic regression | Decision tree |
| --- | --- |
| ![Logistic regression confusion matrix](figures/confusion_logistic_regression.png) | ![Decision tree confusion matrix](figures/confusion_decision_tree.png) |

| ROC curve, logistic regression | Decision tree |
| --- | --- |
| ![ROC curve for logistic regression](figures/roc_logistic_regression.png) | ![Decision tree](figures/decision_tree.png) |

The logistic regression coefficients point the same way as the tree. Having hyperlipidemia (+1.73)
and higher CRP (+0.39) push the prediction toward gallstones, while higher vitamin D (-0.10) pushes
it away. Triglycerides (-0.003) and hypothyroidism (-0.25) have smaller effects.

### A note on the decision tree accuracy

An earlier draft of the notebook split the data for the decision tree with `random_state=42`.
That run scored **75.0%** (48/64), and it is the tree behind the rule "CRP above 0.79 and vitamin D
at or below 17.05 means gallstones". In the final notebook the tree uses the same `random_state=90`
split as the logistic regression and scores **71.9%**. The package reproduces both:

| Decision tree split | Accuracy | Precision (gallstones) | Recall (gallstones) |
| --- | --- | --- | --- |
| `random_state=90` (final notebook) | 71.9% | 0.79 | 0.66 |
| `random_state=42` (earlier draft) | 75.0% | 0.78 | 0.68 |

The gap comes only from which 64 people ended up in the test set. That shows how much a single
split can move the result on a dataset this small.

### The decision tree rule in plain words

In the final tree (split `random_state=90`), CRP is the first question, and vitamin D comes next:

* **CRP at or below 0.69** (lower inflammation):
  * If vitamin D is above about 24.2 **and** the person does not have hyperlipidemia, the tree predicts **no gallstones**. If they do have hyperlipidemia, it predicts **gallstones**.
  * If vitamin D is at or below about 24.2, the tree predicts **gallstones**, unless CRP is very low (0.14 or less), in which case it predicts **no gallstones**.
* **CRP above 0.69** (higher inflammation):
  * If vitamin D is at or below 22.6, the tree predicts **gallstones**.
  * If vitamin D is above 22.6, the tree predicts **no gallstones**, unless CRP is above about 2.64, in which case it predicts **gallstones**.

In short, higher CRP together with lower vitamin D points to gallstones, and hyperlipidemia tips
some otherwise low-risk cases toward gallstones.

## Limitations

* **Small sample:** 319 people from one outpatient clinic in Ankara, Turkey. The results may not carry over to other populations.
* **A single train/test split:** each accuracy is measured on just 64 people, so one or two different predictions change it by 1.5 to 3 points.
* **No cross-validation in the original project.** As an extra check, 5-fold stratified cross-validation gives about **75.6% ± 8.1%** for logistic regression and **73.4% ± 5.2%** for the depth-3 tree. The spread across folds is large.
* **Only five of the 38 features** were used, chosen in the original project rather than by a systematic feature-selection step.
* **Association, not cause:** the patterns (CRP, vitamin D, hyperlipidemia) do not show that any of these factors causes gallstones.
* The logistic regression shows a scikit-learn convergence warning with its default settings. The fitted model still matches the notebook's results exactly.

## Possible next steps

* Use stratified k-fold cross-validation, or repeated splits, to report accuracy with a confidence range.
* Try all 38 features, with feature selection or regularized models, and compare with the five-feature models.
* Compare other classifiers (random forest, gradient boosting, k-nearest neighbors) on the same folds.
* Scale the features, or raise `max_iter`, so the logistic regression converges cleanly.
* Look at calibration and at the precision/recall trade-off at different decision thresholds.
* Check whether the patterns hold in other published gallstone datasets.

## Project layout

```
gallstone-prediction/
├── gallstone/               # package: data loading/preparation, training, evaluation
│   ├── data.py
│   └── model.py
├── scripts/run_models.py    # trains both models, prints metrics, saves figures/
├── notebooks/               # original MSDA 665 Project 1 notebook with its outputs
├── data/                    # dataset_uci.csv (UCI Gallstone, CC BY 4.0) and data README
├── figures/                 # confusion matrices, ROC curve, decision tree
├── tests/                   # pytest suite
├── requirements.txt
└── LICENSE
```

The notebook is kept as the coursework record. The only change is in the data-loading cell: it now
reads `data/dataset_uci.csv` from this repository, and it mounts Google Drive only if that file is
missing and the notebook is running in Colab.

## How to run

```bash
git clone https://github.com/Spolk4/gallstone-prediction.git
cd gallstone-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Train and evaluate both models and regenerate the figures:

```bash
python scripts/run_models.py
```

Run the tests:

```bash
pytest
```

Open the original notebook:

```bash
jupyter notebook "notebooks/Suzanne Polk MSDA665 Project1.ipynb"
```

Re-running the notebook's decision-tree drawing cell needs `pydotplus` and the Graphviz `dot`
program (`pip install pydotplus`, plus Graphviz from your system package manager). The rest of the
notebook does not need them.

## License

The code in this repository is released under the [MIT License](LICENSE). The dataset remains under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), © its creators, as described in
[`data/README.md`](data/README.md).
