# Praemonitus

*Praemonitus, praemunitus* - forewarned is forearmed. Praemonitus predicts,
from the parameters of a machining run, whether the run will end with a
machine failure, so that maintenance can stop the process and inspect the
machine first. Course project for *Artificial Intelligence Systems*.

The model is trained in a Jupyter notebook on the public AI4I 2020 Predictive
Maintenance Dataset. The Streamlit application checks the input, returns the
failure probability and a decision, stores every prediction in SQLite and
shows the history. The notebook and the application interface are in Polish.

## Result

Random forest on raw and physics-derived features (temperature difference,
power, tool strain), decision threshold chosen for a cost ratio of 10:1
(missed failure : false alarm). On the held-out test set (2000 runs, 68
failures), evaluated after the model and threshold were frozen:

| Metric | Model | Always "no failure" |
|---|---|---|
| PR-AUC | 0.871 | 0.034 |
| Recall (failures found) | 0.824 (56 of 68) | 0.000 |
| Precision | 0.918 | - |
| False alarms per 1000 runs | 2.5 | 0.0 |
| Cost per 1000 runs (10*FN + FP) | 62.5 | 340.0 |
| Accuracy | 0.992 | 0.966 |

Failures produced by the heat dissipation, power and overstrain rules are
found in 56 of 57 cases; tool wear and unexplained failures are random with
respect to the inputs. Details: `notebooks/analysis_and_model.ipynb`.

## Requirements

- Python 3.12
- the libraries pinned in `requirements.txt`: pandas, NumPy, scikit-learn
  1.9.1, SciPy, matplotlib, seaborn, joblib, Streamlit, pytest,
  Jupyter (nbconvert, nbformat, ipykernel); `sqlite3` from the standard library

## Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Web interface (form, result, history):

```bash
streamlit run app.py
```

Predictions are stored in `predictions.db` (ignored by git); set the
`PRAEMONITUS_DB` environment variable to use another file.

## Training the model

The notebook `notebooks/analysis_and_model.ipynb` is committed with its
outputs. It checks the data, splits them into training and test sets,
analyses the training set, compares five models with cross-validation,
chooses the decision threshold, evaluates the chosen model once on the test
set and saves it to `models/model.joblib`. Training is deterministic
(`random_state=42`). To run it again:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis_and_model.ipynb
```

The figures are saved to `reports/figures/` (ignored by git).

## Tests

```bash
pytest
```

Input checks, the saved model on two known runs, the database (including an
SQL injection attempt) and the Streamlit app
(`streamlit.testing.v1.AppTest`).

## Structure

```
app.py                  Streamlit interface: form, input checks, prediction, history
database.py             SQLite log of predictions
features.py             column names and derived features (notebook and app)
notebooks/              analysis_and_model.ipynb: analysis, training, evaluation
models/model.joblib     trained pipeline and decision threshold
data/raw/ai4i2020.csv   original data; data/SOURCE.md attribution
tests/test_app.py       pytest suite
.github/workflows/      CI: pytest on GitHub Actions
```

## Data and licence

AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI Machine
Learning Repository. https://doi.org/10.24432/C5HS5C - licence CC BY 4.0.
Source paper: S. Matzka, *Explainable Artificial Intelligence for Predictive
Maintenance Applications*, AI4I 2020. The data are synthetic and contain no
personal data; the file is included unchanged (see `data/SOURCE.md`).

The code is released under the licence in `LICENSE`.
