# FraudLens

An **educational portfolio prototype** of a fraud-detection system for card
transactions: from a raw CSV to a model served by a local API and explored in a
dashboard. It is not a production system and must not be used for real decisions.

![Dashboard showing the score, threshold and class of a synthetic transaction](docs/images/dashboard-scoring.png)

*A synthetic (invented) transaction scored by the local model: score, fixed
threshold and the class decided by the API.*

## The problem

Fraud is rare: in the test window used here, 75 of 56,961 transactions (0.13%).
A model that never flags anything is right 99.87% of the time and useless, so the
project is measured with precision and recall, and it is careful not to let
information from the future leak into training.

## What you can try

- **Score a transaction:** load the synthetic example, edit any of its 30
  variables and see the score against the fixed threshold.
- **Read the model's performance** on a test set reserved from the start.
- **Explore SHAP explanations** of development cases (which inputs moved the
  score; not why a fraud happened).
- **Call the API** from its interactive documentation (`/docs`).

The repository contains **no dataset and no trained model**. The demo needs your
own copy of the public dataset (see "Reproduce the demo"); the tests run on
synthetic data and need neither.

## How it fits together

```mermaid
flowchart LR
    CSV["creditcard.csv<br/>(your local copy)"] --> R["Temporal split<br/>development / test"]
    R -->|development| T["Model comparison<br/>+ threshold"]
    T --> P["Fixed pipeline<br/>+ manifest (hashes)"]
    R -->|test, once| E["Test report"]
    P --> E
    P --> S["SHAP report<br/>(development)"]
    P --> A["FastAPI<br/>127.0.0.1:8000"]
    A <--> D["Streamlit dashboard<br/>127.0.0.1:8501"]
    E --> D
    S --> D
```

The API verifies the pipeline's hash before loading it. The dashboard never loads
the model: it asks the API for predictions and reads two JSON reports, which it
shows only if they belong to the model the API is serving.

## Results on the reserved test set

Random Forest, one-time evaluation of the fixed configuration:

| Average Precision | Precision | Recall | F1 | False positives | False negatives |
|---|---|---|---|---|---|
| 0.8167 | 0.8507 | 0.7600 | 0.8028 | 10 | 18 |

That is 57 of 75 frauds flagged, with 10 false alarms among 56,886 legitimate
transactions.

- **Temporal separation:** the most recent ~20% of transactions (by `Time`) was
  reserved before any analysis. Models were compared on three expanding-window
  folds of the older part, always validating on later data than they trained on.
- **Threshold:** `0.4480333145`, chosen to maximise F1 on the out-of-fold
  development scores, then fixed. The test set played no part in choosing the
  model or the threshold.

### Limitations

- One public dataset covering about two days, with variables `V1` to `V28`
  anonymised by PCA: no business meaning, and no evidence about other periods,
  banks or live traffic.
- Few frauds (52, 102 and 52 per validation block; 75 in the test), so the figures
  are uncertain and one test window is not a guarantee.
- 1,722 test rows (3.02%) repeat the `Amount` and `V1`..`V28` values of a
  development row; the report includes the metrics without them as a check.
- F1 combines precision and recall; it does not represent operational costs, so
  the threshold is an educational choice.
- Scores are not calibrated probabilities.

## Reproduce the demo

Windows PowerShell, from the repository root, Python 3.12.

1. Install the pinned dependencies ("Setup" below).
2. Download `creditcard.csv` from
   [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (account and
   license terms apply) into `data/raw/`.
3. Build the artifacts, in this order (training takes several minutes):

```powershell
.\.venv\Scripts\python.exe -m fraudlens.reserve --input data/raw/creditcard.csv
.\.venv\Scripts\python.exe -m fraudlens.training --input data/splits/development.csv
.\.venv\Scripts\python.exe -m fraudlens.evaluation prepare --input data/splits/development.csv
.\.venv\Scripts\python.exe -m fraudlens.evaluation evaluate --input data/splits/test.csv
.\.venv\Scripts\python.exe -m fraudlens.explain --input data/splits/development.csv
```

4. Start the API and the dashboard, each in its own terminal, and open
   `http://127.0.0.1:8501`:

```powershell
.\.venv\Scripts\python.exe -m fraudlens.api
.\.venv\Scripts\python.exe -m streamlit run fraudlens/dashboard.py
```

A rebuilt pipeline is a new file, so its identifier may differ from the reference
recorded under "Check that both use the same model".

## Project status

The stages in [docs/ROADMAP.md](docs/ROADMAP.md), from data validation to Docker
and CI, are implemented. One check is still open: the Docker setup has not been
built or run, because the development machine has no Docker engine. CI results
are on the repository's Actions tab.

The sections below document each stage's command in detail.

## Setup (Windows PowerShell)

Run from the repository root. Requires Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -c constraints.txt
```

## Verify Ruff

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m ruff --version
'value = 1' | .\.venv\Scripts\python.exe -m ruff check --stdin-filename foundation_smoke.py -
```

Expected: Python 3.12.x, `ruff 0.17.7` (pinned in
[requirements-dev.txt](requirements-dev.txt), together with Pytest), and
`All checks passed!`.

## Placing the dataset locally

The dataset is not downloaded by this project. Download `creditcard.csv`
yourself from
[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (account and
license terms apply) and place it at `data/raw/creditcard.csv`. The `data/`
directory is git-ignored; create it manually (`New-Item -ItemType Directory -Force data\raw`).
Never commit the data.

## Validate a CSV (Stage 1)

```powershell
.\.venv\Scripts\python.exe -m fraudlens.ingestion --input data/raw/creditcard.csv
```

The validator only checks structure. It does not modify the file, fix values or
drop rows, and it does not analyze duplicates or temporal order (see
[docs/DECISIONS.md](docs/DECISIONS.md)). It is also importable:
`from fraudlens.ingestion import validate_csv`.

### CSV contract

- Comma separator, UTF-8 (BOM allowed).
- Header has exactly `Time`, `V1`..`V28`, `Amount`, `Class`, each once, in any
  order. Missing, duplicated or extra columns are rejected.
- At least one data row; every row has the same number of fields as the header.
- Every column except `Class` must be a finite number (no empty cells, text,
  `NaN` or infinity).
- `Class` must be exactly `0` or `1`. A file need not contain both classes.

### Exit codes and output

| Code | Meaning | Output |
|---|---|---|
| 0 | valid | summary on stdout |
| 1 | contract violation | `INVALID: ...` on stderr |
| 2 | file unreadable or bad arguments | `ERROR: ...` / usage on stderr |

Each error says where it occurred: a header problem names the header, a row
problem names the data row (1 = first row after the header), and a cell problem
also names the column. File-level problems (empty file, no data rows, invalid
UTF-8) name no location. Errors never print the whole record.

```text
OK: validated 1 rows, 31 columns in C:\...\ok.csv
INVALID: data row 2, column 'Amount': not a number: 'abc'
ERROR: cannot read data\raw\creditcard.csv: No such file or directory
```

### Try it with a synthetic file

```powershell
$h = 'Time,' + ((1..28 | % {"V$_"}) -join ',') + ',Amount,Class'
$row = '0,' + ((1..28 | % {'0.1'}) -join ',') + ',149.62,0'
Set-Content "$env:TEMP\fl_ok.csv" @($h, $row)
.\.venv\Scripts\python.exe -m fraudlens.ingestion --input "$env:TEMP\fl_ok.csv"
```

Change `149.62` to `abc` to see an `INVALID` error.

## Reserve the test set and run the EDA (Stage 2)

Run from the repository root, in this order. Both commands are deterministic.

```powershell
# 1. Reserve the most recent ~20% by Time as test (writes data/splits/, git-ignored)
.\.venv\Scripts\python.exe -m fraudlens.reserve --input data/raw/creditcard.csv

# 2. Descriptive EDA on the registered development partition only
.\.venv\Scripts\python.exe -m fraudlens.eda --input data/splits/development.csv
```

`reserve` validates the CSV with the Stage 1 validator, cuts at the Time that
leaves about 20% of rows after it (all rows sharing the cutoff Time stay in the
test set), never reads `Class`, and writes `development.csv`, `test.csv` and
`split_metadata.json` (source SHA-256, cutoff, sizes, integrity checks and the
count of identical records across sets, `Class` excluded). It refuses to replace
a different existing reservation unless `--force` is given.

`eda` accepts only the development partition registered in the metadata (path
and SHA-256 must match); the full CSV, the test set and any other file are
rejected with exit code 1. It writes tables, plots, `summary.json` and
`summary.md` under `artifacts/eda/`. All generated data and artifacts are
git-ignored. V1-V28 are anonymized PCA components and every association is
descriptive. See [docs/EDA_FINDINGS.md](docs/EDA_FINDINGS.md) and decision
D-005 in [docs/DECISIONS.md](docs/DECISIONS.md).

## Temporal validation protocol (Stage 3)

```powershell
.\.venv\Scripts\python.exe -m fraudlens.validation --input data/splits/development.csv
```

The command accepts only the registered development partition (the full CSV,
the test set and a modified development file are rejected with exit code 1),
checks the partition hashes against the manifest (the test file is only hashed,
never read or summarized), builds the folds and writes
`artifacts/validation/temporal_cv_report.json` and `.md` (git-ignored). Exit
codes: 0 ok, 1 rejected or protocol violation, 2 unreadable file, 3 a window
lacks a class (reported, strategy not changed).

Folds: expanding window with three folds. The oldest ~40% of development rows
(by `Time`) is the first training window; three consecutive ~20% blocks are the
validation windows, and each fold adds the previous blocks to training. Rows
sharing a `Time` always stay together, so block sizes can differ slightly from
the targets.

Reusable from Python:

```python
from fraudlens.validation import development_folds

df, folds = development_folds("data/splits/development.csv")
for fold in folds:  # fold.train_idx / fold.val_idx are row positions
    train, validation = df.iloc[fold.train_idx], df.iloc[fold.val_idx]
```

Details, duplicates policy and rationale: decision D-006 in
[docs/DECISIONS.md](docs/DECISIONS.md).

## Preprocessor (Stage 4)

```powershell
.\.venv\Scripts\python.exe -m fraudlens.preprocessing --input data/splits/development.csv
```

Checks the preprocessor on the three temporal folds for the three configurations
(`--config base|no_time|log_amount|all`, default `all`) and writes
`artifacts/preprocessing/preprocessing_check.json` (git-ignored). For every fold
a **new** preprocessor is fitted on the training rows only and then applied to
the validation rows with `transform`; the report gives shapes, output names,
finiteness and whether the scalers saw only the training rows. The command
accepts only the registered development partition and rejects the test set, the
full CSV and a modified development file (exit code 1). The test file is only
hashed.

Configurations (inputs are the explicit list `Time`, `Amount`, `V1`..`V28`;
`Class` is never an input):

| Name | Time | Amount | V1..V28 | Output names |
|---|---|---|---|---|
| `base` | standardized | standardized | unchanged | `Time`, `Amount`, `V1`..`V28` |
| `no_time` | dropped | standardized | unchanged | `Amount`, `V1`..`V28` |
| `log_amount` | standardized | `log1p`, then standardized | unchanged | `Time`, `Amount_log1p`, `V1`..`V28` |

Reuse in Python (the result is a scikit-learn `Pipeline`, so it can be the first
step of a larger pipeline):

```python
from fraudlens.preprocessing import build_preprocessor, split_features_target
from fraudlens.validation import development_folds

df, folds = development_folds("data/splits/development.csv")
for fold in folds:
    X_train, y_train = split_features_target(df.iloc[fold.train_idx])
    X_val, y_val = split_features_target(df.iloc[fold.val_idx])
    pre = build_preprocessor("base")  # a new object for every fold
    Z_train = pre.fit_transform(X_train)  # fitted on training rows only
    Z_val = pre.transform(X_val)  # never refit on validation
    names = pre.get_feature_names_out()
```

Rationale: decision D-007 in [docs/DECISIONS.md](docs/DECISIONS.md).

## Baseline models (Stage 5)

```powershell
.\.venv\Scripts\python.exe -m fraudlens.baselines --input data/splits/development.csv
```

Evaluates, on the three temporal development folds, a `DummyClassifier(strategy="prior")`
and a logistic regression (solver `lbfgs`, L2, `alpha=1.0` which equals the
classic `C=1.0`, `max_iter=1000`, no class weights, no resampling) with the
`base`, `no_time` and `log_amount` preprocessing configurations. A new pipeline
is fitted per fold on the training rows only. The command accepts only the
registered development partition (the test set, the full CSV and a modified
development file are rejected with exit code 1; the test file is at most
hashed). Exit codes: 0 ok, 1 rejected or failed, 2 unreadable file, 3 a fit did
not converge (named in the report and on stderr).

Outputs under `artifacts/baselines/` (git-ignored, deterministic): `fold_results.json`
and `fold_results.csv` (every model and fold), `summary.json` and `summary.md`
(mean and sample standard deviation across folds, difference versus
`logreg_base`), and `plots/pr_curves.png`. The primary metric is Average
Precision; metric definitions, the 0.5 reference threshold and the meaning of an
undefined precision are in `metric_definitions` of `fold_results.json` and in
decision D-008 of [docs/DECISIONS.md](docs/DECISIONS.md).

## Imbalanced learning (Stage 6)

```powershell
.\.venv\Scripts\python.exe -m fraudlens.imbalance --input data/splits/development.csv
```

Compares, with the Stage 5 logistic regression, the `base` preprocessor and the
same three temporal folds: `control` (no treatment, identical to `logreg_base`),
`class_weight_balanced` and `random_undersampling` (seed 42, 1 Class 1 per 10
Class 0, all positives kept, applied with `imbalanced-learn` only to the
transformed training rows; validation is never resampled). SMOTE is not part of
this comparison. The report records the class counts before and after
undersampling, the class weights, the Average Precision (primary metric)
difference versus the control per fold, and precision, recall, F1, FP and FN at
the fixed 0.5 threshold. It also runs the D-006 sensitivity analysis: the same
predictions scored on all validation rows and on the rows whose Amount and
V1..V28 do not occur in the fold's original training rows (one mask per fold,
shared by the three strategies; undefined metrics are `null`).

The command accepts only the registered development partition (the test set, the
full CSV and a modified development file are rejected with exit code 1; the test
file is at most hashed). It writes `fold_results.json/.csv`, `summary.json/.md`
and `plots/pr_curves.png` under `artifacts/imbalance/` (git-ignored,
deterministic). Exit codes: 0 ok, 1 rejected or failed, 2 unreadable file, 3 a
fit did not converge or the undersampling target is not applicable to a fold
(named in the report and on stderr). Calibration and threshold selection are
left to later stages. See D-009 in [docs/DECISIONS.md](docs/DECISIONS.md).

## Model training and comparison (Stage 7)

```powershell
.\.venv\Scripts\python.exe -m fraudlens.training --input data/splits/development.csv
```

Compares, on the three temporal folds and the `base` preprocessor, the Stage 6
references (`control`, `class_weight_balanced`, `random_undersampling`), logistic
regression with balanced weights for `alpha` 0.1, 1.0 and 10.0 and Random Forest
for `max_depth` 8 and 16 (`n_estimators=100`, `min_samples_leaf=5`,
`max_features="sqrt"`, balanced class weights, seed 42). The grid is written to
`candidate_grid.json` before training and duplicate configurations are trained
once. The references must reproduce the metrics of
`artifacts/imbalance/fold_results.json` (`--reference-report`). The candidate with
the highest mean Average Precision that is valid in all three folds is selected
(ties go to the simplest by an explicit rule; fit or convergence failures are
documented and make a candidate ineligible).

Outputs under `artifacts/training/` (git-ignored, deterministic): `fold_results.json/.csv`,
`summary.json/.md` (per-fold metrics, variability, differences versus
`class_weight_balanced`, the selection and its caveats), `selected_config.json`
(parameters, data provenance, software) and `selected_oof_scores.csv` (`fold`,
`row_position` in `development.csv`, `label`, `score`; verified against the folds
and loadable with `fraudlens.training.load_oof_scores`). Exit codes: 0 ok, 1
rejected or failed (including a reference that does not reproduce Stage 6 and no
eligible candidate), 2 unreadable file, 3 a candidate failed, did not converge or
was not applicable. Only the registered development partition is accepted; the
test file is at most hashed. Calibration, threshold selection, a final model and
test evaluation are not part of this stage. See D-010 in
[docs/DECISIONS.md](docs/DECISIONS.md).

## Threshold and final evaluation (Stage 8)

Two separate commands, run in this order after Stage 7:

```powershell
.\.venv\Scripts\python.exe -m fraudlens.evaluation prepare --input data/splits/development.csv
.\.venv\Scripts\python.exe -m fraudlens.evaluation evaluate --input data/splits/test.csv
```

`prepare` does not open the test file. It verifies the Stage 7 selection and its
out-of-sample scores (hashes, candidate and parameters, folds, row positions,
labels, finite scores in [0, 1]; a failure stops with a diagnosis before any
threshold is chosen), chooses the threshold that maximises F1 on those scores
(`score >= threshold`, ties to the highest threshold; F1 is an educational
criterion that combines precision and recall and does not represent operational
costs), compares it with 0.5 per fold, fits a new pipeline on the whole
development partition and writes `pipeline.joblib`, `evaluation_manifest.json`,
`threshold_selection.json` and `.md` under `artifacts/evaluation/`.

`evaluate` checks the manifest, the pipeline hash, the threshold and that the CSV
is the reserved test set, scores it without fitting or changing anything and
writes `test_report.json`, `test_report.md` and `plots/test_pr_curve.png`
(prevalence, Average Precision, ROC-AUC, trapezoidal PR-AUC, precision, recall,
F1, confusion matrix, FP/FN trade-off, limitations). It will not write a second
report in the same place: the test result is the final result of the fixed
configuration and must not be used to tune again. Scores are model scores, not
calibrated probabilities, and the F1 reached on the development folds is
optimistic because those folds also selected the model. Exit codes: 0 ok, 1
rejected or integrity failure, 2 unreadable file. See D-011 in
[docs/DECISIONS.md](docs/DECISIONS.md).

## Model explainability (Stage 9)

```powershell
.\.venv\Scripts\python.exe -m fraudlens.explain --input data/splits/development.csv
```

Explains with SHAP (`shap==0.54.1`) the Class 1 score of the Random Forest saved
in Stage 8. It verifies the SHA-256 of the saved pipeline, the threshold report
and the registered development partition before using them, reads only the
development partition (the full CSV, the test set and modified files are
rejected; the test file is never opened) and does not retrain anything or touch
the Stage 8 pipeline, threshold or test report. Inputs go through the saved
preprocessor and the contributions are aligned with its output names. The
interventional explainer uses a reproducible reference set of 100 development
rows (seed 42); for every explained row the base value plus the sum of the
contributions must reconstruct the score within 1e-6.

It writes under `artifacts/explainability/` (git-ignored, deterministic):
`explanation_report.json/.md` (seed, reference set, tolerance, caveats),
`global_importance.csv` and `plots/global_importance.png` (mean |SHAP| over a
random sample and over Class 1 rows), and `local_explanations.json` and
`plots/local_explanations.png` (the lowest score, the highest score and the cases
nearest to each side of the threshold, with score, threshold and decision).
SHAP values are attributions of the model's score, not causes of fraud; V1 to V28
are anonymised PCA components; scores are not calibrated probabilities; the
explained rows are training rows of the saved model, so their scores are
in-sample. Exit codes: 0 ok, 1 rejected or integrity failure, 2 unreadable file.
See D-012 in [docs/DECISIONS.md](docs/DECISIONS.md).

## Local API (Stage 10)

A local FastAPI service serves the pipeline and threshold fixed in Stage 8. It
does not retrain, does not change the threshold and does not read any CSV: it
needs only the artifacts written by `python -m fraudlens.evaluation prepare`.

```powershell
.\.venv\Scripts\python.exe -m fraudlens.api
```

- **Address:** `http://127.0.0.1:8000` (loopback only; `--port` changes the
  port). Interactive documentation: `http://127.0.0.1:8000/docs`.
- **Artifacts:** `artifacts/evaluation/` (`pipeline.joblib`,
  `evaluation_manifest.json`, `threshold_selection.json`); use `--model-dir` or
  `FRAUDLENS_MODEL_DIR` for another location. `data/splits/split_metadata.json`
  (or `--reservation-manifest` / `FRAUDLENS_RESERVATION_MANIFEST`) is used only to
  cross-check provenance when present; `/health` reports whether that check ran.
- **Startup:** the manifest, the pipeline SHA-256, the threshold report and the
  scikit-learn and NumPy versions are verified, then the pipeline is loaded once.
  The manifest's `selected_candidate` must be a valid name equal to the one in the
  verified threshold report. If a file is missing or was modified, or the identity
  differs, the command exits with code 1 and a clear
  message, and the server does not start. Load only artifacts generated by
  FraudLens: a joblib file can run code when loaded, which is why the hash is
  checked first.
- **`GET /health`:** `{"status": "ok", "model_loaded": true, "model_id": ...,
  "threshold": ..., "provenance_checked_against_reservation": ...}`.
- **`POST /predict`:** a JSON object with exactly `Time`, `Amount` and `V1` to
  `V28`, all finite numbers. Missing or extra fields (including `Class`),
  booleans, text, `null`, `NaN`, infinities (also `1e309`) and numbers beyond the
  model's float32 range get a `422` whose `detail` lists the field and reason but
  never the submitted values. The response has `score`, `threshold`,
  `predicted_class` and `model_id`. `score` is the **uncalibrated** output of
  `predict_proba` for Class 1 (in this Random Forest, the average of the trees'
  estimates; not a calibrated probability) and `predicted_class` is `1` when `score >= threshold`, compared without rounding.
  Request contents are not logged.

Synthetic example (all values invented):

```powershell
$body = @{ Time = 406; Amount = 12.5; V1 = -1.36; V2 = -0.07 }
1..28 | Where-Object { $_ -gt 2 } | ForEach-Object { $body["V$_"] = 0.0 }
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post `
  -ContentType "application/json" -Body ($body | ConvertTo-Json)
```

```json
{"score": 0.0123, "threshold": 0.4480333144627815, "predicted_class": 0,
 "model_id": "rf_max_depth_16-5b6cccc8ae46"}
```

(The score shown is illustrative; the real value depends on the saved model.)
The threshold is an educational F1 criterion, not an operational one, and the
service is a local prototype, not a production system. See D-013 in
[docs/DECISIONS.md](docs/DECISIONS.md).

## Local dashboard (Stage 11)

A Streamlit and Plotly dashboard with three views. Run both commands from the
repository root, each in its own terminal:

```powershell
# 1. API on http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m fraudlens.api
# 2. Dashboard on http://127.0.0.1:8501
.\.venv\Scripts\python.exe -m streamlit run fraudlens/dashboard.py
```

`.streamlit/config.toml` binds the dashboard to 127.0.0.1 and turns off usage
statistics; it applies when the command is run from the repository root. Stop
each program with `Ctrl+C`.

- **Transaction scoring:** checks `GET /health`, then sends the 30 variables
  (`Time` and `Amount` apart from `V1` to `V28`, all editable) to
  `POST /predict`. "Load synthetic example" fills an invented transaction. It
  shows the API's score, threshold and class, and the distance to the threshold.
  The dashboard never decides the class. The score is uncalibrated, not a
  probability of fraud.
- **Model performance:** the official Stage 8 test report: Average Precision,
  precision, recall, F1, confusion matrix, counts and the test context.
- **Explainability:** the Stage 9 report: global importance and local
  *development* cases. They do not explain the transaction you submitted.

The dashboard never loads the pipeline, reads no CSV, retrains nothing and cannot
change the threshold. It reads only `artifacts/evaluation/test_report.json` and
`artifacts/explainability/explanation_report.json`. A report is shown only if its
candidate, pipeline hash and threshold match the model reported by `/health`;
otherwise (missing, damaged, wrong value types, another model, or API down) that
view says it is not available, and scoring keeps working while the API does.
Settings (environment variables): `FRAUDLENS_API_URL` (loopback only, default
`http://127.0.0.1:8000`; use it if you change the API `--port`),
`FRAUDLENS_EVALUATION_DIR`, `FRAUDLENS_EXPLAINABILITY_DIR`. Requests time out
after 5 seconds. See D-014 in [docs/DECISIONS.md](docs/DECISIONS.md).

## Run with Docker Compose (Stage 12)

Two services from one Python 3.12 image: `api` and `dashboard`, published only on
the host's 127.0.0.1. **Not yet built or run**: the files are checked only
by static tests.

Required files (git-ignored, produced by the earlier stages from your own copy of
the dataset); Compose fails if one is missing:

| File | Used by | Written by |
|---|---|---|
| `artifacts/evaluation/` (`pipeline.joblib`, `evaluation_manifest.json`, `threshold_selection.json`) | api | `fraudlens.evaluation prepare` |
| `data/splits/split_metadata.json` (hashes only) | api | `fraudlens.reserve` |
| `artifacts/evaluation/test_report.json` | dashboard | `fraudlens.evaluation evaluate` |
| `artifacts/explainability/explanation_report.json` | dashboard | `fraudlens.explain` |

All are mounted read-only. No CSV is mounted, nothing is trained and the threshold
cannot change. The image holds code and pinned dependencies only
(`.dockerignore` is an allow-list).

```powershell
docker compose config --quiet          # validate
docker compose up --build -d           # build and start
docker compose ps                      # both should become "healthy"
docker compose logs api                # a clear message if an artifact is rejected
docker compose down                    # stop and remove
```

Open `http://127.0.0.1:8501` (dashboard) and `http://127.0.0.1:8000/docs` (API).
Stop a locally started API or dashboard first: they use the same ports. Inside
Compose, `FRAUDLENS_DEPLOYMENT=compose` makes the services listen on the
container network and lets the dashboard call `http://api:8000`; without it, both
stay loopback-only. On a Linux host the artifact files must be readable by user
id 10001.

### Check that both use the same model

1. `http://127.0.0.1:8000/health` returns `model_id` = selected candidate plus the
   first 12 characters of the pipeline SHA-256, and the threshold.
2. The dashboard's "API ready" banner shows the same `model_id`, and the
   performance and explainability views appear only if their reports carry that
   identifier and threshold.
3. Compare the files with the reference below:

```powershell
Get-FileHash -Algorithm SHA256 artifacts\evaluation\pipeline.joblib
docker compose exec api sha256sum artifacts/evaluation/pipeline.joblib
```

Reference for the model version of this repository state:

- `model_id`: `rf_max_depth_16-5b6cccc8ae46`, threshold `0.4480333144627815`
- SHA-256, `pipeline.joblib`:
  `5b6cccc8ae46e262fe6196229b8e6a39cc39c139e8a3124de877068b4616b71c`
- `evaluation_manifest.json`:
  `b9f05f7a4f48906b9cf17734d6f893cd099d6a464cbd02c02d6e721903b040ec`
- `threshold_selection.json`:
  `fb2af944f0370c0f64d3b5a952a3fe519523ef2619abf771a1b97d35ac73e7b1`
- `test_report.json`:
  `b14a37d4fa875ec220c0b3ec8cbfbdadf02a2d0012f01f4609918df5a972152c`
- `explanation_report.json`:
  `314e3de1164d31961cd3ac4533eb4f9104c1f1677192eaa2cc8d02f08dab0ab4`
- `split_metadata.json`:
  `c25569d40bafbfeaf8174a5885e3d83aa9452c2637e4092ede1cc8b655b643db`

A regenerated model is a new version: record its identifier and hashes here.

## Continuous integration

[.github/workflows/ci.yml](.github/workflows/ci.yml) installs
`requirements-dev.txt` with `constraints.txt` on Python 3.12 and runs Ruff check,
Ruff format --check, pip check and Pytest on synthetic data, without the dataset
or local artifacts. If a step fails, the Pytest log with its traceback is kept as
the `pytest-log` artifact. It has not run on GitHub yet (nothing is committed or
pushed).

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
```

Tests use small synthetic CSVs only; they do not need the real dataset.

## Project documents

- [docs/ROADMAP.md](docs/ROADMAP.md): official stage order and data policy.
- [docs/DECISIONS.md](docs/DECISIONS.md): recorded decisions.