# Roadmap

Official stage order.

0. Project Foundation
1. Data Ingestion & Validation
2. Exploratory Data Analysis
3. Data Splitting & Leakage Prevention
4. Preprocessing & Feature Engineering
5. Baseline Models
6. Imbalanced Learning
7. Model Training & Comparison
8. Evaluation & Threshold Optimization
9. Model Explainability
10. FastAPI Backend
11. Professional Dashboard
12. Docker, Testing & MLOps
13. GitHub Portfolio Release

## Data and leakage policy

- Profiling of the full dataset is limited to structural validation (Stage 1).
- Before any EDA that could influence modeling, the test set must be reserved
  and the work done on the development set only.
- Stage 3 formalizes the validation strategy and justifies how it treats
  temporal order and duplicates.
- Fitting of transformations and resampling will be limited to the training
  part of each split or fold.
- The test set stays reserved until the model, hyperparameters and threshold
  are fixed.

Rationale recorded in [DECISIONS.md](DECISIONS.md).