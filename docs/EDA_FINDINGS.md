# EDA findings (Stage 2, development partition only)

Source: `python -m fraudlens.eda` on `data/splits/development.csv`
(227,846 rows, Time 0-145,248 s). The test set was not used. Reservation
rationale: [DECISIONS.md](DECISIONS.md) (D-005). Generated tables and plots are
in `artifacts/eda/` (git-ignored). V1-V28 are anonymized PCA components, so
every association below is descriptive, not causal.

## Observations

- **Class imbalance:** 417 Class 1 rows (0.183%) against 227,429 Class 0, about
  545 to 1. Plots use log scales so the minority class stays visible.
- **Quality:** no missing cells, no negative Amount, columns numeric. 1,567 rows
  have Amount 0 (0.68% of Class 0, 5.3% of Class 1). The file is already ordered
  by Time.
- **Exact duplicates:** 840 extra duplicate rows (822 Class 0, 18 Class 1) in
  622 groups, all sharing the same Time. No group has conflicting Class.
  Nothing was removed.
- **Amount:** strongly right-skewed (Class 0 skew 14.1, max 19,656.53).
  Median 23.42 for Class 0 and 12.31 for Class 1, similar means (90.8 vs 125.7).
  Class 1 concentrates on round values: 25% of Class 1 rows have Amount exactly
  1.00 versus about 4.9% of Class 0.
- **Time:** a clear day/night cycle in volume (about 1,000 to 10,000 transactions
  per hour). The hourly Class 1 share varies (roughly 0 to 2%) with few Class 1
  rows per hour, so those shares are noisy.
- **V1-V28:** correlations between V features are small (max |r| 0.063), as
  expected for PCA components. Largest correlations with Amount: V2 (0.54); with
  Time: V3 (0.40). Class mean differences are largest for V17, V14, V12, V10
  and V16 (about 5 to 8.5 overall standard deviations); V22, V25 and V13 show
  almost none.

## Open questions for modeling

- How should duplicates be handled (all exact duplicates share a Time), and how
  much do the 1,722 test rows repeating development records (Amount and V
  identical at another Time) affect evaluation? (Stage 3)
- A single temporal holdout has only one test period. Which validation scheme
  inside development respects time order? (Stage 3)
- Do the hourly Class 1 patterns, based on very few events, reflect a stable
  signal or noise? Does Time itself belong in a model?
- Amount is heavily skewed and has spikes at round values: is a transformation
  needed, and what is its effect on each model family? (Stage 4)
- With 417 minority rows, metrics will be high-variance. Which metrics suit the
  imbalance? (Stages 6 and 8)