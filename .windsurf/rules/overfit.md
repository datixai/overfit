---
trigger: model_decision
description: Apply when training, evaluating or reporting a machine learning model
---

# Overfit
Compact version of `skills/overfit/SKILL.md` for agents that read a rules file. Apply it whenever you train, evaluate, review or report a machine learning model, and whenever a score looks too good.

A great score is a claim. Try to break it before anyone else does. If the checks pass, say so. Never call a project trustworthy for checks you did not run.

## Before trusting any metric
1. Name the target, the split line, the metric line, and the prediction moment (what is known when the model is used).
2. Note whether rows are time-ordered (forecasting) and whether several rows share an entity (user, patient, device, store).
3. If `skills/overfit/scripts/overfit_scan.py` exists, run it:
   `python skills/overfit/scripts/overfit_scan.py --train train.csv --test test.csv --target <y> [--time <date>] [--group <entity>] --code <scripts>`
   (or `--data data.csv` when there is no saved split). Exit 0 TRUSTWORTHY, 1 SUSPECT, 2 LEAKING.

## Leaks to look for
- The same rows in train and test (exports run twice, repeated events).
- A column known only after the outcome, or a target rebuilt from two columns (price_per_sqft next to sqft).
- Random splits on time-ordered data; lag features shorter than the horizon; `shift(-1)`; centred windows.
- The same entity on both sides of the split: use GroupKFold or GroupShuffleSplit.
- Scalers, imputers, encoders, PCA, feature selection or SMOTE fitted before the split or outside cross validation: use a Pipeline.
- Anything fitted on test data, early stopping on test, thresholds or models picked by test score.
- Group statistics, target encoding or ranks computed over all rows; labels defined with future data; ids or row order that encode the label.

## Report
Verdict (TRUSTWORTHY, SUSPECT or LEAKING), then findings by severity, each with `file:line` or column, why it leaks in terms of the prediction moment, and the fix. End with "Checked:" and "Not checked:". Never invent an honest score: rerun the user's own training after the minimal fix, or say it was not measured. Fix only after the user agrees.
