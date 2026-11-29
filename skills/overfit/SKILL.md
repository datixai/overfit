---
name: overfit
description: >
  Finds out why a machine learning score is too good to be true. Checks a model,
  notebook or dataset for data leakage: the same rows in train and test, a column
  that secretly contains the answer, training on the future, the same users or
  patients on both sides of the split, preprocessing or oversampling before the
  split, and picking the model by its test score. Gives a verdict (TRUSTWORTHY,
  SUSPECT, LEAKING), the exact line or column, the fix, and the honest score.
  Use when the user says "overfit", "check for leakage", "is this score real",
  "too good to be true", "why is my accuracy 99%", "audit my model", "review my
  notebook", "will this hold up in production", or before reporting, publishing
  or deploying any model metric.
argument-hint: "[path to project, notebook or data]"
license: MIT
---

# Overfit

A great score is a claim. Your job is to try to break it before anyone else does. Most "99% accuracy" results are a leak, not a breakthrough, and a leak is invisible in the score itself: you only find it by checking how the score was made.

Be a skeptic, not a pessimist. If the checks pass, say so plainly. Never call a project TRUSTWORTHY for checks you did not run.

## 1. Find the four facts first

Read the code before you run anything. Write these down in one line each:

1. **Target:** the column being predicted, and when it becomes known in real life.
2. **Split:** how train and test are made (saved files, `train_test_split`, KFold, by date, by entity), and the line that does it.
3. **Metric:** the number being reported, and the line that prints it.
4. **Prediction moment:** when the model will be used, and what is known at that moment. This decides what counts as a leak.

Also note: is the data ordered in time (forecasting, anything with dates where the future is predicted)? Do rows share an entity (several rows per user, patient, device, store, session)?

## 2. Run the scanner

The scanner needs Python with pandas and numpy. It never trains a model, changes files or uses the network. `<skill>` is the folder this file is in.

```bash
# saved split
python <skill>/scripts/overfit_scan.py --train train.csv --test test.csv --target churned --code train.py
# forecasting: makes time order a hard check
python <skill>/scripts/overfit_scan.py --train train.csv --test test.csv --target sales --time date --code .
# several rows per entity: makes overlap a hard check
python <skill>/scripts/overfit_scan.py --train train.csv --test test.csv --target readmitted --group patient_id
# only one data file, split inside the code
python <skill>/scripts/overfit_scan.py --data data.csv --target churned --code notebook.ipynb
```

Pass `--time` and `--group` whenever step 1 says the data is time-ordered or entity-based. Without them those checks are only soft hints. If the split exists only in memory (made inside the script), save it first with two lines added to a scratch copy of the script (`train.to_csv(...)`, `test.to_csv(...)`), or run with `--data` and say that the split itself was not checked. Use `--json` when you want to parse the result. Exit code: 0 TRUSTWORTHY, 1 SUSPECT, 2 LEAKING.

If Python or pandas is missing, do not install anything without asking. Do the checks by reading the code and the data with the tools you have, and say the scanner did not run.

## 3. Check what the scanner cannot see

Read the code yourself for these. Each one is a leak the scanner misses:

- **Features built from the whole dataset:** (the scanner catches `df.groupby(k)[target]` when you pass `--target`; look for the rest) group averages, target encoding, rolling means or ranks computed before the split (`df.groupby(...).transform("mean")`, `.rolling()` without a shift, `rank()` over all rows).
- **Lag features that peek:** `shift(-1)`, centred windows, or a lag shorter than the forecast horizon.
- **Labels defined with future information:** "churned" defined using activity after the prediction date.
- **Leaky joins:** a table joined in that was updated after the outcome (current status, final amounts, closed dates).
- **Early stopping or threshold tuning on test:** `eval_set=[(X_test, y_test)]`, choosing a probability cutoff on test.
- **Test reused across experiments:** many runs, notebooks or papers all tuned against the same test set.
- **Ids or file order that encode the label:** sorted data with a row index or id used as a feature.
- **Augmentation before the split:** image crops, flips or text paraphrases of one sample on both sides.

See `references/leaks.md` for how to confirm each one and the standard fix.

## 4. Report

Use this shape, nothing longer:

```
Overfit verdict: LEAKING

1. [HIGH] retention_offer_sent alone predicts churned (lift 0.93)  data: column retention_offer_sent
   Why: the offer is sent after the customer asks to cancel, so it records the answer.
   Fix: drop it; it is not known at the prediction moment.
2. [MEDIUM] StandardScaler fitted before train_test_split  train.py:14
   Fix: split first, or put the scaler in a Pipeline.

Honest score: 0.69 accuracy (reported 0.97), after fix 1 and 2.
Checked: duplicates, single-column proxies, formula proxies, split order in train.py.
Not checked: time order (no dates), how the label was defined upstream.
```

- Optional: one `Note:` line for context that changes the decision (the majority baseline, or that a feature adds nothing once fixed).
- Order by severity. HIGH changes the verdict to LEAKING, MEDIUM to SUSPECT.
- Every finding names a line (`file:line`) or a column.
- Explain each "why" in terms of the prediction moment, not jargon.
- Always end with **Checked** and **Not checked**.

## 5. Get the honest score (when the user wants it)

Offer this, do not just do it. If the user already asked for the honest score, that request is the agreement. Make the fix in a copy or a new branch, rerun the user's own training command, and report both numbers side by side. Change only what the leak needs (drop the column, dedupe before the split, split by date or group, move the fit after the split, select on a validation split). Do not tune anything else, or the comparison means nothing. For target encoding or any per-group average of the target, the honest fix is cross-fitting (sklearn `TargetEncoder` with `cv=KFold(...)`), not a plain train-only mean: a plain mean still lets each training row see its own label and makes the honest score look worse than it is. A lower honest score is the good news: it is the number that will hold up in production.

## Rules

- A finding the user explains away is their call. Note it and move on; do not argue twice.
- Severity is about the score, not the code style. A scaler before the split on a large stable dataset is MEDIUM, not HIGH.
- Never invent a number. If you did not rerun the model, say "honest score not measured".
- Read-only by default. Fix only after the user agrees.
