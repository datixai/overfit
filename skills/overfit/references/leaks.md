# Leak field guide

Each entry: what it looks like, how to confirm it, the standard fix. The scanner check id is in brackets when the scanner covers it.

## Duplicate rows across the split [duplicate_rows]
- Looks like: an export ran twice, events logged twice, augmented copies, the same item listed under two ids.
- Confirm: hash the feature columns (ignore ids and timestamps) and count test rows whose hash is in train.
- Fix: `df.drop_duplicates(subset=features)` before splitting. If repeats are real (the same customer returns), split by entity instead.

## A column that contains the answer [target_proxy]
- Looks like: one feature with near-perfect power on its own. Names like `refund_issued`, `final_status`, `days_to_close`, `diagnosis_code`, `cancellation_reason`.
- Confirm: ask "when is this value written?". If after the outcome, it leaks.
- Fix: drop it, or replace it with the version known at the prediction moment (the status as of that date).

## A target rebuilt from two columns [target_formula]
- Looks like: `price_per_sqft` next to `sqft`, `total` next to `quantity`, `bmi` next to `height` when predicting weight.
- Confirm: regress log(target) on the log of the two columns; near-perfect fit means one is derived from the target.
- Fix: drop the derived column.

## Training on the future [time_leak, random_time_split]
- Looks like: random `train_test_split` or shuffled KFold on time-ordered data; train dates later than test dates.
- Confirm: compare `train[date].max()` with `test[date].min()`.
- Fix: sort by time, split at a cutoff date (`shuffle=False`), or `TimeSeriesSplit`. Leave a gap equal to the forecast horizon if labels take time to mature.

## Lag and window features that peek (manual)
- Looks like: `shift(-1)`, `rolling(..., center=True)`, a 1-day lag for a 7-day-ahead forecast.
- Confirm: for one row, list the dates each feature uses; any date after the prediction moment leaks.
- Fix: lag by at least the forecast horizon; use only past windows.

## Same entity on both sides [group_leak]
- Looks like: several rows per patient, user, device, store or session and a random row split.
- Confirm: count test rows whose entity also appears in train.
- Fix: `GroupShuffleSplit` or `GroupKFold` with `groups=df[entity]`. Report the score per new entity.

## Preprocessing fitted on all rows [fit_before_split, impute_before_split]
- Looks like: `scaler.fit_transform(X)`, `SelectKBest().fit(X, y)`, `PCA().fit(X)`, `df.fillna(df.mean())`, `TfidfVectorizer().fit(all_text)` before the split or outside cross validation.
- Confirm: the fit call comes before the split line, or outside the CV loop.
- Severity: feature selection and target encoding are HIGH (they use labels). Scaling and imputing are MEDIUM (small effect on large stable data, larger on small or shifting data).
- Fix: split first, or wrap the steps in a `Pipeline` so each fold fits on its own training part.

## Oversampling before the split [resample_before_split]
- Looks like: `SMOTE().fit_resample(X, y)` or `RandomOverSampler` before `train_test_split`.
- Confirm: resampling line comes before the split.
- Fix: resample only the training part, inside an `imblearn.pipeline.Pipeline` during cross validation.

## Fitting on the test set [fit_on_test]
- Looks like: `model.fit(X_test, y_test)`, `scaler.fit(X_test)`, `eval_set=[(X_test, y_test)]` for early stopping.
- Fix: fit on train; use a separate validation split for early stopping.

## Choosing by the test score [test_selection]
- Looks like: a loop over models, seeds, features or thresholds that keeps the best test score.
- Confirm: the test set appears inside the loop and a "best" variable is updated from it.
- Fix: choose with a validation split or `GridSearchCV` on train, then score the winner on test once.

## Target statistics per group [group_target_stats]
- Looks like: `df["city_risk"] = df.groupby("city")["defaulted"].transform("mean")` before the split.
- Confirm: the groupby is indexed by the target column. The smaller the groups, the bigger the leak.
- Fix: split first, then cross-fit on train: `TargetEncoder(cv=KFold(5, shuffle=True, random_state=0))` inside a Pipeline. A plain train-only mean still leaks each row's own label inside train and understates the honest score.

## Other features computed over the whole dataset (manual)
- Looks like: group averages of outcome-related fields (not the target itself), global ranks, rolling stats over all rows.
- Fix: compute inside each training fold.

## Label defined with future data (manual)
- Looks like: "churned = no activity in the next 90 days" while features include activity from those 90 days.
- Fix: freeze features at the prediction date; build labels only from what happens after it.

## Ids or order that encode the label (manual)
- Looks like: rows sorted by outcome, then a row number or auto-increment id used as a feature; file names containing the class.
- Fix: drop ids and order-derived features; shuffle before assigning ids.
