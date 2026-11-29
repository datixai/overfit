#!/usr/bin/env python3
"""Overfit scanner: finds the reasons a machine learning score is too good to be true.

Data checks (need pandas and numpy, nothing else):
  duplicate rows shared by train and test, single features that predict the target
  almost perfectly, training rows from after the test period, entities (users,
  patients, devices) that sit on both sides of the split.

Code checks (standard library only):
  preprocessing fitted before the split, oversampling before the split, imputing
  with full-data statistics, fitting anything on the test set, choosing a model by
  its test score, random splits on time-ordered data.

It never trains a model, never changes a file and never uses the network.

Exit codes: 0 TRUSTWORTHY, 1 SUSPECT, 2 LEAKING, 3 usage error.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

SEVERITY_RANK = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}

PREPROCESSORS = {
    "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "Normalizer",
    "QuantileTransformer", "PowerTransformer", "SimpleImputer", "KNNImputer",
    "IterativeImputer", "OneHotEncoder", "OrdinalEncoder", "TargetEncoder",
    "LabelEncoder", "PCA", "TruncatedSVD", "SelectKBest", "SelectPercentile",
    "RFE", "RFECV", "VarianceThreshold", "SelectFromModel", "TfidfVectorizer",
    "CountVectorizer", "HashingVectorizer", "KBinsDiscretizer", "PolynomialFeatures",
}
SAMPLERS = {
    "SMOTE", "ADASYN", "BorderlineSMOTE", "SVMSMOTE", "RandomOverSampler",
    "RandomUnderSampler", "SMOTEENN", "SMOTETomek", "NearMiss",
}
SPLITTERS = {"train_test_split", "cross_val_score", "cross_validate", "cross_val_predict"}
SPLIT_METHODS = {"split"}  # KFold().split, TimeSeriesSplit().split and friends
TEST_NAME = re.compile(r"(^|_)(test|tst|holdout)($|_)|^x_?te$|^y_?te$", re.IGNORECASE)
GROUP_NAME = re.compile(
    r"(^|_)(id|uid|uuid|user|customer|client|patient|subject|account|member|"
    r"session|device|household|store|player|student|company)(_?id)?($|_)",
    re.IGNORECASE,
)
TIME_NAME = re.compile(r"(date|time|timestamp|_at$|^at_|day|month|year|week)", re.IGNORECASE)
LEAKY_NAME = re.compile(
    r"(outcome|result|final|after|post_|_post|label|target|approved|status|"
    r"refund|cancel|churned|diagnos|resolution|closed|paid|default)",
    re.IGNORECASE,
)


@dataclass
class Finding:
    check: str
    severity: str
    title: str
    evidence: str
    fix: str
    where: str = ""


@dataclass
class Report:
    verdict: str = "TRUSTWORTHY"
    findings: list = field(default_factory=list)
    checked: list = field(default_factory=list)
    not_checked: list = field(default_factory=list)

    def add(self, finding: Finding) -> None:
        self.findings.append(finding)

    def finish(self) -> "Report":
        top = max((SEVERITY_RANK[f.severity] for f in self.findings), default=0)
        self.verdict = "LEAKING" if top == 3 else "SUSPECT" if top == 2 else "TRUSTWORTHY"
        self.findings.sort(key=lambda f: -SEVERITY_RANK[f.severity])
        return self


# ---------------------------------------------------------------- data checks

def _load(path: str):
    import pandas as pd

    p = Path(path)
    if p.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(p)
    if p.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(p)
    return pd.read_csv(p, sep=None, engine="python") if p.suffix.lower() == ".txt" else pd.read_csv(p)


def _row_hashes(df, cols):
    import pandas as pd

    norm = df[cols].copy()
    for c in cols:
        if pd.api.types.is_float_dtype(norm[c]):
            norm[c] = norm[c].round(8)
    return pd.util.hash_pandas_object(norm.astype(str), index=False)


def check_duplicates(train, test, target, report: Report, ignore: set) -> None:
    cols = [c for c in train.columns if c != target and c in test.columns and c not in ignore]
    if not cols:
        return
    report.checked.append("duplicate rows across train and test")
    tr = set(_row_hashes(train, cols))
    te = _row_hashes(test, cols)
    shared = int(te.isin(tr).sum())
    if shared == 0:
        return
    share = shared / len(test)
    sev = "HIGH" if share >= 0.01 else "LOW"
    report.add(Finding(
        check="duplicate_rows",
        severity=sev,
        title=f"{shared} test rows ({share:.1%}) also appear in train",
        evidence=f"Exact match on {len(cols)} feature columns. The model is graded on rows it already saw.",
        fix="Drop duplicates before splitting (df.drop_duplicates(subset=features)), then split. "
            "If duplicates are real repeated events, split by the entity instead (GroupShuffleSplit).",
    ))


def _is_classification(y) -> bool:
    import pandas as pd

    if not pd.api.types.is_numeric_dtype(y):
        return True
    return y.nunique() <= max(20, int(0.01 * len(y))) and (y.dropna() % 1 == 0).all()


def _single_feature_power(xtr, ytr, xte, yte, classification: bool):
    """Learn target per bin of one feature on train, score that lookup on test.

    Classification returns lift over the majority baseline in [-inf, 1] where 1 is perfect.
    Regression returns R squared on test.
    """
    import numpy as np
    import pandas as pd

    if pd.api.types.is_numeric_dtype(xtr) and xtr.nunique() > 20:
        try:
            _, edges = pd.qcut(xtr, q=20, retbins=True, duplicates="drop")
        except ValueError:
            return None
        edges[0], edges[-1] = -np.inf, np.inf
        btr = pd.cut(xtr, edges, labels=False)
        bte = pd.cut(xte, edges, labels=False)
    else:
        btr, bte = xtr.astype(str), xte.astype(str)
    frame = pd.DataFrame({"b": btr.values, "y": ytr.values}).dropna()
    if frame.empty:
        return None
    if classification:
        base_label = ytr.mode().iloc[0]
        lookup = frame.groupby("b")["y"].agg(lambda s: s.mode().iloc[0])
        pred = pd.Series(bte.values).map(lookup).fillna(base_label)
        acc = float((pred.values == yte.values).mean())
        base = float((yte.values == base_label).mean())
        return (acc - base) / (1 - base) if base < 1 else None
    lookup = frame.groupby("b")["y"].mean()
    pred = pd.Series(bte.values).map(lookup).fillna(float(ytr.mean())).values
    ss_res = float(((yte.values - pred) ** 2).sum())
    ss_tot = float(((yte.values - yte.values.mean()) ** 2).sum())
    return 1 - ss_res / ss_tot if ss_tot > 0 else None


def check_target_proxies(train, test, target, report: Report, ignore: set) -> None:
    import pandas as pd

    y_tr, y_te = train[target], test[target]
    mask_tr, mask_te = y_tr.notna(), y_te.notna()
    classification = _is_classification(y_tr[mask_tr])
    report.checked.append("single features that predict the target on their own")
    for col in train.columns:
        if col == target or col in ignore or col not in test.columns:
            continue
        x_tr, x_te = train.loc[mask_tr, col], test.loc[mask_te, col]
        if x_tr.nunique() <= 1:
            continue
        unique_ratio = x_tr.nunique() / max(len(x_tr), 1)
        if not pd.api.types.is_numeric_dtype(x_tr) and unique_ratio > 0.5:
            continue  # free text or row ids: lookup cannot generalise, skip
        score = _single_feature_power(x_tr, y_tr[mask_tr], x_te, y_te[mask_te], classification)
        if score is None:
            continue
        metric = "lift over baseline" if classification else "R squared"
        high, medium = (0.9, 0.7) if classification else (0.95, 0.85)
        hint = " Its name also suggests it is recorded after the outcome." if LEAKY_NAME.search(col) else ""
        if score >= high:
            report.add(Finding(
                check="target_proxy",
                severity="HIGH",
                title=f"'{col}' alone predicts '{target}' ({metric} {score:.2f} on test)",
                evidence="A single column that nearly answers the question is almost always the answer "
                         "leaking in: recorded after the outcome, derived from it, or a re-coded copy." + hint,
                fix=f"Confirm when '{col}' becomes known. If it is not available at prediction time, drop it.",
                where=col,
            ))
        elif score >= medium:
            report.add(Finding(
                check="target_proxy",
                severity="MEDIUM",
                title=f"'{col}' is unusually strong on its own ({metric} {score:.2f} on test)",
                evidence="Strong single features can be legitimate, but this is worth one question." + hint,
                fix=f"Check that '{col}' exists before the prediction is made and is not derived from '{target}'.",
                where=col,
            ))


def check_target_formula(train, test, target, report: Report, ignore: set) -> None:
    """Regression only: is the target (almost) a product or ratio of two features?

    Catches leaks such as price_per_sqft next to sqft, which no single column shows.
    """
    import numpy as np
    import pandas as pd

    if _is_classification(train[target].dropna()):
        return
    cols = [c for c in train.columns if c != target and c not in ignore and c in test.columns
            and pd.api.types.is_numeric_dtype(train[c]) and train[c].nunique() > 20][:30]
    if len(cols) < 2:
        return
    # logs need positive values: keep the rows where target and candidates are all > 0
    keep_tr = (train[[target] + cols] > 0).all(axis=1)
    keep_te = (test[[target] + cols] > 0).all(axis=1)
    if keep_tr.mean() < 0.9 or keep_te.mean() < 0.9:
        return
    train, test = train[keep_tr], test[keep_te]
    y_tr, y_te = train[target], test[target]
    report.checked.append("target rebuilt from two features (product or ratio)")
    ly_tr, ly_te = np.log(y_tr.values), np.log(y_te.values)
    best = None
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            A_tr = np.column_stack([np.ones(len(train)), np.log(train[a].values), np.log(train[b].values)])
            A_te = np.column_stack([np.ones(len(test)), np.log(test[a].values), np.log(test[b].values)])
            coef, *_ = np.linalg.lstsq(A_tr, ly_tr, rcond=None)
            res = ly_te - A_te @ coef
            r2 = 1 - float((res ** 2).sum()) / float(((ly_te - ly_te.mean()) ** 2).sum())
            if best is None or r2 > best[0]:
                best = (r2, a, b)
    if best and best[0] >= 0.98:
        r2, a, b = best
        report.add(Finding(
            check="target_formula", severity="HIGH",
            title=f"'{target}' is almost exactly a formula of '{a}' and '{b}' (R squared {r2:.3f} in log space)",
            evidence="One of the two columns is probably derived from the target, for example a per-unit "
                     "price next to the unit count.",
            fix=f"Find which of '{a}' or '{b}' is computed from '{target}' and drop it.",
            where=f"{a}, {b}",
        ))


def _parse_time(series):
    import pandas as pd

    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series):
        return None
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    return parsed if parsed.notna().mean() > 0.95 else None


def check_time(train, test, time_col, explicit: bool, report: Report) -> None:
    t_tr, t_te = _parse_time(train[time_col]), _parse_time(test[time_col])
    if t_tr is None or t_te is None:
        if explicit:
            report.not_checked.append(f"time order: could not read '{time_col}' as dates")
        return
    report.checked.append(f"time order on '{time_col}'")
    cutoff = t_te.min()
    late = int((t_tr > cutoff).sum())
    if late == 0:
        return
    share = late / len(train)
    report.add(Finding(
        check="time_leak",
        severity="HIGH" if explicit else "LOW",
        title=f"{late} train rows ({share:.1%}) are dated after the first test row",
        evidence=f"Train runs to {t_tr.max()}, test starts at {cutoff}. "
                 + ("The model learns from the future it is asked to predict."
                    if explicit else
                    "Only a problem if this is a forecasting task; pass --time to make it a hard check."),
        fix="Split by time: train on everything before a cutoff date, test on everything after "
            "(or TimeSeriesSplit for cross validation).",
        where=time_col,
    ))


def check_groups(train, test, group_col, explicit: bool, report: Report) -> None:
    g_tr, g_te = set(train[group_col].dropna()), test[group_col].dropna()
    if not explicit and train[group_col].nunique() >= 0.95 * len(train):
        return  # one row per entity, nothing to leak
    report.checked.append(f"entities on both sides of the split ('{group_col}')")
    shared = g_te[g_te.isin(g_tr)]
    if shared.empty:
        return
    share = len(shared) / len(g_te)
    report.add(Finding(
        check="group_leak",
        severity="HIGH" if explicit or share >= 0.2 else "MEDIUM",
        title=f"{shared.nunique()} '{group_col}' values appear in both train and test "
              f"({share:.0%} of test rows)",
        evidence="Rows from the same entity are correlated. The test score measures how well the model "
                 "remembers known entities, not how it handles new ones.",
        fix=f"Split by entity: GroupShuffleSplit or GroupKFold with groups=df['{group_col}'].",
        where=group_col,
    ))


def run_data_checks(args, report: Report) -> None:
    import numpy as np

    if args.data:
        df = _load(args.data)
        if args.target not in df.columns:
            raise SystemExit(f"target '{args.target}' is not a column of {args.data}")
        ignore = set(args.ignore) | {c for c in df.columns if GROUP_NAME.search(c) and df[c].nunique() >= 0.95 * len(df)}
        feats = [c for c in df.columns if c != args.target and c not in ignore]
        if feats:
            report.checked.append("duplicate rows inside the data file")
            dup = int(_row_hashes(df, feats).duplicated().sum())
            if dup:
                share = dup / len(df)
                report.add(Finding(
                    check="duplicate_rows", severity="HIGH" if share >= 0.01 else "LOW",
                    title=f"{dup} rows ({share:.1%}) repeat another row's features",
                    evidence="A random split puts copies on both sides, so the model is graded on rows it saw.",
                    fix="Drop duplicates before splitting, or split by the entity the copies belong to.",
                ))
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(df))
        cut = int(0.7 * len(df))
        train, test = df.iloc[idx[:cut]], df.iloc[idx[cut:]]
        report.not_checked.append(
            "time order and entity overlap of YOUR split (only one file was given; "
            "pass --train and --test to check the split itself)")
        check_target_proxies(train, test, args.target, report, set(args.ignore))
        check_target_formula(train, test, args.target, report, set(args.ignore))
        return

    train, test = _load(args.train), _load(args.test)
    for name, df in (("train", train), ("test", test)):
        if args.target not in df.columns:
            raise SystemExit(f"target '{args.target}' is not a column of the {name} file")
    ignore = set(args.ignore)

    time_cols = [args.time] if args.time else [
        c for c in train.columns if c != args.target and TIME_NAME.search(c) and c in test.columns
        and _parse_time(train[c]) is not None]
    group_cols = [args.group] if args.group else [
        c for c in train.columns if c != args.target and GROUP_NAME.search(c) and c in test.columns]
    # ids and timestamps are usually unique per row and would hide real duplicates
    check_duplicates(train, test, args.target, report, ignore | set(time_cols) | set(group_cols))
    check_target_proxies(train, test, args.target, report, ignore | set(group_cols) | set(time_cols))
    check_target_formula(train, test, args.target, report, ignore | set(group_cols) | set(time_cols))
    for c in time_cols:
        check_time(train, test, c, explicit=bool(args.time), report=report)
    for c in group_cols:
        check_groups(train, test, c, explicit=bool(args.group), report=report)
    if not args.time:
        report.not_checked.append("time order as a hard check (pass --time if this is forecasting)")
    if not args.group:
        report.not_checked.append("entity overlap as a hard check (pass --group if rows share an entity)")


# ---------------------------------------------------------------- code checks

def _read_source(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".ipynb":
        nb = json.loads(text)
        cells = []
        for cell in nb.get("cells", []):
            if cell.get("cell_type") == "code":
                src = cell.get("source", "")
                src = "".join(src) if isinstance(src, list) else src
                # drop shell and magic lines so the notebook parses as Python
                cells.append("\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%"))))
        return "\n\n".join(cells)
    return text


def _call_name(func) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _first_arg_name(call: ast.Call) -> str:
    if not call.args:
        return ""
    a = call.args[0]
    while isinstance(a, (ast.Subscript, ast.Attribute)):
        a = a.value
    return a.id if isinstance(a, ast.Name) else ""


def _names_in(node) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


class _CodeScan(ast.NodeVisitor):
    def __init__(self):
        self.instances = {}        # variable -> class name it was built from
        self.split_line = None
        self.split_calls = []
        self.fits = []             # (line, class, method)
        self.test_fits = []        # (line, receiver text)
        self.fillna_full = []      # line
        self.selection_loops = []  # line

    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call):
            cls = _call_name(node.value.func)
            for t in node.targets:
                if isinstance(t, ast.Name):
                    self.instances[t.id] = cls
        self.generic_visit(node)

    def _receiver_class(self, func) -> str:
        if not isinstance(func, ast.Attribute):
            return ""
        v = func.value
        if isinstance(v, ast.Call):
            return _call_name(v.func)
        if isinstance(v, ast.Name):
            return self.instances.get(v.id, "")
        return ""

    def visit_Call(self, node):
        name = _call_name(node.func)
        line = node.lineno
        if name in SPLITTERS or (name in SPLIT_METHODS and self._receiver_class(node.func).endswith(
                ("KFold", "Split", "ShuffleSplit", "LeaveOneOut", "LeavePGroupsOut"))):
            self.split_calls.append(node)
            self.split_line = line if self.split_line is None else min(self.split_line, line)
        if name in {"fit", "fit_transform", "fit_resample", "partial_fit"}:
            cls = self._receiver_class(node.func)
            if cls:
                self.fits.append((line, cls, name))
            arg = _first_arg_name(node)
            if arg and TEST_NAME.search(arg):
                recv = ast.unparse(node.func.value) if isinstance(node.func, ast.Attribute) else name
                self.test_fits.append((line, f"{recv}.{name}({arg}, ...)"))
        if name == "fillna" and node.args:
            stat = node.args[0]
            if isinstance(stat, ast.Call) and _call_name(stat.func) in {"mean", "median", "mode"}:
                self.fillna_full.append(line)
        self.generic_visit(node)

    def _loop(self, node):
        body = ast.Module(body=node.body, type_ignores=[])
        uses_test = any(TEST_NAME.search(n) for n in _names_in(body))
        picks_best = False
        for sub in ast.walk(body):
            if isinstance(sub, ast.Compare) and any(isinstance(o, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)) for o in sub.ops):
                if any("best" in n.lower() for n in _names_in(sub)):
                    picks_best = True
        if uses_test and picks_best:
            self.selection_loops.append(node.lineno)
        self.generic_visit(node)

    visit_For = _loop
    visit_While = _loop


def _mentions_target(node, target: str) -> bool:
    sl = node.slice
    items = sl.elts if isinstance(sl, (ast.List, ast.Tuple)) else [sl]
    return any(isinstance(i, ast.Constant) and i.value == target for i in items)


def _group_target_lines(tree, target: str) -> list:
    """Lines where a groupby result is indexed by the target column: df.groupby(k)[target]..."""
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and _mentions_target(node, target):
            inner = node.value
            if isinstance(inner, ast.Call) and _call_name(inner.func) == "groupby":
                lines.append(node.lineno)
    return sorted(set(lines))


def check_code(paths, time_known: bool, report: Report, target: str | None = None) -> None:
    for raw in paths:
        path = Path(raw)
        files = sorted(path.rglob("*.py")) + sorted(path.rglob("*.ipynb")) if path.is_dir() else [path]
        for f in files:
            try:
                tree = ast.parse(_read_source(f))
            except (SyntaxError, ValueError, json.JSONDecodeError) as exc:
                report.not_checked.append(f"code in {f.name}: could not parse ({exc.__class__.__name__})")
                continue
            report.checked.append(f"code order and test-set use in {f.name}")
            _code_findings(f, tree, time_known, report, target)


def _code_findings(f: Path, tree, time_known: bool, report: Report, target: str | None = None) -> None:
    scan = _CodeScan()
    scan.visit(tree)
    split = scan.split_line
    where = lambda line: f"{f.name}:{line}"

    if split is not None:
        for line, cls, method in scan.fits:
            if line >= split:
                continue
            if cls in SAMPLERS:
                report.add(Finding(
                    check="resample_before_split", severity="HIGH",
                    title=f"{cls}.{method} runs before the split",
                    evidence="Oversampling first creates synthetic rows from test rows, then those "
                             "near copies land in train. Scores jump and do not survive production.",
                    fix="Split first, then resample the training part only "
                        "(imblearn.pipeline.Pipeline inside cross validation).",
                    where=where(line)))
            elif cls in PREPROCESSORS:
                report.add(Finding(
                    check="fit_before_split", severity="HIGH" if cls.startswith(("Select", "RFE", "Target", "PCA", "Truncated")) else "MEDIUM",
                    title=f"{cls}.{method} is fitted on all the data before the split",
                    evidence="The transform learns statistics from the test rows, so test data shapes "
                             "the training features." + (" Feature selection on all rows is the worst "
                             "case: it picks features by how well they fit the test labels."
                             if cls.startswith(("Select", "RFE")) else ""),
                    fix="Split first. Fit on the training part and only transform the test part, "
                        "or wrap it in a sklearn Pipeline so cross validation does this for you.",
                    where=where(line)))
        for line in scan.fillna_full:
            if line < split:
                report.add(Finding(
                    check="impute_before_split", severity="MEDIUM",
                    title="Missing values are filled with full-data statistics before the split",
                    evidence="fillna(df.mean()) style imputation uses test rows to fill training rows.",
                    fix="Compute the fill value on the training part only (SimpleImputer in a Pipeline).",
                    where=where(line)))

    for line in _group_target_lines(tree, target) if target else []:
        before = split is None or line < split
        report.add(Finding(
            check="group_target_stats", severity="HIGH" if before else "MEDIUM",
            title=f"Target statistics per group ('{target}' averaged by a groupby)"
                  + (" before the split" if split is not None and before else " with no split in this file" if split is None else ""),
            evidence="Each row's feature contains its own label and the labels of test rows. "
                     "Small groups make it close to a copy of the answer." if before else
                     "Computed after the split, but every training row still sees its own label, "
                     "so the model over-trusts the feature.",
            fix="Split first, then encode with cross-fitting on the training part only "
                "(sklearn TargetEncoder inside a Pipeline).",
            where=where(line)))

    for line, text in scan.test_fits:
        report.add(Finding(
            check="fit_on_test", severity="HIGH",
            title=f"Something is fitted on the test set: {text}",
            evidence="Fitting on test data means the score is measured on data the model trained on.",
            fix="Fit only on training data. The test set is touched once, at the end, with predict or transform.",
            where=where(line)))

    for line in scan.selection_loops:
        report.add(Finding(
            check="test_selection", severity="HIGH",
            title="The test set is used to pick the best model or setting",
            evidence="A loop scores candidates on test data and keeps the best. The winning score is "
                     "optimistic because the test set took part in the choice.",
            fix="Choose with a validation split or cross validation on train (GridSearchCV), "
                "then report the test score of the chosen model once.",
            where=where(line)))

    if time_known:
        for call in scan.split_calls:
            if _call_name(call.func) != "train_test_split":
                continue
            shuffle = next((k.value for k in call.keywords if k.arg == "shuffle"), None)
            if not (isinstance(shuffle, ast.Constant) and shuffle.value is False):
                report.add(Finding(
                    check="random_time_split", severity="HIGH",
                    title="Random train_test_split on time-ordered data",
                    evidence="train_test_split shuffles by default, so future rows end up in train.",
                    fix="Use shuffle=False after sorting by time, or TimeSeriesSplit.",
                    where=where(call.lineno)))


# ---------------------------------------------------------------- output

def render(report: Report) -> str:
    out = [f"# Overfit verdict: {report.verdict}", ""]
    if not report.findings:
        out.append("No leak found by the checks that ran.")
    for i, f in enumerate(report.findings, 1):
        loc = f" ({f.where})" if f.where else ""
        out += [f"## {i}. [{f.severity}] {f.title}{loc}", f"- Why it matters: {f.evidence}", f"- Fix: {f.fix}", ""]
    out += ["", "Checked:"] + [f"- {c}" for c in dict.fromkeys(report.checked)]
    if report.not_checked:
        out += ["", "Not checked:"] + [f"- {c}" for c in dict.fromkeys(report.not_checked)]
    return "\n".join(out).rstrip() + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Find why an ML score is too good to be true.")
    ap.add_argument("--train", help="training data file (csv, parquet, xlsx)")
    ap.add_argument("--test", help="test data file")
    ap.add_argument("--data", help="one data file when there is no saved split (target-proxy check only)")
    ap.add_argument("--target", help="target column name")
    ap.add_argument("--time", help="time column: makes time order a hard check (forecasting)")
    ap.add_argument("--group", help="entity column (user, patient, device): makes overlap a hard check")
    ap.add_argument("--code", nargs="*", default=[], help="training scripts, notebooks or folders")
    ap.add_argument("--ignore", nargs="*", default=[], help="columns to leave out of the data checks")
    ap.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    args = ap.parse_args(argv)

    has_split = bool(args.train and args.test)
    if not (has_split or args.data or args.code):
        ap.print_usage(sys.stderr)
        print("give --train and --test, or --data, and/or --code", file=sys.stderr)
        return 3
    if (has_split or args.data) and not args.target:
        print("--target is required for data checks", file=sys.stderr)
        return 3

    report = Report()
    if has_split or args.data:
        run_data_checks(args, report)
    else:
        report.not_checked.append("data (no data files given)")
    if args.code:
        check_code(args.code, time_known=bool(args.time), report=report, target=args.target)
    else:
        report.not_checked.append("training code (pass --code to check split order and test-set use)")
    report.finish()

    if args.json:
        print(json.dumps({**asdict(report), "findings": [asdict(f) for f in report.findings]}, indent=2))
    else:
        sys.stdout.write(render(report))
    return {"TRUSTWORTHY": 0, "SUSPECT": 1, "LEAKING": 2}[report.verdict]


if __name__ == "__main__":
    sys.exit(main())
