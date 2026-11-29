"""Unit tests for the Overfit scanner. Standard library unittest, no pytest needed.

Run: python -m unittest discover -s tests -v
"""

import ast
import contextlib
import io
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills" / "overfit" / "scripts"))
import overfit_scan as ov  # noqa: E402


def code_checks(src: str, time_known: bool = False, target=None) -> set:
    report = ov.Report()
    ov._code_findings(Path("train.py"), ast.parse(textwrap.dedent(src)), time_known, report, target)
    return {f.check for f in report.findings}


def frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (x + rng.normal(0, 1.5, n) > 0).astype(int)
    return pd.DataFrame({"a": x.round(5), "b": rng.normal(size=n).round(5), "c": rng.integers(0, 5, n), "y": y})


class DataChecks(unittest.TestCase):
    def test_clean_split_has_no_findings(self):
        df = frame()
        r = ov.Report()
        ov.check_duplicates(df[:400], df[400:], "y", r, set())
        ov.check_target_proxies(df[:400], df[400:], "y", r, set())
        self.assertEqual(r.finish().verdict, "TRUSTWORTHY", r.findings)

    def test_duplicates_found(self):
        df = frame()
        test = pd.concat([df[400:], df[:50]])
        r = ov.Report()
        ov.check_duplicates(df[:400], test, "y", r, set())
        self.assertEqual([f.check for f in r.findings], ["duplicate_rows"])
        self.assertEqual(r.findings[0].severity, "HIGH")

    def test_target_proxy_found(self):
        df = frame()
        df["refund_issued"] = df["y"]
        r = ov.Report()
        ov.check_target_proxies(df[:400], df[400:], "y", r, set())
        self.assertIn("refund_issued", [f.where for f in r.findings if f.severity == "HIGH"])

    def test_target_formula_found(self):
        rng = np.random.default_rng(1)
        units = rng.uniform(1, 100, 500)
        price = units * rng.uniform(5, 50, 500)
        df = pd.DataFrame({"units": units, "unit_price": price / units, "noise": rng.uniform(1, 9, 500), "price": price})
        r = ov.Report()
        ov.check_target_formula(df[:350], df[350:], "price", r, set())
        self.assertEqual([f.check for f in r.findings], ["target_formula"])

    def test_time_leak_explicit_is_high_and_auto_is_low(self):
        dates = pd.date_range("2024-01-01", periods=100).strftime("%Y-%m-%d")
        df = pd.DataFrame({"date": dates, "y": range(100)})
        shuffled = df.sample(frac=1, random_state=0)
        for explicit, severity in ((True, "HIGH"), (False, "LOW")):
            r = ov.Report()
            ov.check_time(shuffled[:70], shuffled[70:], "date", explicit, r)
            self.assertEqual(r.findings[0].severity, severity)
        r = ov.Report()
        ov.check_time(df[:70], df[70:], "date", True, r)
        self.assertEqual(r.findings, [])

    def test_group_leak(self):
        df = pd.DataFrame({"patient_id": np.repeat(range(50), 4), "y": 0})
        r = ov.Report()
        ov.check_groups(df.sample(frac=0.7, random_state=0), df.sample(frac=0.3, random_state=1), "patient_id", True, r)
        self.assertEqual(r.findings[0].check, "group_leak")

    def test_unique_ids_are_not_groups(self):
        df = pd.DataFrame({"customer_id": range(100), "y": 0})
        r = ov.Report()
        ov.check_groups(df[:70], df[70:], "customer_id", False, r)
        self.assertEqual(r.findings, [])


class CodeChecks(unittest.TestCase):
    def test_scaler_before_split(self):
        self.assertEqual(code_checks("""
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
            X_train, X_test, y_train, y_test = train_test_split(X, y)
        """), {"fit_before_split"})

    def test_scaler_after_split_is_fine(self):
        self.assertEqual(code_checks("""
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            scaler = StandardScaler().fit(X_train)
            model.fit(scaler.transform(X_train), y_train)
            print(model.score(scaler.transform(X_test), y_test))
        """), set())

    def test_pipeline_in_cross_validation_is_fine(self):
        self.assertEqual(code_checks("""
            pipe = make_pipeline(StandardScaler(), SelectKBest(k=10), LogisticRegression())
            print(cross_val_score(pipe, X, y, cv=5).mean())
        """), set())

    def test_selection_before_cross_validation(self):
        self.assertEqual(code_checks("""
            X_best = SelectKBest(f_classif, k=20).fit_transform(X, y)
            print(cross_val_score(LogisticRegression(), X_best, y, cv=5))
        """), {"fit_before_split"})

    def test_oversampling_before_split(self):
        self.assertEqual(code_checks("""
            ros = SMOTE()
            X, y = ros.fit_resample(X, y)
            X_train, X_test, y_train, y_test = train_test_split(X, y)
        """), {"resample_before_split"})

    def test_fillna_mean_before_split(self):
        self.assertEqual(code_checks("""
            df = df.fillna(df.mean())
            train, test = train_test_split(df)
        """), {"impute_before_split"})

    def test_fit_on_test(self):
        self.assertEqual(code_checks("model.fit(X_test, y_test)"), {"fit_on_test"})

    def test_selection_on_test(self):
        self.assertEqual(code_checks("""
            best = 0
            for c in [0.1, 1, 10]:
                s = LogisticRegression(C=c).fit(X_train, y_train).score(X_test, y_test)
                if s > best:
                    best = s
        """), {"test_selection"})

    def test_random_split_on_time_data(self):
        src = "train, test = train_test_split(df, test_size=0.2)"
        self.assertEqual(code_checks(src, time_known=True), {"random_time_split"})
        self.assertEqual(code_checks(src, time_known=False), set())
        self.assertEqual(code_checks("train, test = train_test_split(df, shuffle=False)", time_known=True), set())

    def test_group_target_stats(self):
        src = (
            'df["city_risk"] = df.groupby("city")["defaulted"].transform("mean")\n'
            'X_train, X_test, y_train, y_test = train_test_split(df[cols], df["defaulted"])\n'
        )
        self.assertEqual(code_checks(src, target="defaulted"), {"group_target_stats"})
        self.assertEqual(code_checks(src, target="other"), set())
        ok = 'df["avg_income"] = df.groupby("city")["income"].transform("mean")'
        self.assertEqual(code_checks(ok, target="defaulted"), set())

    def test_notebook_is_read(self):
        nb = {"cells": [{"cell_type": "code", "source": ["!pip install x\n", "model.fit(X_test, y_test)\n"]}]}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "nb.ipynb"
            p.write_text(json.dumps(nb), encoding="utf-8")
            r = ov.Report()
            ov.check_code([str(p)], False, r)
        self.assertEqual([f.check for f in r.findings], ["fit_on_test"])


class SingleFile(unittest.TestCase):
    def test_duplicates_inside_one_file(self):
        df = frame()
        with tempfile.TemporaryDirectory() as d:
            pd.concat([df, df[:60]]).to_csv(f"{d}/data.csv", index=False)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = ov.main(["--data", f"{d}/data.csv", "--target", "y", "--json"])
        out = json.loads(buf.getvalue())
        self.assertEqual(code, 2)
        self.assertIn("duplicate_rows", [f["check"] for f in out["findings"]])


class Cli(unittest.TestCase):
    def run_cli(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            code = ov.main(list(args))
        return code, buf.getvalue()

    def test_exit_codes_and_json(self):
        df = frame()
        with tempfile.TemporaryDirectory() as d:
            df[:400].to_csv(f"{d}/train.csv", index=False)
            df[400:].to_csv(f"{d}/test.csv", index=False)
            leaky = pd.concat([df[400:], df[:100]])
            leaky.to_csv(f"{d}/leaky.csv", index=False)
            code, out = self.run_cli("--train", f"{d}/train.csv", "--test", f"{d}/test.csv", "--target", "y", "--json")
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["verdict"], "TRUSTWORTHY")
            code, out = self.run_cli("--train", f"{d}/train.csv", "--test", f"{d}/leaky.csv", "--target", "y")
            self.assertEqual(code, 2)
            self.assertIn("LEAKING", out)

    def test_usage_error(self):
        self.assertEqual(self.run_cli()[0], 3)


if __name__ == "__main__":
    unittest.main()
