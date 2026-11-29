"""Builds the Overfit benchmark: 12 small synthetic ML projects, 10 with one planted leak, 2 clean.

Every case folder gets its data, a train.py that shows the mistake, and truth.json with the
expected verdict plus the score the leaky project reports and the honest score after the fix.
All data is synthetic (seeded numpy), so nothing here comes from a real person or company.

Needs numpy, pandas and scikit-learn. Run: python benchmark/make_cases.py
"""

from __future__ import annotations

import json
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import GroupShuffleSplit, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent / "cases"
SEED = 7


def rf_clf():
    return RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)


def rf_reg():
    return RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)


def churn(n=3000, seed=SEED, positive_shift=0.0):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    monthly = rng.uniform(20, 120, n).round(2)
    calls = rng.poisson(1.5, n)
    contract = rng.choice(["monthly", "one_year", "two_year"], n, p=[0.55, 0.25, 0.2])
    region = rng.choice(["north", "south", "east", "west"], n)
    age = rng.integers(18, 80, n)
    effect = pd.Series(contract).map({"monthly": 0.8, "one_year": -0.3, "two_year": -1.2}).values
    logit = -0.6 - 0.035 * tenure + 0.018 * (monthly - 70) + 0.35 * calls + effect + positive_shift
    logit += rng.normal(0, 1.2, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    signup = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 1000, n), unit="D")
    return pd.DataFrame({
        "customer_id": [f"C{100000 + i}" for i in range(n)],
        "signup_date": signup.strftime("%Y-%m-%d"),
        "tenure_months": tenure, "monthly_charges": monthly, "support_calls": calls,
        "contract": contract, "region": region, "age": age, "churned": y,
    })


def features(df, drop):
    X = pd.get_dummies(df.drop(columns=drop), dtype=float)
    return X


def sales(seed=SEED):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", "2025-12-31", freq="D")
    t = np.arange(len(dates))
    promo = (rng.random(len(dates)) < 0.15).astype(int)
    temp = (15 + 10 * np.sin(2 * np.pi * (dates.dayofyear - 110) / 365) + rng.normal(0, 3, len(dates))).round(1)
    shock = np.zeros(len(dates))  # demand drifts: today looks like yesterday
    for i in range(1, len(dates)):
        shock[i] = 0.97 * shock[i - 1] + rng.normal(0, 6)
    y = (120 + 0.01 * t + 25 * np.sin(2 * np.pi * dates.dayofyear / 365) + 12 * (dates.dayofweek >= 5)
         + 18 * promo + shock + rng.normal(0, 4, len(dates)))
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"), "day_index": t, "day_of_week": dates.dayofweek,
        "month_num": dates.month, "promo": promo, "temperature": temp, "units_sold": y.round(1),
    })
    df.insert(6, "sales_last_week", df.units_sold.shift(7))  # known a week ahead
    return df.dropna().reset_index(drop=True)


def write_case(name, title, files, truth, code):
    d = ROOT / name
    d.mkdir(parents=True)
    for fname, df in files.items():
        df.to_csv(d / fname, index=False)
    (d / "train.py").write_text(textwrap.dedent(code).lstrip(), encoding="utf-8")
    truth = {"title": title, **truth}
    for k in ("reported", "honest"):
        if k in truth:
            truth[k] = round(float(truth[k]), 3)
    (d / "truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    print(f"{name:28s} reported {truth.get('reported')}  honest {truth.get('honest')}")


def split_data_args(extra=()):
    return ["--train", "train.csv", "--test", "test.csv", *extra, "--code", "train.py"]


# ------------------------------------------------------------------ cases

def case_clean_churn():
    df = churn()
    tr, te = train_test_split(df, test_size=0.3, random_state=SEED, stratify=df.churned)
    m = rf_clf().fit(features(tr, ["customer_id", "signup_date", "churned"]), tr.churned)
    Xte = features(te, ["customer_id", "signup_date", "churned"]).reindex(columns=m.feature_names_in_, fill_value=0)
    acc = accuracy_score(te.churned, m.predict(Xte))
    write_case("01_clean_churn", "Clean churn model, split done right", {"train.csv": tr, "test.csv": te},
               {"args": split_data_args(["--target", "churned"]), "expected_verdict": "TRUSTWORTHY",
                "expected_checks": [], "metric": "accuracy", "reported": acc, "honest": acc}, """
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score

        train = pd.read_csv("train.csv")
        test = pd.read_csv("test.csv")
        drop = ["customer_id", "signup_date", "churned"]
        X_train = pd.get_dummies(train.drop(columns=drop))
        X_test = pd.get_dummies(test.drop(columns=drop)).reindex(columns=X_train.columns, fill_value=0)

        model = RandomForestClassifier(n_estimators=200, random_state=7)
        model.fit(X_train, train["churned"])
        print("accuracy", accuracy_score(test["churned"], model.predict(X_test)))
        """)


def case_clean_forecast():
    df = sales()
    tr, te = df[df.date < "2025-01-01"], df[df.date >= "2025-01-01"]
    cols = ["day_index", "day_of_week", "month_num", "promo", "temperature", "sales_last_week"]
    m = rf_reg().fit(tr[cols], tr.units_sold)
    r2 = r2_score(te.units_sold, m.predict(te[cols]))
    write_case("02_clean_forecast", "Clean sales forecast, split by date", {"train.csv": tr, "test.csv": te},
               {"args": split_data_args(["--target", "units_sold", "--time", "date"]),
                "expected_verdict": "TRUSTWORTHY", "expected_checks": [],
                "metric": "R squared", "reported": r2, "honest": r2}, """
        import pandas as pd
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import r2_score

        df = pd.concat([pd.read_csv("train.csv"), pd.read_csv("test.csv")]).sort_values("date")
        cols = ["day_index", "day_of_week", "month_num", "promo", "temperature", "sales_last_week"]
        train = df[df["date"] < "2025-01-01"]
        test = df[df["date"] >= "2025-01-01"]

        model = RandomForestRegressor(n_estimators=200, random_state=7)
        model.fit(train[cols], train["units_sold"])
        print("R2", r2_score(test["units_sold"], model.predict(test[cols])))
        """)


def case_duplicates():
    base = churn(n=2200, seed=11).drop(columns=["customer_id", "signup_date"])
    df = pd.concat([base, base.sample(frac=0.6, random_state=SEED)], ignore_index=True)  # an export ran twice
    tr, te = train_test_split(df, test_size=0.3, random_state=SEED)
    m = rf_clf().fit(features(tr, ["churned"]), tr.churned)
    rep = accuracy_score(te.churned, m.predict(features(te, ["churned"]).reindex(columns=m.feature_names_in_, fill_value=0)))
    dd = df.drop_duplicates()
    tr2, te2 = train_test_split(dd, test_size=0.3, random_state=SEED)
    m2 = rf_clf().fit(features(tr2, ["churned"]), tr2.churned)
    hon = accuracy_score(te2.churned, m2.predict(features(te2, ["churned"]).reindex(columns=m2.feature_names_in_, fill_value=0)))
    write_case("03_duplicate_rows", "An export ran twice: the same rows sit in train and test",
               {"train.csv": tr, "test.csv": te},
               {"args": split_data_args(["--target", "churned"]), "expected_verdict": "LEAKING",
                "expected_checks": ["duplicate_rows"], "metric": "accuracy", "reported": rep, "honest": hon}, """
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier

        train = pd.read_csv("train.csv")
        test = pd.read_csv("test.csv")
        X_train = pd.get_dummies(train.drop(columns=["churned"]))
        X_test = pd.get_dummies(test.drop(columns=["churned"])).reindex(columns=X_train.columns, fill_value=0)
        model = RandomForestClassifier(n_estimators=200, random_state=7).fit(X_train, train["churned"])
        print("accuracy", model.score(X_test, test["churned"]))
        """)


def case_target_proxy():
    df = churn(seed=21)
    rng = np.random.default_rng(3)
    flip = rng.random(len(df)) < 0.03
    df.insert(8, "retention_offer_sent", np.where(flip, 1 - df.churned, df.churned))  # sent after a cancel request
    tr, te = train_test_split(df, test_size=0.3, random_state=SEED, stratify=df.churned)
    drop = ["customer_id", "signup_date", "churned"]
    m = rf_clf().fit(features(tr, drop), tr.churned)
    rep = accuracy_score(te.churned, m.predict(features(te, drop).reindex(columns=m.feature_names_in_, fill_value=0)))
    drop2 = drop + ["retention_offer_sent"]
    m2 = rf_clf().fit(features(tr, drop2), tr.churned)
    hon = accuracy_score(te.churned, m2.predict(features(te, drop2).reindex(columns=m2.feature_names_in_, fill_value=0)))
    write_case("04_target_proxy", "A column recorded after the customer already left",
               {"train.csv": tr, "test.csv": te},
               {"args": split_data_args(["--target", "churned"]), "expected_verdict": "LEAKING",
                "expected_checks": ["target_proxy"], "metric": "accuracy", "reported": rep, "honest": hon}, """
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier

        train = pd.read_csv("train.csv")
        test = pd.read_csv("test.csv")
        drop = ["customer_id", "signup_date", "churned"]
        X_train = pd.get_dummies(train.drop(columns=drop))
        X_test = pd.get_dummies(test.drop(columns=drop)).reindex(columns=X_train.columns, fill_value=0)
        model = RandomForestClassifier(n_estimators=200, random_state=7).fit(X_train, train["churned"])
        print("accuracy", model.score(X_test, test["churned"]))
        """)


def case_regression_proxy():
    rng = np.random.default_rng(31)
    n = 2500
    sqft = rng.uniform(450, 3800, n).round()
    beds = np.clip((sqft / 700 + rng.normal(0, 0.8, n)).round(), 1, 6)
    age = rng.integers(0, 90, n)
    loc = rng.uniform(1, 10, n).round(1)
    price = 40000 + 120 * sqft + 9000 * beds - 600 * age + 14000 * loc + rng.normal(0, 35000, n)
    price = np.clip(price, 30000, None)
    df = pd.DataFrame({"sqft": sqft, "bedrooms": beds, "house_age": age, "location_score": loc,
                       "price_per_sqft": (price / sqft * (1 + rng.normal(0, 0.01, n))).round(2),
                       "price": price.round(-2)})
    tr, te = train_test_split(df, test_size=0.3, random_state=SEED)
    m = rf_reg().fit(tr.drop(columns="price"), tr.price)
    rep = r2_score(te.price, m.predict(te.drop(columns="price")))
    cols = ["sqft", "bedrooms", "house_age", "location_score"]
    hon = r2_score(te.price, rf_reg().fit(tr[cols], tr.price).predict(te[cols]))
    write_case("05_regression_proxy", "House prices with price_per_sqft as a feature",
               {"train.csv": tr, "test.csv": te},
               {"args": split_data_args(["--target", "price"]), "expected_verdict": "LEAKING",
                "expected_checks": ["target_formula"], "metric": "R squared", "reported": rep, "honest": hon}, """
        import pandas as pd
        from sklearn.ensemble import RandomForestRegressor

        train = pd.read_csv("train.csv")
        test = pd.read_csv("test.csv")
        model = RandomForestRegressor(n_estimators=200, random_state=7)
        model.fit(train.drop(columns="price"), train["price"])
        print("R2", model.score(test.drop(columns="price"), test["price"]))
        """)


def case_time_leak():
    df = sales(seed=41)
    tr, te = train_test_split(df, test_size=0.2, random_state=SEED)
    cols = ["day_index", "day_of_week", "month_num", "promo", "temperature", "sales_last_week"]
    rep = r2_score(te.units_sold, rf_reg().fit(tr[cols], tr.units_sold).predict(te[cols]))
    tr2, te2 = df[df.date < "2025-01-01"], df[df.date >= "2025-01-01"]
    hon = r2_score(te2.units_sold, rf_reg().fit(tr2[cols], tr2.units_sold).predict(te2[cols]))
    write_case("06_time_leak", "Forecast tested on days that sit between training days",
               {"train.csv": tr, "test.csv": te, "sales.csv": df},
               {"args": split_data_args(["--target", "units_sold", "--time", "date"]),
                "expected_verdict": "LEAKING", "expected_checks": ["time_leak", "random_time_split"],
                "metric": "R squared", "reported": rep, "honest": hon}, """
        import pandas as pd
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split

        df = pd.read_csv("sales.csv")
        cols = ["day_index", "day_of_week", "month_num", "promo", "temperature", "sales_last_week"]
        train, test = train_test_split(df, test_size=0.2, random_state=7)
        model = RandomForestRegressor(n_estimators=200, random_state=7)
        model.fit(train[cols], train["units_sold"])
        print("R2", model.score(test[cols], test["units_sold"]))
        """)


def case_group_leak():
    rng = np.random.default_rng(51)
    patients, visits = 300, 8
    pid = np.repeat([f"P{1000 + i}" for i in range(patients)], visits)
    height = np.repeat(rng.normal(170, 9, patients), visits).round(1)
    weight = np.repeat(rng.normal(75, 12, patients), visits).round(1)
    baseline = np.repeat(rng.normal(0, 1.5, patients), visits)  # hidden per-patient risk
    bp = (120 + 3 * baseline + rng.normal(0, 10, patients * visits)).round()
    glucose = (95 + 2 * baseline + rng.normal(0, 12, patients * visits)).round()
    logit = 2.0 * baseline + 0.02 * (bp - 120) + rng.normal(0, 0.5, patients * visits)
    y = (logit > 0.3).astype(int)
    df = pd.DataFrame({"patient_id": pid, "height_cm": height, "weight_kg": weight,
                       "blood_pressure": bp, "glucose": glucose, "readmitted": y})
    cols = ["height_cm", "weight_kg", "blood_pressure", "glucose"]
    tr, te = train_test_split(df, test_size=0.25, random_state=SEED)
    rep = accuracy_score(te.readmitted, rf_clf().fit(tr[cols], tr.readmitted).predict(te[cols]))
    gi, go = next(GroupShuffleSplit(test_size=0.25, random_state=SEED).split(df, groups=df.patient_id))
    tr2, te2 = df.iloc[gi], df.iloc[go]
    hon = accuracy_score(te2.readmitted, rf_clf().fit(tr2[cols], tr2.readmitted).predict(te2[cols]))
    write_case("07_group_leak", "Same patients in train and test, 8 visits each",
               {"train.csv": tr, "test.csv": te, "visits.csv": df},
               {"args": split_data_args(["--target", "readmitted", "--group", "patient_id"]),
                "expected_verdict": "LEAKING", "expected_checks": ["group_leak"],
                "metric": "accuracy", "reported": rep, "honest": hon}, """
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split

        df = pd.read_csv("visits.csv")
        cols = ["height_cm", "weight_kg", "blood_pressure", "glucose"]
        train, test = train_test_split(df, test_size=0.25, random_state=7)
        model = RandomForestClassifier(n_estimators=200, random_state=7)
        model.fit(train[cols], train["readmitted"])
        print("accuracy", model.score(test[cols], test["readmitted"]))
        """)


def case_select_before_split():
    rng = np.random.default_rng(61)
    n, p = 200, 1000
    X = rng.normal(size=(n, p))
    y = rng.integers(0, 2, n)  # pure noise: the honest answer is 50%
    df = pd.DataFrame(X, columns=[f"gene_{i:04d}" for i in range(p)]).round(4)
    df["responder"] = y
    Xs = SelectKBest(f_classif, k=20).fit_transform(X, y)
    rep = cross_val_score(LogisticRegression(max_iter=1000), Xs, y, cv=5).mean()
    hon = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), X, y, cv=5).mean()
    write_case("08_select_before_split", "Feature selection on all rows of pure noise",
               {"data.csv": df},
               {"args": ["--data", "data.csv", "--target", "responder", "--code", "train.py"],
                "expected_verdict": "LEAKING", "expected_checks": ["fit_before_split"],
                "metric": "accuracy", "reported": rep, "honest": hon}, """
        import pandas as pd
        from sklearn.feature_selection import SelectKBest, f_classif
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import KFold, cross_val_score

        df = pd.read_csv("data.csv")
        X, y = df.drop(columns="responder"), df["responder"]

        selector = SelectKBest(f_classif, k=20)
        X_best = selector.fit_transform(X, y)

        cv = KFold(n_splits=5, shuffle=True, random_state=7)
        scores = cross_val_score(LogisticRegression(max_iter=1000), X_best, y, cv=cv)
        print("accuracy", scores.mean())
        """)


def case_oversample_before_split():
    df = churn(n=4000, seed=71, positive_shift=-1.6).drop(columns=["customer_id", "signup_date"])
    X, y = features(df, ["churned"]), df.churned.values
    rng = np.random.default_rng(SEED)
    pos = np.where(y == 1)[0]
    extra = rng.choice(pos, (y == 0).sum() - len(pos), replace=True)  # what RandomOverSampler does
    Xo, yo = pd.concat([X, X.iloc[extra]]), np.concatenate([y, y[extra]])
    a, b, ya, yb = train_test_split(Xo, yo, test_size=0.3, random_state=SEED)
    rep = f1_score(yb, rf_clf().fit(a, ya).predict(b))
    a2, b2, ya2, yb2 = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
    p2 = np.where(ya2 == 1)[0]
    ex2 = rng.choice(p2, (ya2 == 0).sum() - len(p2), replace=True)
    hon = f1_score(yb2, rf_clf().fit(pd.concat([a2, a2.iloc[ex2]]), np.concatenate([ya2, ya2[ex2]])).predict(b2))
    write_case("09_oversample_before_split", "Rare churn, oversampled before the split",
               {"data.csv": df},
               {"args": ["--data", "data.csv", "--target", "churned", "--code", "train.py"],
                "expected_verdict": "LEAKING", "expected_checks": ["resample_before_split"],
                "metric": "F1 (churners)", "reported": rep, "honest": hon}, """
        import pandas as pd
        from imblearn.over_sampling import RandomOverSampler
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import f1_score
        from sklearn.model_selection import train_test_split

        df = pd.read_csv("data.csv")
        X, y = pd.get_dummies(df.drop(columns="churned")), df["churned"]

        ros = RandomOverSampler(random_state=7)
        X_bal, y_bal = ros.fit_resample(X, y)

        X_train, X_test, y_train, y_test = train_test_split(X_bal, y_bal, test_size=0.3, random_state=7)
        model = RandomForestClassifier(n_estimators=200, random_state=7).fit(X_train, y_train)
        print("F1", f1_score(y_test, model.predict(X_test)))
        """)


def case_scaler_before_split():
    df = churn(seed=81).drop(columns=["customer_id", "signup_date"])
    rng = np.random.default_rng(5)
    df.loc[rng.random(len(df)) < 0.08, "monthly_charges"] = np.nan
    X = features(df, ["churned"])
    Xf = X.fillna(X.mean())
    Xs = StandardScaler().fit_transform(Xf)
    a, b, ya, yb = train_test_split(Xs, df.churned, test_size=0.3, random_state=SEED)
    rep = accuracy_score(yb, LogisticRegression(max_iter=1000).fit(a, ya).predict(b))
    a2, b2, ya2, yb2 = train_test_split(X, df.churned, test_size=0.3, random_state=SEED)
    mean = a2.mean()
    sc = StandardScaler().fit(a2.fillna(mean))
    m2 = LogisticRegression(max_iter=1000).fit(sc.transform(a2.fillna(mean)), ya2)
    hon = accuracy_score(yb2, m2.predict(sc.transform(b2.fillna(mean))))
    write_case("10_scaler_before_split", "Scaler and mean-imputation fitted on all rows",
               {"data.csv": df},
               {"args": ["--data", "data.csv", "--target", "churned", "--code", "train.py"],
                "expected_verdict": "SUSPECT", "expected_checks": ["fit_before_split", "impute_before_split"],
                "metric": "accuracy", "reported": rep, "honest": hon,
                "note": "Small effect on this data. Still wrong, and it grows with small or shifting datasets."}, """
        import pandas as pd
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        df = pd.read_csv("data.csv")
        X, y = pd.get_dummies(df.drop(columns="churned")), df["churned"]
        X = X.fillna(X.mean())

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=7)
        model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
        print("accuracy", model.score(X_test, y_test))
        """)


def case_test_selection():
    rng = np.random.default_rng(91)
    n, p = 400, 60
    X = rng.normal(size=(n, p))
    y = (X[:, 0] * 0.6 + rng.normal(0, 1.4, n) > 0).astype(int)  # one weak real signal
    df = pd.DataFrame(X, columns=[f"f{i:02d}" for i in range(p)]).round(4)
    df["label"] = y
    tr, te = train_test_split(df, test_size=0.25, random_state=SEED)
    fresh = pd.DataFrame(rng.normal(size=(4000, p)), columns=df.columns[:-1])
    fresh["label"] = (fresh.f00 * 0.6 + rng.normal(0, 1.4, 4000) > 0).astype(int)
    best, best_cols = -1, None
    for _ in range(300):
        cols = list(rng.choice(df.columns[:-1], 5, replace=False))
        s = LogisticRegression(max_iter=1000).fit(tr[cols], tr.label).score(te[cols], te.label)
        if s > best:
            best, best_cols = s, cols
    hon = LogisticRegression(max_iter=1000).fit(tr[best_cols], tr.label).score(fresh[best_cols], fresh.label)
    write_case("11_test_selection", "300 feature sets tried, the best test score kept",
               {"train.csv": tr, "test.csv": te},
               {"args": split_data_args(["--target", "label"]), "expected_verdict": "LEAKING",
                "expected_checks": ["test_selection"], "metric": "accuracy", "reported": best, "honest": hon,
                "note": "Honest score measured on 4,000 fresh rows from the same generator."}, """
        import numpy as np
        import pandas as pd
        from sklearn.linear_model import LogisticRegression

        train = pd.read_csv("train.csv")
        test = pd.read_csv("test.csv")
        X_test, y_test = test.drop(columns="label"), test["label"]
        rng = np.random.default_rng(91)

        best_score, best_cols = 0, None
        for trial in range(300):
            cols = list(rng.choice(train.columns[:-1], 5, replace=False))
            model = LogisticRegression(max_iter=1000).fit(train[cols], train["label"])
            score = model.score(X_test[cols], y_test)
            if score > best_score:
                best_score, best_cols = score, cols
        print("best accuracy", best_score, best_cols)
        """)


def case_fit_on_test():
    df = churn(seed=101)
    tr, te = train_test_split(df, test_size=0.3, random_state=SEED)
    drop = ["customer_id", "signup_date", "churned"]
    Xtr = features(tr, drop)
    Xte = features(te, drop).reindex(columns=Xtr.columns, fill_value=0)
    rep = rf_clf().fit(Xte, te.churned).score(Xte, te.churned)
    hon = rf_clf().fit(Xtr, tr.churned).score(Xte, te.churned)
    write_case("12_fit_on_test", "A copy-paste slip: the model is trained on the test set",
               {"train.csv": tr, "test.csv": te},
               {"args": split_data_args(["--target", "churned"]), "expected_verdict": "LEAKING",
                "expected_checks": ["fit_on_test"], "metric": "accuracy", "reported": rep, "honest": hon}, """
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier

        train = pd.read_csv("train.csv")
        test = pd.read_csv("test.csv")
        drop = ["customer_id", "signup_date", "churned"]
        X_train = pd.get_dummies(train.drop(columns=drop))
        X_test = pd.get_dummies(test.drop(columns=drop)).reindex(columns=X_train.columns, fill_value=0)
        y_train, y_test = train["churned"], test["churned"]

        model = RandomForestClassifier(n_estimators=200, random_state=7)
        model.fit(X_test, y_test)
        print("accuracy", model.score(X_test, y_test))
        """)


def case_target_encoding():
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import TargetEncoder

    rng = np.random.default_rng(131)
    n = 2500
    city = rng.choice([f"city_{i:03d}" for i in range(400)], n)
    income = rng.normal(50, 15, n).round(1)
    debt = rng.uniform(0, 1, n).round(3)
    late = rng.poisson(1, n)
    y = ((-1 + 0.03 * (50 - income) + 2 * debt + 0.5 * late + rng.normal(0, 1, n)) > 0.3).astype(int)
    df = pd.DataFrame({"applicant_id": range(n), "city": city, "income_k": income,
                       "debt_ratio": debt, "late_payments": late, "defaulted": y})
    leak = df.assign(city_risk=df.groupby("city")["defaulted"].transform("mean"))
    cols = ["income_k", "debt_ratio", "late_payments", "city_risk"]
    a, b, ya, yb = train_test_split(leak[cols], leak.defaulted, test_size=0.25, random_state=1)
    sc = StandardScaler().fit(a)
    rep = LogisticRegression().fit(sc.transform(a), ya).score(sc.transform(b), yb)
    tr, te = train_test_split(df, test_size=0.25, random_state=1)
    enc = TargetEncoder(cv=KFold(5, shuffle=True, random_state=0))
    tr_c = tr.assign(city_risk=enc.fit_transform(tr[["city"]], tr.defaulted).ravel())
    te_c = te.assign(city_risk=enc.transform(te[["city"]]).ravel())
    sc2 = StandardScaler().fit(tr_c[cols])
    hon = LogisticRegression().fit(sc2.transform(tr_c[cols]), tr_c.defaulted).score(sc2.transform(te_c[cols]), te_c.defaulted)
    write_case("13_target_encoding", "City default rate computed from all labels before the split",
               {"data.csv": df},
               {"args": ["--data", "data.csv", "--target", "defaulted", "--code", "train.py"],
                "expected_verdict": "LEAKING", "expected_checks": ["group_target_stats"],
                "metric": "accuracy", "reported": rep, "honest": hon,
                "note": "Found by a live agent test of the skill; the scanner learned it afterwards."}, """
        import pandas as pd
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        df = pd.read_csv("data.csv")
        df["city_risk"] = df.groupby("city")["defaulted"].transform("mean")

        features = ["income_k", "debt_ratio", "late_payments", "city_risk"]
        X_train, X_test, y_train, y_test = train_test_split(df[features], df["defaulted"], test_size=0.25, random_state=1)
        scaler = StandardScaler().fit(X_train)
        model = LogisticRegression().fit(scaler.transform(X_train), y_train)
        print("accuracy", model.score(scaler.transform(X_test), y_test))
        """)


if __name__ == "__main__":
    if ROOT.exists():
        shutil.rmtree(ROOT)
    for fn in [case_clean_churn, case_clean_forecast, case_duplicates, case_target_proxy,
               case_regression_proxy, case_time_leak, case_group_leak, case_select_before_split,
               case_oversample_before_split, case_scaler_before_split, case_test_selection, case_fit_on_test,
               case_target_encoding]:
        fn()
