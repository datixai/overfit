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
