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
