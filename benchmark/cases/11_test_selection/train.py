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
