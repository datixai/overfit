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
