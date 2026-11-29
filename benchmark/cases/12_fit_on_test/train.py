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
