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
