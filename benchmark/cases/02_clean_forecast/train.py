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
