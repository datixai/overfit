import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

df = pd.read_csv("sales.csv")
cols = ["day_index", "day_of_week", "month_num", "promo", "temperature", "sales_last_week"]
train, test = train_test_split(df, test_size=0.2, random_state=7)
model = RandomForestRegressor(n_estimators=200, random_state=7)
model.fit(train[cols], train["units_sold"])
print("R2", model.score(test[cols], test["units_sold"]))
