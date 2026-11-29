import pandas as pd
from sklearn.ensemble import RandomForestRegressor

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
model = RandomForestRegressor(n_estimators=200, random_state=7)
model.fit(train.drop(columns="price"), train["price"])
print("R2", model.score(test.drop(columns="price"), test["price"]))
