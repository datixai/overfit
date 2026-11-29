import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

df = pd.read_csv("visits.csv")
cols = ["height_cm", "weight_kg", "blood_pressure", "glucose"]
train, test = train_test_split(df, test_size=0.25, random_state=7)
model = RandomForestClassifier(n_estimators=200, random_state=7)
model.fit(train[cols], train["readmitted"])
print("accuracy", model.score(test[cols], test["readmitted"]))
