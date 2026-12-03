import pandas as pd
import matplotlib.pyplot as plt
import sklearn as sk
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

cars = pd.read_csv("tm.csv  ")
sample = cars.sample(50, random_state=42)
weight = (sample["poids"] / 1000).tolist()
conso = sample["conso_100km"].tolist()

VARIABLES = ["poids", "horsepower", "cylinders"]
X = cars[VARIABLES]
y = cars["conso_100km"]
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42)

x_s = X_train.sample(20,random_state=42)
y_s = y_train.loc[x_s.index]

from sklearn.metrics import mean_absolute_error
modele = LinearRegression()
modele.fit(x_s, y_s)
predictions = modele.predict(X_test)
err = mean_absolute_error(y_test, predictions)
print("Erreur avec 3 variables : ", err)


#------- AVEC MOINS DE VOITURE DE TRAIN, L'ERREUR AUGMENTE

