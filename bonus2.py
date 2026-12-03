import pandas as pd
import matplotlib.pyplot as plt
import sklearn as sk
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


cars = pd.read_csv("tm.csv  ")
sample = cars.sample(50, random_state=42)
weight = (sample["poids"] / 1000).tolist()
conso = sample["conso_100km"].tolist()


from sklearn.model_selection import train_test_split

VARIABLES = ["poids"]
X = cars[VARIABLES]
y = cars["conso_100km"]
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42)

from sklearn.metrics import mean_absolute_error
modele = LinearRegression()
modele.fit(X_train, y_train)
predictions = modele.predict(X_test)
err = mean_absolute_error(y_test, predictions)
print("Erreur avec variable poids : ", err)


plt.scatter(X_test["poids"], y_test, label="voitures de test")
plt.plot(X_test["poids"], modele.predict(X_test), color="blue", label="IA")
plt.legend()
plt.show()

#---------1- quand le poids augmente, la consommation augmente egalement


