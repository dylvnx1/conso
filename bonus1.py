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

VARIABLES = ["poids", "horsepower", "cylinders"]
X = cars[VARIABLES]
y = cars["conso_100km"]
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42)

from sklearn.metrics import mean_absolute_error
modele = LinearRegression()
modele.fit(X_train, y_train)
predictions = modele.predict(X_test)
err = mean_absolute_error(y_test, predictions)
print("Erreur avec 3 variables : ", err)



#--------------------AVEC VAR YEAR-------------------



from sklearn.model_selection import train_test_split
VARIABLES = ["poids", "horsepower", "cylinders", "model_year"]
X = cars[VARIABLES]
y = cars["conso_100km"]
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42)

from sklearn.metrics import mean_absolute_error
modele2 = LinearRegression()
modele2.fit(X_train, y_train)
predictions2 = modele2.predict(X_test)
err2 = mean_absolute_error(y_test, predictions2)
print("Erreur avec 4 variables : ", err2)

gain = err-err2
print("Le gain est : ", gain)