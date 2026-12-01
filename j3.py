import pandas as pd
import matplotlib.pyplot as plt
import sklearn as sk
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


cars = pd.read_csv("tm.csv  ")
sample = cars.sample(50, random_state=42)
weight = (sample["poids"] / 1000).tolist()
conso = sample["conso_100km"].tolist()
print(sample)


X50 = sample[["poids"]]/1000
y50 = sample["conso_100km"]
modele50 = LinearRegression()
modele50.fit(X50, y50)
print(modele50.coef_[0], modele50.intercept_)

X = cars[["poids"]]
y = cars["conso_100km"]
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42)
print(len(X_train), len(X_test))


from sklearn.metrics import mean_absolute_error
modele = LinearRegression()
modele.fit(X_train, y_train)
predictions = modele.predict(X_test)
print(mean_absolute_error(y_test, predictions))


#-----------------------test sans regarder
mean = [y_train.mean()] * len(y_test)
print(mean_absolute_error(y_test, mean))

#------------------------------etape 3 et 4


from sklearn.model_selection import train_test_split
VARIABLES = ["poids", "horsepower", "cylinders"]
X = cars[VARIABLES]
y = cars["conso_100km"]
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42)
print(len(X_train), len(X_test))

from sklearn.metrics import mean_absolute_error
modele3 = LinearRegression()
modele3.fit(X_train, y_train)
predictions = modele3.predict(X_test)
print(mean_absolute_error(y_test, predictions))

print(dict(zip(VARIABLES, modele3.coef_))),
cars = pd.DataFrame([[1356, 86, 3277]], columns=VARIABLES)
modele3.predict(cars)
