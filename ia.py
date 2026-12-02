import pandas as pd
cars = pd.read_csv("cars.csv")
print(cars.shape)
cars.describe()
cars.sort_values("mpg")


import matplotlib.pyplot as plt

plt.scatter(cars["weight"], cars["mpg"])
plt.xlabel("Weight (kg)")
plt.ylabel("Consommation (L/100 km)")
plt.show()

plt.scatter(cars["horsepower"], cars["mpg"])
plt.xlabel("Puissance")
plt.ylabel("Consommation (L/100 km)")
plt.show()


plt.scatter(cars["cylinders"], cars["mpg"])
plt.xlabel("Cylindree")
plt.ylabel("Consommation (L/100 km)")

plt.show()

#Jour 2

import pandas as pd
import matplotlib.pyplot as plt

cars = pd.read_csv("cars_converted2.csv")
sample = cars.sample(50, random_state=42)
weight = (sample["poids"] / 1000).tolist()
conso = sample["conso_100km"].tolist()
print(sample)

def predict(a, b, weight):
    x = (a*weight)+b
    return x

def mean_errors(a,b, weight, conso):
    total = 0
    for i in range(len(weight)):
        predict_conso = predict(a,b,weight[i])
        ecart = abs(predict_conso - conso[i])
        total += ecart
    return total /len(weight)
print("a=0, b=0", mean_errors(0, 0, weight, conso))
print("a=5, b=2", mean_errors(5, 2, weight, conso))
print("a=8, b=0", mean_errors(8, 0, weight, conso))

def squared_errors(a,b, weight, conso):
    total = 0
    for i in range(len(weight)):
        predict_conso = predict(a,b,weight[i])
        ecart = (predict_conso - conso[i])**2
        total += ecart
    return total /len(weight)

print("a=5, b=2", squared_errors(5, 2, weight, conso))
print("a=8, b=0", squared_errors(8, 0, weight, conso))


best_error = None
best_a = 0
best_b = 0

for i in range(0, 201):
    a = i / 10
    for j in range (-100, 101):
        b = j / 10
        error=squared_errors (a, b, weight, conso)
        if best_error is None or error < best_error:
            best_error = error
            best_a = a
            best_b = b
print(best_a, best_b, best_error)

#jour3

from sklearn.linear_model import LinearRegression

X50 = sample[["poids"]] / 1000
y50 = sample["conso_100km"]

modele50 = LinearRegression()
modele50.fit(X50, y50)
print(modele50.coef_[0], modele50.intercept_)

#brouillon iawow    