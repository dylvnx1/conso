import pandas as pd
import matplotlib.pyplot as plt
import sklearn as sk


cars = pd.read_csv("cars.csv") #cars est un DataFrame (D majuscule car c'est un type Objet)
#print(cars)
print("Nombre de lignes et colonnes : ", cars.shape)    #shape est un attribut de l'objet Dataframe
print("Les 5 premieres lignes : ", cars.head())
print("Description : ", cars.describe())
print("La plus econome : ", cars.sort_values("mpg").tail(1))
print("La plus gourmande : ", cars.sort_values("mpg").head(1))

plt.scatter(cars["weight"], cars["mpg"])
plt.xlabel("Weight (kg)")
plt.ylabel("Consommation (L/100 km)")
plt.show()

#---------1- quand le poids augmente, la consommation augmente egalement


plt.scatter(cars["horsepower"], cars["mpg"])
plt.xlabel("Puissance")
plt.ylabel("Consommation (L/100 km)")
plt.show()

plt.scatter(cars["cylinders"], cars["mpg"])
plt.xlabel("Cylindree")
plt.ylabel("Consommation (L/100 km)")
plt.show()