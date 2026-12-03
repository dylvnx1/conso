import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

cars = pd.read_csv("tm.csv  ")

VARIABLES = ["poids", "horsepower", "cylinders"]
TARGET = "conso_100km"
