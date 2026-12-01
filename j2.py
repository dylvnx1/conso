import pandas as pd
import matplotlib.pyplot as plt
import sklearn as sk


cars = pd.read_csv("tm.csv  ")
sample = cars.sample(50, random_state=42)
weight = (sample["poids"] / 1000).tolist()
conso = sample["conso_100km"].tolist()
print(sample)


def predict(a, b, weight):
    y = (a*weight)+b
    return y


def mean_errors(a, b, weight, conso):
    total = 0
    for i in range(len(weight)):
        predict_conso = predict(a, b, weight[i])
        ecart = abs(predict_conso - conso[i])
        total += ecart
    return total/len(weight)


def squared_errors(a, b, weight, conso):
    total = 0
    for i in range(len(weight)):
        predict_conso = predict(a, b, weight[i])
        ecart = (predict_conso - conso[i])**2
        total += ecart
    return total / len(weight)


'''
print("sample :", sample)
print("poids :", weight)
print("conso :", conso)
'''

print("a=8, b=0 et weight=1.356 ---> prediction = ", predict(8,0,1.356))
test = mean_errors(0,0,weight,conso)
print("a=0, b=0, weight et conso ---> mean errors = ", test)


print("a=5, b=2, weight et conso ---> mean errors = ", mean_errors(5,2,weight,conso))
print("a=8, b=0, weight et conso ---> mean errors = ", mean_errors(8,0,weight,conso))

compteur=0
for i in range(5,12,1):
    for j in range(-2,4,1):
        compteur+=1
        error = mean_errors(i,j,weight,conso)
        #print("essai :", compteur,"a=",i, "b=", j, "erreur=",error)
        j+=1
    i+=1


# essai : 26 a= 9 b= -1 erreur= 1.2818860000000003


print("a=8, b=0, weight et conso ---> squared errors = ", squared_errors(8,0,weight,conso))
print("a=5, b=2, weight et conso ---> squared errors = ", squared_errors(5,2,weight,conso))


#-------------------------------------------------#

cpt_a=0
cpt_b=0

best_error = None
best_a = 0
best_b = 0
for i in range(0, 201):
    a = i / 10
    for j in range(-100, 101):
        b = j / 10
        error= squared_errors (a, b, weight, conso)
        cpt_b+=1

        if best_error is None or error < best_error:
            best_error = error
            best_a = a
            best_b = b
    cpt_a+=1

print(best_a, best_b, best_error)

#-----------------test avec 8.8 et -0.6

print("Consommation = ", mean_errors (8.9, -0.6, weight, conso), "apres", cpt_a,"a couts et", cpt_b, "b couts")

#meme resultat conso predite = 1.275 L/100Km avec ---> 2001 et a/100 
#sauf que le temps d'execution est 10x plus long
