"""
Fitxer principal del projecte, executa els diferents apartats de l'activitat
"""
import os
import time
from datetime import datetime

import torch
from exercises.ex1 import exercici1
from exercises.ex2 import exercici2
from exercises.ex3 import exercici3
from exercises.ex4 import CNN_CIFAR10
from exercises.ex5 import exercici5





# Variables globals
nom_alumne = "Alex_Guiu_Azuara"
date_time = datetime.now().strftime("%Y%m%d_%H%M%S")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
temps_inicial = time.time()
num_grafic = 1

# Creem la carpeta per guardar les imatges
os.makedirs("img", exist_ok=True)
print("----------------EXERCICI 1----------------\n")
trainset, testset, class_names, num_classes = exercici1()
model = CNN_CIFAR10(num_classes)
print("----------------EXERCICI 2----------------\n")
num_grafic = exercici2(trainset, class_names, nom_alumne, date_time, num_grafic)
print("\n----------------EXERCICI 3----------------\n")
num_grafic = exercici3(trainset, class_names, nom_alumne, date_time, num_grafic)
print("----------------EXERCICI 4----------------\n")
print(model)
print("----------------EXERCICI 5----------------\n")
num_grafic = exercici5(model, num_grafic, nom_alumne, date_time, device)
