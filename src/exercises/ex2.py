import matplotlib.pyplot as plt
def exercici2(dataset, classes,nom_alumne,date_time,num_grafic):
    """
    Analitza les dades del dataset, i mostra un gràfic 
    de barres amb el nombre d'imatges de cada classe

    arguments:
        dataset: dataset
        classes: nom de les classes
        nom_alumne: nom de l'alumne
        date_time: temps actual
        num_grafic: comptador per al nombre de gràfics

    Returns:
        num_grafic: comptador del nombre de gràfics
    """
    # Creo una llista per guardar el nombre d'imatges per classe
    comptadors = []

    # Recorro totes les classes
    for classe in range(len(classes)):

        # Inicialitzo el comptador de la classe actual
        comptador = 0

        # Recorro les etiquetes de totes les imatges
        for label in dataset.targets:

            # Si la imatge pertany a la classe actual
            if label == classe:
                comptador += 1

        # Guardo el nombre d'imatges d'aquesta classe
        comptadors.append(comptador)

        print(classes[classe], ":", comptador)

    # Creo el gràfic de barres
    plt.figure(figsize=(12, 6))
    plt.bar(classes, comptadors)
    plt.xlabel("Classes")
    plt.ylabel("Nombre d'imatges")
    plt.title("Nombre d'imatges per classe")
    # Guardem el gràfic  
    plt.savefig(f"img/graf_{num_grafic}_{nom_alumne}_{date_time}.png")
    plt.show()
    num_grafic += 1
    return num_grafic
