import random
import matplotlib.pyplot as plt

# Generar una imatge on es vegi una quadrícula 10x5, on es mostri 5 imatges de cada classe.
def exercici3(dataset, classes,nom_alumne,date_time,num_grafic):
    """
    Mostra 5 imatges de cada classe
    
    arguments:
    dataset: dataset
    classes: nom de les classes
    nom_alumne: nom de l'alumne
    date_time: temps actual
    num_grafic: comptador per al nombre de gràfics

    Returns:
        num_grafic: comptador del nombre de gràfics
    """
    fig, axs = plt.subplots(10, 5, figsize=(12, 20))

    # Recorro les 10 classes
    for numero_classe in range(len(classes)):
        # Busco els índexs de les imatges de la classe actual
        index_classe = [
            i for i, etiqueta in enumerate(dataset.targets)
            if etiqueta == numero_classe
        ]
        index = random.sample(index_classe, 5)
        # Mostro les 5 imatges
        for columna, idx in enumerate(index):

            image, label = dataset[idx]

            ax = axs[numero_classe, columna]
            ax.imshow(image.permute(1,2,0))
            ax.set_title(classes[label])
            ax.axis('off')
    plt.tight_layout()
    plt.savefig(f"img/graf_{num_grafic}_{nom_alumne}_{date_time}.png")
    plt.show()
    num_grafic += 1
    return num_grafic
