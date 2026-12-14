import torchvision
from torchvision import transforms

def exercici1():
    """
    Descarrega el dataset CIFAR10 i mostra dades sobre el mateix

    Returns:
    trainset: conjunt d'imatges d'entrenament
    testset: conjunt d'imatges de test
    class_names: llista amb els noms de les classes
    num_classes: nombre de classes
    """
    transform_basic = transforms.Compose([transforms.ToTensor()])
    # Descarreguem els conjunts de train i test
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
    download=True, transform=transform_basic)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False,
    download=True, transform=transform_basic)
    # Per a respondre a les preguntes, farem un print del nombre d'imatges 
    # d'entrenament, nombre d'imatges de test, forma de les dades d'entrenament,
    # rang dels valors dels píxels, nombre de classes, nom de les classes

    # Nombre d'imatges d'entrenament
    print("Imatges d'entrenament:", len(trainset))

    # Nombre d'imatges de test
    print("Imatges de test:", len(testset))

    # Forma de les dades d'entrenament
    print("Forma de les dades:", trainset.data.shape)

    # Rang dels valors dels píxels
    print("Valor mínim:", trainset.data.min())
    print("Valor màxim:", trainset.data.max())

    # Nombre de classes
    class_names = trainset.classes
    num_classes = len(class_names)
    print("Nombre de classes:", num_classes)

    # Nom de les classes
    print("Nom de les classes:", class_names)
    print()
    print("Preguntes demanades:\n")
    
    print("Quantes imatges d'entrenament i test tenim?\n")
    print("Segons els prints que  hem fet a partir de les imatges del dataset," \
    " tenim que hi ha 50000 imatges d'entrenament  i 10000 imatges de test\n")
    print("Quina és la mida de cada imatge?\n")
    print("Segons els diferents prints del dataset, \
          tenim que la mida de les imatges es de 32 x 32 pixels\n")
    return trainset, testset, class_names, num_classes
