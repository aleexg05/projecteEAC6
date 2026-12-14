from torch.utils.data import DataLoader, random_split, Subset
import matplotlib.pyplot as plt
import os
import torchvision, torch
from torchvision import transforms
import torch.nn as nn
from sklearn.metrics import accuracy_score


def exercici5(model, num_grafic, nom_alumne, date_time, device):
    """
    Entrena, validem i guarda el model

    arguments:
    model: guarda el model
    num_grafic: comptador per al nombre de gràfics
    nom_alumne: nom de l'alumne
    date_time: temps actual
    device: Dispositiu en que s'executa el model


    Returns:
        loss: retorna la pérdua
        accuracy: retorna la exactitud
        num_grafic: comptador del nombre de gràfics
    """
    # Ara sí, apliquem transformacions amb normalització i data augmentation
    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    trainset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train
    )
    testset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )
    # Reservem 5.000 imatges per a realitzar la validació,
    val_size = 5000
    train_size = len(trainset) - val_size

    # Dividim els índexs de les imatges
    train_dataset, val_temporal = random_split(
        trainset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    # Carreguem les mateixes dades, però sense augment
    trainset_sense_augment = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_test
    )

    # Seleccionem les imatges de validació sense augment
    val_dataset = Subset(trainset_sense_augment, val_temporal.indices)

    print("Entrenament:", len(train_dataset))
    print("Validació:", len(val_dataset))
    print("Test:", len(testset))
    # Definim la mida dels lots
    batch_size = 128
    # Creem els dataloaders d'entrenament i validació
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    # Fem, servir GPU si es disponible
    model = model.to(device)

    # Definim la funció de pèrdua, l'optimitzador i les époques
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 15

    def evaluate(model, loader):
        # Activem el mode evaluate
        model.eval()
        running_loss = 0.0
        prediccions = []
        etiquetes = []

        with torch.no_grad():
            for inputs, labels in loader:
                # Tornem a enviar les dades al device que hem definit
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)

                # Calculem i acumulem la pèrdua del lot
                running_loss += criterion(outputs, labels).item() * inputs.size(0)
                # Obtenim la classe amb la puntuació més alta
                valor_maxim, predicted = torch.max(outputs, dim=1)
                # Per últim, guardem les prediccion i les etiquetes, i calculem la pérdua mitjana i l'accuracy
                prediccions.extend(predicted.cpu().numpy())
                etiquetes.extend(labels.cpu().numpy())

        loss = running_loss / len(loader.dataset)
        acc = accuracy_score(etiquetes, prediccions)
        return loss, acc

    # Ara, es moment d'entrenar el model
    # Guardem les mètriques de cada època
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    # Recorrem el conjunt d'entrenament durant 15 èpoques
    for epoch in range(num_epochs):

        # Activem el mode entrenament
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        # Processem les imatges per lots
        for inputs, labels in train_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()

            outputs = model(inputs)
            # Calculem la pèrdua
            loss = criterion(outputs, labels)
            # Calculem els gradients i actualitzem els paràmetres
            loss.backward()
            optimizer.step()

            # Acumulem la pèrdua i comptem els encerts
            running_loss += loss.item() * inputs.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        # Calculem les mètriques d'entrenament de l'època
        train_loss = running_loss / total
        train_acc = correct / total

        val_loss, val_acc = evaluate(model, val_loader)

        # Guardem les mètriques
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Mostrem els resultats
        print(
            f"Època {epoch + 1}/{num_epochs} | "
            f"Pèrdua train: {train_loss:.4f} | "
            f"Accuracy train: {train_acc:.4f} | "
            f"Pèrdua val: {val_loss:.4f} | "
            f"Accuracy val: {val_acc:.4f}"
        )

    # Després de fer l'entrenament, guardem el model
    # Creem la carpeta model
    os.makedirs("model", exist_ok=True)

    # I ho guardem
    torch.save(model.state_dict(), "model/cnn_cifar10.pth")

    print("Model guardat ")

    # Per últim, guardem les dos gràfiques, de la pérdua i l'accuracy
    # Gràfica de pèrdua
    plt.figure(figsize=(8, 5))

    plt.plot(history["train_loss"], label="Entrenament")
    plt.plot(history["val_loss"], label="Validació")

    plt.title("Evolució de la pèrdua")
    plt.xlabel("Època")
    plt.ylabel("Pèrdua")
    plt.legend()
    plt.grid()

    plt.savefig(f"img/grafica_ex5_perdua_{nom_alumne}_{date_time}.png")
    plt.show()

    # Gràfica de l'accuracy
    plt.figure(figsize=(8, 5))

    plt.plot(history["train_acc"], label="Entrenament")
    plt.plot(history["val_acc"], label="Validació")

    plt.title("Evolució de l'accuracy")
    plt.xlabel("Època")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()

    plt.savefig(f"img/graf_{num_grafic}_{nom_alumne}_{date_time}.png")
    plt.show()
    return num_grafic
