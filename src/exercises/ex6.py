from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torch
def exercici6(class_names, testset, model, num_grafic, device, nom_alumne, date_time):
    """
    arguments:
    class_names: nom de les classes
    testset: dades d'entrenament
    model: variable que guarda el model
    num_grafic: comptador per al nombre de gràfics
    device: Dispositiu en que s'executa el model
    nom_alumne: nom de l'alumne
    date_time: temps actual

    Returns
    """
    # Creem el dataloader per al conjunt de test, i seguidament, fem les prediccions
    test_loader = DataLoader(testset, batch_size=128, shuffle=False)
    # Activem el mode eval
    model.eval()

    # Creem les llistes per guardar els resultats
    prediccions_test = []
    etiquetes_test = []

    with torch.no_grad():

        for inputs, labels in test_loader:

            inputs = inputs.to(device)

            # Obtenim les sortides i la classe predita
            outputs = model(inputs)
            valor_maxim, predicted = torch.max(outputs, dim=1)

            # Guardem les prediccions i les etiquetes reals
            prediccions_test.extend(predicted.cpu().numpy())
            etiquetes_test.extend(labels.numpy())

    print("Prediccions obtingudes:", len(prediccions_test))
    print("Etiquetes reals:", len(etiquetes_test))
    # Seguidament, creem l'informe de clasificació, amb les 
    # métriques precision, recall, f1-score de cada
    #  classe, i el accuracy global
    informe = classification_report(
        etiquetes_test, prediccions_test, target_names=class_names
    )

    print(informe)
    # Ara, generem la matriu de confusió i la guardem
    matriu = confusion_matrix(etiquetes_test, prediccions_test)

    fig, ax = plt.subplots(figsize=(10, 8))
    visualitzacio = ConfusionMatrixDisplay(
        confusion_matrix=matriu, display_labels=class_names
    )
    visualitzacio.plot(ax=ax, cmap="Blues")
    ax.set_xticklabels(class_names, rotation=45, ha="right")

    plt.title("Matriu de confusió")
    plt.tight_layout()

    # Guardem la imatge a la carpeta img
    plt.savefig(f"img/grafica_ex6_matriu_{nom_alumne}_{date_time}.png")
    plt.show()
