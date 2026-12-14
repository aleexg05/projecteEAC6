import torch

from exercises.ex4 import CNN_CIFAR10


def test_sortida_model():
    # Creem el model amb 10 classes
    model = CNN_CIFAR10(num_classes=10)
    model.eval()

    # Simulem un lot de 4 imatges de 3 canals i 32 x 32 píxels
    imatges = torch.randn(4, 3, 32, 32)


    with torch.no_grad():
        sortida = model(imatges)

    # Comprovem que hi ha 4 resultats amb 10 valors cadascun
    assert sortida.shape == (4, 10)