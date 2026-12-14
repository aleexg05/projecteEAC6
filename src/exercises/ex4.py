# Definim l'arquitectura definida
import torch.nn as nn
import torch.nn.functional as F


class CNN_CIFAR10(nn.Module):
    """
    Defineix l'estructura de la CNN per classificar imatges de CIFAR-10.

    """

    def __init__(self, num_classes=10):
        """
        Inicialitza les capes de la xarxa

        Args:
            num_classes:nombre de classes
        """
        super(CNN_CIFAR10, self).__init__()
        # Bloc convolucional 1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        # Bloc convolucional 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        # Bloc convolucional 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        # Després de 3 pooling: 32x32 -> 16x16 -> 8x8 -> 4x4
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        """
        Processa un lot d'imatges a través de la xarxa.
        Args:
            x: tensor que conté les imatges d'entrada.
        Returns:
        x: tensor amb una puntuació per classe per a cada imatge.
        """
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)  # flatten
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
