import torch
from torch import nn


class CustomCNN(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 10, emb_dim: int = 256):
        super().__init__()
        self.features = nn.Sequential(
            # Blocco 1: 32x32 -> 16x16
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1), #64 filtri indipendenti, che equivalgono a 3 matrici 3x3 impilate, scorrono l'immagine e ogni uno di loro produce una feature map
            #feature map => matrice che rappresenta il risultato prodotto da un filtro dopo aver analizzato l'immagine, ogni filtro analizza informazioni diverse
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Blocco 2: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Blocco 3: 8x8 -> 4x4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        # Strato di embedding (pronto per calcolare le distanze l2 di Core-Set)
        self.embedding = nn.Sequential(
            nn.Linear(256, emb_dim),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(p=0.3)
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, x, return_embedding: bool = False):
        h = self.features(x)
        emb = self.embedding(h)
        logits = self.classifier(self.dropout(emb))
        if return_embedding:
            return logits, emb
        return logits
