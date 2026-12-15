import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


# ==========================================
# 1. CONFIGURAZIONE E IPERPARAMETRI
# ==========================================
CONFIG = {
    "seed": 42,
    "initial_size": 2500,     # 5% di CIFAR-10 (50.000 immagini totali)
    "query_size": 2500,       # Nuove immagini selezionate a ogni round
    "num_rounds": 5,          # Round totali (da 2.500 fino a 12.500 immagini)
    "epochs": 25,             # Epoche di addestramento per round (aumenta a 50-80 per risultati finali)
    "batch_size": 128,
    "lr": 1e-3,
    "num_workers": 2,         # Su Windows, se dà problemi, imposta a 0
}


def set_seed(seed: int):
    """Fissa tutti i seed per garantire la riproducibilità degli esperimenti."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. ARCHITETTURA CNN PERSONALIZZATA
# ==========================================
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


# ==========================================
# 3. FUNZIONI DI TRAINING E VALUTAZIONE
# ==========================================
def train_model(model, train_loader, device, epochs: int, lr: float):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.to(device)
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        scheduler.step()

    return model


@torch.no_grad()
def evaluate_model(model, test_loader, device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


# ==========================================
# 4. STRATEGIA DI QUERY (RANDOM SAMPLING)
# ==========================================
def query_random(unlabeled_indices: np.ndarray, query_size: int, rng: np.random.Generator) -> np.ndarray:
    """Seleziona uniformemente a caso 'query_size' nuovi indici dal pool non etichettato."""
    n_select = min(query_size, len(unlabeled_indices))
    return rng.choice(unlabeled_indices, size=n_select, replace=False)


# ==========================================
# 5. LOOP PRINCIPALE DI ACTIVE LEARNING
# ==========================================
def run_active_learning():
    set_seed(CONFIG["seed"])
    rng = np.random.default_rng(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo in uso: {device}")

    # Normalizzazione standard per CIFAR-10
    cifar10_mean = (0.4914, 0.4822, 0.4465)
    cifar10_std = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std),
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std),
    ])

    # Caricamento dataset
    train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
    test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=eval_transform)

    test_loader = DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=(device.type == "cuda"),
    )

    # Maschera booleana per gestire in modo pulito pool etichettato e non etichettato
    num_total = len(train_dataset)
    labeled_mask = np.zeros(num_total, dtype=bool)

    # Pool iniziale scelto uniformemente a caso
    initial_indices = rng.choice(np.arange(num_total), size=CONFIG["initial_size"], replace=False)
    labeled_mask[initial_indices] = True

    history_num_labeled = []
    history_test_acc = []

    for round_idx in range(CONFIG["num_rounds"]):
        labeled_indices = np.where(labeled_mask)[0]
        unlabeled_indices = np.where(~labeled_mask)[0]

        print(f"\n--- Round {round_idx + 1}/{CONFIG['num_rounds']} | "
              f"Etichettati: {len(labeled_indices)} | Non etichettati: {len(unlabeled_indices)} ---")

        # 1. Crea DataLoader solo sui dati attualmente etichettati
        labeled_subset = Subset(train_dataset, labeled_indices)
        train_loader = DataLoader(
            labeled_subset,
            batch_size=CONFIG["batch_size"],
            shuffle=True,
            num_workers=CONFIG["num_workers"],
            pin_memory=(device.type == "cuda"),
        )

        # 2. Inizializza e addestra una nuova CNN da zero (protocollo del paper)
        model = CustomCNN(in_channels=3, num_classes=10, emb_dim=256)
        model = train_model(model, train_loader, device, epochs=CONFIG["epochs"], lr=CONFIG["lr"])

        # 3. Valuta sul test set
        test_acc = evaluate_model(model, test_loader, device)
        print(f"Test Accuracy: {test_acc:.2f}%")

        history_num_labeled.append(len(labeled_indices))
        history_test_acc.append(test_acc)

        # 4. Query di nuovi campioni (tranne dopo l'ultimo round)
        if round_idx < CONFIG["num_rounds"] - 1:
            new_indices = query_random(unlabeled_indices, CONFIG["query_size"], rng)
            labeled_mask[new_indices] = True

    # ==========================================
    # 6. VISUALIZZAZIONE CURVA DI APPRENDIMENTO
    # ==========================================
    plt.figure(figsize=(7, 5))
    plt.plot(history_num_labeled, history_test_acc, marker="o", linewidth=2, label="Random Sampling")
    plt.xlabel("Numero di immagini etichettate")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Active Learning su CIFAR-10 (Prova Generale)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("curva_active_learning_random.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    run_active_learning()