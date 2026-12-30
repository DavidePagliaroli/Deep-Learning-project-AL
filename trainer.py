"""trainer.py: addestramento e valutazione del modello (un round di Active Learning).

Gli iperparametri di train_model hanno un unico valore di default: lasciali invariati
nelle chiamate da main.py, cosi' restano identici per tutte le strategie e per tutti i round.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


def _to_labels(targets):
    
    return targets.view(-1).long()


def train_model(model, train_aug, labeled_indices, device, seed,
                epochs=25, batch_size=128, lr=1e-3, weight_decay=1e-2,
                num_workers=2, verbose=False):
    #Allena `model` sul sottoinsieme etichettato di `train_aug` (con augmentation).

    subset = Subset(train_aug, [int(i) for i in labeled_indices])

    g = torch.Generator()
    g.manual_seed(int(seed))

    drop_last = len(subset) > batch_size

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        num_workers=num_workers,
        pin_memory=str(device).startswith("cuda"),
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
    )

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    model.train()
    for epoch in range(epochs):
        running_loss, n_seen = 0.0, 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = _to_labels(y).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            n_seen += x.size(0)

        scheduler.step()
        history.append(running_loss / n_seen)
        if verbose:
            print(f"  epoca {epoch + 1:02d}/{epochs}  loss {history[-1]:.4f}")

    model.eval()
    return model, history


@torch.no_grad()
def evaluate(model, test_set, device, batch_size=256, num_workers=2):

    model = model.to(device)
    model.eval()

    loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=str(device).startswith("cuda"),
    )

    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, n_seen = 0.0, 0
    all_preds, all_targets = [], []
    num_classes = None

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = _to_labels(y).to(device, non_blocking=True)

        logits = model(x)
        if isinstance(logits, tuple):  # nel caso il forward restituisca (logits, emb)
            logits = logits[0]
        num_classes = logits.size(1)

        total_loss += criterion(logits, y).item()
        n_seen += y.numel()
        all_preds.append(logits.argmax(dim=1).cpu())
        all_targets.append(y.cpu())

    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets)

    # Matrice di confusione
    cm = torch.bincount(
        targets * num_classes + preds, minlength=num_classes * num_classes
    ).view(num_classes, num_classes).double()

    tp = cm.diag()
    support = cm.sum(dim=1)      # campioni veri per classe
    predicted = cm.sum(dim=0)    # predizioni per classe

    test_acc = (tp.sum() / cm.sum()).item()

    # Solo le classi presenti in y_true (come sklearn.balanced_accuracy_score)
    present = support > 0
    balanced_acc = (tp[present] / support[present]).mean().item()

    # Solo le classi presenti in y_true o y_pred (come sklearn.f1_score, average="macro")
    active = (support + predicted) > 0
    macro_f1 = (2 * tp[active] / (support[active] + predicted[active])).mean().item()

    return {
        "test_acc": test_acc,
        "balanced_acc": balanced_acc,
        "macro_f1": macro_f1,
        "test_loss": total_loss / n_seen,
    }

"""
incapsula tutta la logica di addestramento e valutazione per il singolo round per un singolo round
vengono normalizzate le etichette
effettua il training per un determinato numero di epoche
calcola le metriche...
"""