"""trainer.py: addestramento e valutazione del modello (un round di Active Learning).

Gli iperparametri di train_model hanno un unico valore di default: lasciali invariati
nelle chiamate da main.py, cosi' restano identici per tutte le strategie e per tutti i round.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


def _to_labels(targets):
    """Porta le etichette a un tensore 1D di interi (MedMNIST le da' con shape (B, 1))."""
    return targets.view(-1).long()


def train_model(model, train_aug, labeled_indices, device, seed,
                epochs=25, batch_size=128, lr=1e-3, weight_decay=1e-2,
                num_workers=2, verbose=False):
    """Allena `model` sul sottoinsieme etichettato di `train_aug` (con augmentation).

    Args:
        model: rete gia' inizializzata (nuova a ogni round).
        train_aug: dataset di training con augmentation.
        labeled_indices: indici del pool etichettato.
        device: 'cuda' / 'cpu'.
        seed: seed per l'ordine dei batch (e per l'augmentation). In main.py conviene
              passare un valore diverso per round, ad es. seed + round.
        epochs, batch_size, lr, weight_decay: iperparametri (AdamW + CosineAnnealingLR).
        num_workers: processi del DataLoader (metti 0 se hai problemi su Colab).
        verbose: se True stampa la loss media a ogni epoca.

    Returns:
        (model, history): modello addestrato (in eval()) e lista delle loss medie per epoca.
    """
    subset = Subset(train_aug, [int(i) for i in labeled_indices])

    # Generator dedicato: rende riproducibile l'ordine dei batch. Il DataLoader ricava da
    # qui anche il base_seed dei worker, quindi anche l'augmentation risulta riproducibile.
    g = torch.Generator()
    g.manual_seed(int(seed))

    # Scarto l'ultimo batch incompleto: pochi campioni sbilancerebbero le statistiche
    # della BatchNorm. Con lo shuffle a ogni epoca nessun campione è escluso sempre.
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
    """Valuta `model` su `test_set` in eval() e senza gradienti.

    Returns:
        dict con:
          - test_acc: accuratezza
          - balanced_acc: media dei recall per classe (utile per MedMNIST sbilanciato)
          - macro_f1: media degli F1 per classe
          - test_loss: cross-entropy media
    """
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

    # Matrice di confusione (righe = classe vera, colonne = predetta)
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