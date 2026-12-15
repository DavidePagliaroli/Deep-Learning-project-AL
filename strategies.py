import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


def random_sampling(
    model, train_eval, labeled_indices, unlabeled_indices, budget, device,
    batch_size=128, rng=None,
):
    """Seleziona 'budget' indici casualmente senza reinserimento dal pool non etichettato."""
    unlabeled_indices = np.asarray(unlabeled_indices)
    if budget >= len(unlabeled_indices):
        return [int(i) for i in unlabeled_indices]

    rng = np.random.default_rng(rng)
    chosen = rng.choice(unlabeled_indices, size=budget, replace=False)
    return [int(i) for i in chosen]


@torch.no_grad()
def max_entropy_sampling(
    model, train_eval, labeled_indices, unlabeled_indices, budget, device,
    batch_size=128, rng=None,
):
    """Seleziona i 'budget' campioni su cui la distribuzione predittiva ha entropia di Shannon massima."""
    unlabeled_indices = np.asarray(unlabeled_indices)
    if budget >= len(unlabeled_indices):
        return [int(i) for i in unlabeled_indices]

    was_training = model.training
    model.eval()

    unlabeled_subset = Subset(train_eval, unlabeled_indices.tolist())
    loader = DataLoader(unlabeled_subset, batch_size=batch_size, shuffle=False)

    entropies = []
    for x, _ in loader:
        x = x.to(device)
        log_probs = F.log_softmax(model(x), dim=1)
        batch_entropy = -(log_probs.exp() * log_probs).sum(dim=1)
        entropies.append(batch_entropy.cpu())

    model.train(was_training)

    entropies = torch.cat(entropies)
    top_local_idx = torch.topk(entropies, k=budget, largest=True).indices.tolist()

    # Rimappatura dagli indici locali del Subset agli indici globali del training set
    return [int(unlabeled_indices[i]) for i in top_local_idx]


STRATEGIES = {
    "random": random_sampling,
    "entropy": max_entropy_sampling,
}


def select_samples(
    strategy_name,
    model,
    train_eval,
    labeled_indices,
    unlabeled_indices,
    budget,
    device,
    batch_size=128,
    rng=None,
):
    """
    'rng' può essere un intero (seed) oppure un np.random.Generator.
    Per run riproducibili crea il Generator UNA volta per esperimento
    (np.random.default_rng(seed)) e passalo a ogni round.
    """
    strategy_name = strategy_name.lower()
    if strategy_name not in STRATEGIES:
        raise ValueError(
            f"Strategia '{strategy_name}' non supportata. Scelte valide: {list(STRATEGIES)}"
        )
    return STRATEGIES[strategy_name](
        model=model,
        train_eval=train_eval,
        labeled_indices=labeled_indices,
        unlabeled_indices=unlabeled_indices,
        budget=budget,
        device=device,
        batch_size=batch_size,
        rng=rng,
    )

"""
Come per dataset.py, la scelta della strategia avviene tramite una funzione che mappa
il nome della strategia alla funzione corrispondente

Random sampling: seleziona casualmente un sottoinsieme di campioni non etichettati
Max entropy sampling: seleziona i campioni non etichettati su cui la distribuzione predittiva 
del modello ha entropia di Shannon massima, indicando incertezza massima del modello su tali campioni

Riguarda la formula dell'entropia di shannon

@torch.no_grad() disattiva il motore matematico che altrimenti calcolerebbe dei gradienti
non utilizzati in questo specifico codice

attraverso model.eval(), il modello entra in modalità inferenziale
significa che il modello disattiva i comportamenti che risultano utili solo durante l'addestramento
come il dropout e la batch normalizzation

subset serve per prendere da train eval solo i dati non etichettati risparmiando memoria
DataLoader è semplicemente un tipo iterabile utilizzato per fornire i dati a una NN

logits = model(x)
logits sono dei valori prodotti dall'ultimo strato, quello lineare, i valori sono numeri reali
il tensore ha shape BxC (dimensione del batch x numero classi dataset)
il valore più alto in una riga indica la classe a cui è associata la probabilità maggiore
applicando la softmax i logits vengono trasformati in probabilità

model(x) il dato campionato viene fatto passare lungo la rete per produrre i logits

infine si prendono i k elementi con maggior incertezza
"""