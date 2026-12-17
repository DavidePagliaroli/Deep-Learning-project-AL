import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch import nn

#SONO STATE AGGIUNGIUNTE QUESTE DUE FUNZIONI
"""
make_loader => invece di generare il loader dentro il metodo della strategia (come avviene in max_entropy) 
si delega a questa funzione
"""
def _make_loader(dataset, indices, batch_size):
    """DataLoader sequenziale (shuffle=False) sul sottoinsieme 'indices' del dataset."""
    subset = Subset(dataset, [int(i) for i in indices])
    return DataLoader(subset, batch_size=batch_size, shuffle=False)
 
"""
Questo invece è fondamentale in quanto core set ha la necessità di analizzare i vettori di embedding
per la scelta dell'elemento da etichettare
"""
def _compute_embeddings(model, dataset, indices, device, batch_size):
    """Embedding (attivazioni dello strato FC prima del classificatore) dei campioni richiesti."""
    loader = DataLoader(Subset(dataset, list(indices)), batch_size=batch_size, shuffle=False)
    embeddings = []
    for x, _ in loader:
        _, emb = model(x.to(device), return_embedding=True)
        embeddings.append(emb)
    return torch.cat(embeddings)

"""
Metodo per riattiavare i dropout anche in modalità eval in quanto il dropout è necessario per BALD
"""
def _enable_mc_dropout(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()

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

@torch.no_grad()
def bald_sampling(
    model, train_eval, labeled_indices, unlabeled_indices, budget, device,
    batch_size=128, rng=None, num_mc=20,
):
    unlabeled_indices = np.asarray(unlabeled_indices)
    if budget >= len(unlabeled_indices):
        return [int(i) for i in unlabeled_indices]

    was_training = model.training
    _enable_mc_dropout(model)

    loader = DataLoader(Subset(train_eval, unlabeled_indices.tolist()),
                        batch_size=batch_size, shuffle=False)

    scores = []
    for x, _ in loader:
        x = x.to(device)
        sum_probs, sum_entropy = 0, 0
        for _ in range(num_mc):
            log_probs = F.log_softmax(model(x), dim=1)
            probs = log_probs.exp()
            sum_probs = sum_probs + probs
            sum_entropy = sum_entropy - (probs * log_probs).sum(dim=1)
        mean_probs = sum_probs / num_mc
        entropy_of_mean = -torch.special.xlogy(mean_probs, mean_probs).sum(dim=1)
        # BALD = H[media delle predizioni] - media delle H
        scores.append((entropy_of_mean - sum_entropy / num_mc).cpu())

    model.train(was_training)

    top = torch.topk(torch.cat(scores), k=budget).indices.tolist()
    return [int(unlabeled_indices[i]) for i in top]
 
 
@torch.no_grad()
def coreset_sampling(
    model, train_eval, labeled_indices, unlabeled_indices, budget, device,
    batch_size=128, rng=None,
):
    """k-Center-Greedy (Algoritmo 1 di Sener & Savarese, 2018)."""
    unlabeled_indices = np.asarray(unlabeled_indices)
    if budget >= len(unlabeled_indices):
        return [int(i) for i in unlabeled_indices]
 
    was_training = model.training
    model.eval()
    emb_u = _compute_embeddings(model, train_eval, unlabeled_indices.tolist(), device, batch_size)
    emb_l = _compute_embeddings(
        model, train_eval, np.asarray(labeled_indices).tolist(), device, batch_size
    )
    model.train(was_training)
 
    # min_dist[i] = distanza del punto i dal centro più vicino (all'inizio: il pool etichettato)
    min_dist = torch.full((len(emb_u),), float("inf"), device=emb_u.device)
    for centers in emb_l.split(1024):  # a blocchi, per non saturare la memoria
        dist = torch.cdist(emb_u, centers, compute_mode="donot_use_mm_for_euclid_dist")
        min_dist = torch.minimum(min_dist, dist.min(dim=1).values)
 
    selected = []
    for _ in range(budget):
        idx = int(torch.argmax(min_dist))  # il punto meno coperto
        selected.append(int(unlabeled_indices[idx]))
        # il punto scelto diventa un centro: aggiorno solo rispetto a lui
        dist_new = torch.linalg.vector_norm(emb_u - emb_u[idx], dim=1)
        min_dist = torch.minimum(min_dist, dist_new)
        min_dist[idx] = -1.0  # non può essere riselezionato
 
    return selected

STRATEGIES = {
    "random": random_sampling,
    "entropy": max_entropy_sampling,
    "bald" : bald_sampling,
    "coreset": coreset_sampling,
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

- Random sampling: seleziona casualmente un sottoinsieme di campioni non etichettati

- Max entropy sampling: seleziona i campioni non etichettati su cui la distribuzione predittiva 
  del modello ha entropia di Shannon massima, indicando incertezza massima del modello su tali campioni
  Riguarda la formula dell'entropia di shannon

- MonteCarlo dropout/Bayesian Active Learning by Disagreement due tecniche diverse adottate insieme
  questa combinazione viene utilizzata per superare i limiti di Max entropy
  la CNN viene addestrata sui dati attualmente etichettati
  Successivamente ogni dato non etichettato viene elaborato dal modello T volte
  Il dropout sui layer convoluzionali fa si che l'elaborazione dello stesso dato non sia determininstica
  (in sostanza e come se ponessi la stessa domanda ma a reti neurali leggermente diverse)
  Successivamente BALD assegna uno score ad ogni elemento (entropia della media - media dell'entropia)
  in sostanza BALD ricerca elementi tali per cui: T modelli sono sicuri dell'etichetta assegnata 
  ma sono in disaccordo tra di loro

  Una delle problematiche di questa tecnica è che potrebbero essere scelti elementi molto correlati tra di loro

- coreset rispetto alla tecnica precedente che considerava l'incertezza del modello
  ora consideriamo il processo di AL come un problema di copertura geometrica dello spazio delle feature
  Semplicando di molto, l'algoritmo lavora in questo modo:
  seleziona i punti non etichettati più distanti (isolati) dai punti etichettati nello spazio delle feature
  ad ogni selezione ricalcola le distanze, continua fino alla fine del budget e invia i punti all'oracolo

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