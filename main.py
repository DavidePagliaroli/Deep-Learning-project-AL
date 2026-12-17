"""main.py: loop di Active Learning (una run = dataset x strategia x seed).

Esempio:
    python main.py --dataset cifar10 --strategy coreset --seed 0 \
        --data_dir ./data --out_dir /content/drive/MyDrive/AL_results
"""

import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import get_dataset
from model import CustomCNN
from strategies import select_samples
from trainer import train_model, evaluate
from utils import (set_seed, get_base_dir, get_run_dir, save_config,
                   log_metrics, save_embeddings)

DATASETS = ["cifar10", "cifar100", "svhn", "bloodmnist", "pathmnist"]
STRATEGIES = ["random", "entropy", "bald", "coreset"]


def parse_args():
    p = argparse.ArgumentParser(description="Active Learning per CNN (Core-Set vs baseline)")

    # Esperimento
    p.add_argument("--dataset", choices=DATASETS, default="cifar10")
    p.add_argument("--strategy", choices=STRATEGIES, default="random")
    p.add_argument("--seed", type=int, default=0)

    # Protocollo Active Learning
    p.add_argument("--init_size", type=int, default=2500, help="dimensione del pool iniziale s^0")
    p.add_argument("--budget", type=int, default=2500, help="campioni aggiunti per round")
    p.add_argument("--rounds", type=int, default=5, help="numero di round (round 0 = solo pool iniziale)")

    # Training (uguali per tutte le strategie e per tutti i round)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--num_workers", type=int, default=2)

    # Modello (per l'ablation sul dropout; se omesso si usa il default di CustomCNN)
    p.add_argument("--conv_dropout_p", type=float, default=None)

    # Percorsi
    p.add_argument("--data_dir", type=str, default="./data")
    p.add_argument("--out_dir", type=str, default=None,
                   help="cartella dei risultati (es. su Drive); se omessa usa utils.get_base_dir()")

    # Embedding per t-SNE/UMAP (pesanti: attivali solo per le run che ti servono)
    p.add_argument("--save_embeddings", action="store_true")
    return p.parse_args()


def get_labels(dataset):
    """Etichette come array 1D: .targets per CIFAR, .labels per SVHN e MedMNIST."""
    labels = dataset.targets if hasattr(dataset, "targets") else dataset.labels
    return np.asarray(labels).reshape(-1)


@torch.no_grad()
def extract_embeddings(model, dataset, device, batch_size=256, num_workers=2):
    """Embedding (ingresso del classificatore) di tutto `dataset`, nell'ordine originale."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.startswith("cuda"))
    out = []
    for x, _ in loader:
        _, emb = model(x.to(device, non_blocking=True), return_embedding=True)
        out.append(emb.cpu())
    return torch.cat(out).numpy().astype(np.float32)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Dataset ---------------------------------------------------------------------------
    train_aug, train_eval, test_set, meta = get_dataset(args.dataset, args.data_dir)
    num_train = len(train_eval)

    needed = args.init_size + args.budget * (args.rounds - 1)
    if needed > num_train:
        raise ValueError(f"Il protocollo richiede {needed} campioni etichettati ma il training set "
                         f"ne ha {num_train}: riduci init_size, budget o rounds.")

    # --- Cartella della run e configurazione -----------------------------------------------
    base_dir = args.out_dir if args.out_dir else get_base_dir()
    run_dir = get_run_dir(base_dir, args.dataset, args.strategy, args.seed)
    config = {**vars(args), "device": device, "num_train": num_train}
    save_config(run_dir, config)
    print(f"[run] {args.dataset} | {args.strategy} | seed {args.seed} | {device} | {run_dir}")

    # --- Pool iniziale: dipende solo dal seed, quindi uguale per tutte le strategie --------
    rng = np.random.default_rng(args.seed)
    labeled = rng.choice(num_train, size=args.init_size, replace=False).astype(np.int64)
    unlabeled = np.setdiff1d(np.arange(num_train), labeled)  # ordinato, deterministico

    labels_all = get_labels(train_eval) if args.save_embeddings else None
    model_kwargs = {}
    if args.conv_dropout_p is not None:
        model_kwargs["conv_dropout_p"] = args.conv_dropout_p

    t_start = time.perf_counter()

    # --- Ciclo di Active Learning -----------------------------------------------------------
    for r in range(args.rounds):
        is_last = r == args.rounds - 1

        # 1. Modello nuovo da zero, con inizializzazione riproducibile
        set_seed(args.seed + r)
        model = CustomCNN(in_channels=meta["in_channels"],
                          num_classes=meta["num_classes"], **model_kwargs).to(device)

        # 2. Addestramento sul pool etichettato (con augmentation)
        t0 = time.perf_counter()
        model, history = train_model(
            model, train_aug, labeled, device, seed=args.seed + r,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            weight_decay=args.weight_decay, num_workers=args.num_workers)
        train_time = time.perf_counter() - t0

        # 3. Valutazione sul test set
        metrics = evaluate(model, test_set, device, num_workers=args.num_workers)

        # 4. Query (non all'ultimo round): selezione su train_eval, senza augmentation
        selected = np.array([], dtype=np.int64)
        select_time = 0.0
        if not is_last:
            t0 = time.perf_counter()
            selected = select_samples(
                strategy_name=args.strategy, model=model, train_eval=train_eval,
                labeled_indices=labeled, unlabeled_indices=unlabeled,
                budget=min(args.budget, len(unlabeled)), device=device,
                batch_size=args.batch_size, rng=rng)
            selected = np.asarray(selected, dtype=np.int64)
            select_time = time.perf_counter() - t0

            # Controlli di coerenza: indici nuovi, senza duplicati, tutti non ancora etichettati
            assert len(np.unique(selected)) == len(selected), "indici duplicati in selected"
            assert np.isin(selected, unlabeled).all(), "selected contiene indici gia' etichettati"

        # 5. Salvataggio incrementale (un solo record per round, tempi inclusi)
        record = {
            "round": r,
            "num_labeled": int(len(labeled)),
            "labeled_pct": 100.0 * len(labeled) / num_train,
            **metrics,
            "train_loss": float(history[-1]),
            "train_time": train_time,
            "select_time": select_time,
            "elapsed": time.perf_counter() - t_start,
        }
        log_metrics(run_dir, record)

        if args.save_embeddings:
            save_embeddings(run_dir, r,
                            embeddings=extract_embeddings(model, train_eval, device,
                                                          num_workers=args.num_workers),
                            labels=labels_all, labeled=labeled, selected=selected)

        print(f"[round {r}] labeled={len(labeled)} ({record['labeled_pct']:.1f}%) "
              f"acc={metrics['test_acc']:.4f} bal_acc={metrics['balanced_acc']:.4f} "
              f"train={train_time:.0f}s select={select_time:.0f}s")

        # 6. Oracolo simulato: sposta gli indici selezionati da unlabeled a labeled
        if not is_last:
            labeled = np.concatenate([labeled, selected])
            unlabeled = np.setdiff1d(unlabeled, selected)  # resta ordinato

    print(f"[done] tempo totale {time.perf_counter() - t_start:.0f}s")


if __name__ == "__main__":
    main()