"""Esperimento 2 su cifar10: pool iniziale e numero di round fissi, budget per round variabile.

Con INIT_SIZE = 1000 e ROUNDS = 10 il totale finale vale 1000 + 9 * budget:

    budget  250 ->  3250 campioni ( 6.5%)
    budget  500 ->  5500 campioni (11.0%)
    budget 1000 -> 10000 campioni (20.0%)   <- riferimento, gia' calcolato nell'esperimento 1 (R=10)
    budget 2000 -> 19000 campioni (38.0%)

Strategie, seed, epoche e iperparametri sono identici in tutte le run, quindi cambia solo
il numero di campioni richiesti a ogni round (e, di conseguenza, quanto lontano arriva la curva).

Uso (Colab, dalla cartella del repository, con Drive montato):
    %run exp2_cifar10.py

Le run gia' completate vengono saltate: se Colab si disconnette basta rilanciare.

Risultati (una cartella base per ogni budget, cosi' non si sovrascrivono):
    OUT_ROOT/B0250/results/cifar10/<strategia>/seed_<n>/
    OUT_ROOT/B0500/results/cifar10/<strategia>/seed_<n>/
    OUT_ROOT/B2000/results/cifar10/<strategia>/seed_<n>/
    il budget 1000 riusa le run di exp1_rounds/R10 (stessa configurazione, nessun ricalcolo)

Grafici e tabelle, una configurazione alla volta:
    !python visualize.py --base-dir <OUT_ROOT>/B0500 --datasets cifar10
    !python visualize.py --base-dir <EXP1_R10> --datasets cifar10      # budget 1000
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

# ============================ CONFIGURAZIONE ============================
DATASET = "cifar10"
NUM_TRAIN = 50000                # solo per il riepilogo (il valore reale e' in config.json)
INIT_SIZE = 1000                 # pool iniziale (fisso)
ROUNDS = 10                      # numero di round (fisso)
BUDGETS = [1000, 250, 500, 2000]  # budget per round; 1000 = riferimento
STRATEGIES = ["random", "entropy", "bald", "coreset"]
SEEDS = [0, 1, 2]

DATA_DIR = "/content/drive/MyDrive/AL_data"
OUT_ROOT = "/content/drive/MyDrive/AL_results/exp2_budget"
EXP1_R10 = "/content/drive/MyDrive/AL_results/exp1_rounds/R10"
REUSE_EXP1 = True                # budget 1000 = esperimento 1 con R=10: non lo rifaccio
MAIN = "main.py"
EXTRA_ARGS = []                  # es. ["--epochs", "25"]; vale per TUTTE le run
DRY_RUN = False                  # True: stampa i comandi senza eseguirli
# ========================================================================


def total_for(budget):
    return INIT_SIZE + budget * (ROUNDS - 1)


def out_dir_for(budget):
    # stessa configurazione (init 1000, 10 round, budget 1000) dell'esperimento 1 con R=10
    if REUSE_EXP1 and (INIT_SIZE, ROUNDS, budget) == (1000, 10, 1000):
        return Path(EXP1_R10)
    return Path(OUT_ROOT) / f"B{budget:04d}"


def ensure_drive():
    if os.path.isdir("/content/drive/MyDrive"):
        return
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception:
        pass
    if not os.path.isdir("/content/drive/MyDrive"):
        # senza Drive i risultati finirebbero in una cartella locale e andrebbero persi
        raise SystemExit("Drive non montato: esegui in una cella "
                         "'from google.colab import drive; drive.mount(\"/content/drive\")' e rilancia.")


def is_done(run_dir, rounds):
    path = run_dir / "metrics.json"
    if not path.exists():
        return False
    try:
        return len(json.loads(path.read_text(encoding="utf-8"))) >= rounds
    except (OSError, ValueError):
        return False


def run(cmd):
    """Esegue il comando mostrando l'output riga per riga (anche nelle celle di Colab)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="")
    return proc.wait()


def main():
    if not DRY_RUN:
        ensure_drive()

    for budget in BUDGETS:
        if total_for(budget) > NUM_TRAIN:
            raise ValueError(f"budget {budget}: servono {total_for(budget)} campioni, "
                             f"il training set ne ha {NUM_TRAIN}")

    print(f"Esperimento 2 - {DATASET}: init {INIT_SIZE}, {ROUNDS} round, budget per round variabile")
    for budget in BUDGETS:
        total = total_for(budget)
        print(f"  budget {budget:4d}: totale {total:5d} ({100 * total / NUM_TRAIN:4.1f}%) "
              f"-> {out_dir_for(budget)}")

    jobs = [(seed, budget, strategy)
            for seed in SEEDS for budget in BUDGETS for strategy in STRATEGIES]
    failed = []
    t_all = time.time()

    for i, (seed, budget, strategy) in enumerate(jobs, 1):
        out_dir = out_dir_for(budget)
        run_dir = out_dir / "results" / DATASET / strategy / f"seed_{seed}"
        tag = f"[{i}/{len(jobs)}] {DATASET} | budget={budget} | {strategy} | seed {seed}"

        if is_done(run_dir, ROUNDS):
            print(f"{tag}: gia' completata, salto")
            continue

        cmd = [sys.executable, MAIN,
               "--dataset", DATASET, "--strategy", strategy, "--seed", str(seed),
               "--init_size", str(INIT_SIZE), "--budget", str(budget),
               "--rounds", str(ROUNDS),
               "--data_dir", DATA_DIR, "--out_dir", str(out_dir), *EXTRA_ARGS]
        print(f"\n{tag}\n  $ {' '.join(cmd)}")
        if DRY_RUN:
            continue

        t0 = time.time()
        if run(cmd) != 0:
            print(f"  !! run fallita: {tag}")
            failed.append(tag)
        else:
            print(f"  completata in {(time.time() - t0) / 60:.1f} min")

    print(f"\nFinito in {(time.time() - t_all) / 60:.1f} min.")
    if failed:
        print("Run fallite (rilancia lo script per riprovarle):")
        for tag in failed:
            print("  -", tag)


if __name__ == "__main__":
    main()
