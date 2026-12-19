"""Esperimento 1 su bloodmnist: stesso budget totale, numero di round variabile.

Il totale finale di campioni etichettati e' fissato a circa il 20% del training set
(2400 su 11959) e viene spalmato su 4, 10 o 19 round: il budget per round
si ricava di conseguenza. Pool iniziale, strategie, seed, epoche e iperparametri
sono identici in tutte le run, quindi cambia solo la granularita' delle query.

Uso (Colab, dalla cartella del repository, con Drive montato):
    %run exp1_bloodmnist.py
oppure:
    !python exp1_bloodmnist.py

Le run gia' completate vengono saltate: se Colab si disconnette basta rilanciare.

Risultati (una cartella base per ogni numero di round, cosi' non si sovrascrivono):
    OUT_ROOT/R04/results/bloodmnist/<strategia>/seed_<n>/
    OUT_ROOT/R10/results/bloodmnist/<strategia>/seed_<n>/
    OUT_ROOT/R19/results/bloodmnist/<strategia>/seed_<n>/

Grafici e tabelle, una configurazione alla volta:
    !python visualize.py --base-dir <OUT_ROOT>/R10 --datasets bloodmnist
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

# ============================ CONFIGURAZIONE ============================
DATASET = "bloodmnist"
NUM_TRAIN = 11959        # solo per il riepilogo (il valore reale e' in config.json)
INIT_SIZE = 240             # pool iniziale = 10% del totale finale
ROUNDS_LIST = [10, 4, 19]        # 10 = configurazione di riferimento, poi gli estremi
STRATEGIES = ["random", "entropy", "bald", "coreset"]
SEEDS = [0, 1, 2]

DATA_DIR = "/content/drive/MyDrive/AL_data"
OUT_ROOT = "/content/drive/MyDrive/AL_results/exp1_rounds"
MAIN = "main.py"
EXTRA_ARGS = []                  # es. ["--epochs", "25"]; vale per TUTTE le run
DRY_RUN = False                  # True: stampa i comandi senza eseguirli
# ========================================================================

TOTAL = INIT_SIZE * 10           # campioni etichettati alla fine di ogni run


def budget_for(rounds):
    """Budget per round tale che init + budget * (rounds - 1) = TOTAL."""
    budget, rest = divmod(TOTAL - INIT_SIZE, rounds - 1)
    if rest:
        raise ValueError(f"{TOTAL - INIT_SIZE} non e' divisibile per {rounds - 1}: "
                         f"scegli un INIT_SIZE pari o cambia i round")
    return budget


def ensure_drive():
    if not OUT_ROOT.startswith("/content/drive") or os.path.isdir("/content/drive/MyDrive"):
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

    print(f"Esperimento 1 - {DATASET}: totale finale {TOTAL} campioni "
          f"({100 * TOTAL / NUM_TRAIN:.1f}% di {NUM_TRAIN})")
    for rounds in ROUNDS_LIST:
        print(f"  R={rounds:2d}: init {INIT_SIZE} + {budget_for(rounds)} x {rounds - 1} query "
              f"-> {OUT_ROOT}/R{rounds:02d}")

    jobs = [(seed, rounds, strategy)
            for seed in SEEDS for rounds in ROUNDS_LIST for strategy in STRATEGIES]
    failed = []
    t_all = time.time()

    for i, (seed, rounds, strategy) in enumerate(jobs, 1):
        out_dir = Path(OUT_ROOT) / f"R{rounds:02d}"
        run_dir = out_dir / "results" / DATASET / strategy / f"seed_{seed}"
        tag = f"[{i}/{len(jobs)}] {DATASET} | R={rounds} | {strategy} | seed {seed}"

        if is_done(run_dir, rounds):
            print(f"{tag}: gia' completata, salto")
            continue

        cmd = [sys.executable, MAIN,
               "--dataset", DATASET, "--strategy", strategy, "--seed", str(seed),
               "--init_size", str(INIT_SIZE), "--budget", str(budget_for(rounds)),
               "--rounds", str(rounds),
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
