"""CIFAR-100 fino al 50% di dati etichettati: round iniziale + 15 query, 4 strategie.

Default: pool iniziale 2500 (5%, 25 immagini per classe), budget 1500 per round, 16 round
(round 0 + 15 query) -> 2500 + 1500 * 15 = 25000 campioni (50% di 50000).
Checkpoint: 20% esatto al round 5 (10000), 50% al round 15; il resto cade vicino a 8, 11, 14, 17, 23, 29, 35, 41%.

Uso da cella Colab (Drive montato in una cella precedente, repository come cartella corrente):
    !python exp_cifar100_50.py --seeds 0 --num_workers 10          # prima prova: 4 run, misuri i tempi
    !python exp_cifar100_50.py --seeds 1 2 --num_workers 10        # poi gli altri seed
    !python exp_cifar100_50.py --dry_run                           # stampa i comandi senza eseguirli

Qualsiasi altro argomento viene passato a main.py (es. --epochs 25 --batch_size 128).
Le run gia' completate vengono saltate, quindi dopo una disconnessione basta rilanciare lo stesso comando.

Risultati:  <out_dir>/results/cifar100/<strategia>/seed_<n>/
Grafici:    !python visualize.py --base-dir <out_dir> --datasets cifar100
Il file <out_dir>/run_info.jsonl registra data, commit del codice e parametri di ogni lancio.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

DATASET = "cifar100"
NUM_TRAIN = 50000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--strategies", nargs="+", default=["random", "entropy", "bald", "coreset"])
    p.add_argument("--init_size", type=int, default=2500)
    p.add_argument("--budget", type=int, default=1500)
    p.add_argument("--rounds", type=int, default=16, help="round 0 incluso: 16 = round iniziale + 15 query")
    p.add_argument("--num_workers", type=int, default=10)
    p.add_argument("--data_dir", default="/content/drive/MyDrive/AL_data")
    p.add_argument("--out_dir", default="/content/drive/MyDrive/AL_results/exp4_cifar100_50")
    p.add_argument("--main", default="main.py")
    p.add_argument("--dry_run", action="store_true", help="stampa i comandi senza eseguirli")
    return p.parse_known_args()      # argomenti sconosciuti -> inoltrati a main.py


def ensure_drive(path):
    if not str(path).startswith("/content/drive") or os.path.isdir("/content/drive/MyDrive"):
        return
    raise SystemExit("Drive non montato: esegui prima, in una cella, "
                     "'from google.colab import drive; drive.mount(\"/content/drive\")' e rilancia.")


def is_done(run_dir, rounds):
    try:
        return len(json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))) >= rounds
    except (OSError, ValueError):
        return False


def run(cmd):
    """Esegue il comando mostrando l'output riga per riga."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="")
    return proc.wait()


def git_hash():
    try:
        return subprocess.run(["git", "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True)
        return out.stdout.strip() or "n/d"
    except OSError:
        return "n/d"


def main():
    args, extra = parse_args()
    total = args.init_size + args.budget * (args.rounds - 1)
    if total > NUM_TRAIN:
        raise SystemExit(f"Servono {total} campioni, il training set ne ha {NUM_TRAIN}.")
    cores = os.cpu_count() or 1
    if args.num_workers > cores:
        print(f"ATTENZIONE: num_workers={args.num_workers} ma la macchina ha {cores} core.")

    out_dir = Path(args.out_dir)
    if not args.dry_run:
        ensure_drive(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"CIFAR-100 | GPU: {gpu_name()} | core CPU: {cores} | num_workers: {args.num_workers}")
    print(f"init {args.init_size} + {args.budget} x {args.rounds - 1} query -> totale {total} "
          f"({100 * total / NUM_TRAIN:.1f}% di {NUM_TRAIN})")
    print("round: campioni (%):", ", ".join(
        f"{r}: {args.init_size + args.budget * r} ({100 * (args.init_size + args.budget * r) / NUM_TRAIN:.0f}%)"
        for r in range(args.rounds)))
    print(f"strategie {args.strategies} | seed {args.seeds} | cartella {out_dir}")
    if extra:
        print("argomenti extra per main.py:", extra)

    if not args.dry_run:
        with open(out_dir / "run_info.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"when": datetime.now().isoformat(timespec="seconds"), "commit": git_hash(),
                                "gpu": gpu_name(), "args": vars(args), "extra": extra}) + "\n")

    jobs = [(seed, strategy) for seed in args.seeds for strategy in args.strategies]
    failed, durations = [], []
    t_all = time.time()

    for i, (seed, strategy) in enumerate(jobs, 1):
        run_dir = out_dir / "results" / DATASET / strategy / f"seed_{seed}"
        tag = f"[{i}/{len(jobs)}] {DATASET} | {strategy} | seed {seed}"
        if is_done(run_dir, args.rounds):
            print(f"{tag}: gia' completata, salto")
            continue

        cmd = [sys.executable, args.main, "--dataset", DATASET, "--strategy", strategy, "--seed", str(seed),
               "--init_size", str(args.init_size), "--budget", str(args.budget), "--rounds", str(args.rounds),
               "--num_workers", str(args.num_workers), "--data_dir", args.data_dir,
               "--out_dir", str(out_dir), *extra]
        print(f"\n{tag}\n  $ {' '.join(cmd)}")
        if args.dry_run:
            continue

        t0 = time.time()
        if run(cmd) != 0:
            print(f"  !! run fallita: {tag}")
            failed.append(tag)
            continue
        minutes = (time.time() - t0) / 60
        durations.append(minutes)
        left = sum(1 for s, st in jobs[i:] if not is_done(out_dir / "results" / DATASET / st / f"seed_{s}", args.rounds))
        print(f"  completata in {minutes:.1f} min | media {sum(durations) / len(durations):.1f} min/run | "
              f"restano {left} run, circa {left * sum(durations) / len(durations) / 60:.1f} ore")

    print(f"\nFinito in {(time.time() - t_all) / 60:.1f} min.")
    if failed:
        print("Run fallite (rilancia lo stesso comando per riprovarle):")
        for tag in failed:
            print("  -", tag)


if __name__ == "__main__":
    main()
