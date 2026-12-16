"""Utility per gli esperimenti: riproducibilità, percorsi (locale / Drive) e salvataggio risultati."""
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

PROJECT_NAME = "Deep-Learning-project-AL"
DRIVE_ROOT = Path("/content/drive/MyDrive")


# ==========================================
# Riproducibilità
# ==========================================
def set_seed(seed: int, deterministic: bool = True):
    """Fissa i seed di random, numpy e torch (CPU e GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        # richiesto da alcune operazioni CUDA in modalità deterministica
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        # warn_only: se un'operazione non ha una versione deterministica avvisa senza bloccarsi
        torch.use_deterministic_algorithms(True, warn_only=True)


# ==========================================
# Percorsi
# ==========================================
def _mount_drive() -> Path:
    if not DRIVE_ROOT.is_dir():
        try:
            from google.colab import drive

            drive.mount("/content/drive")
        except Exception as e:
            # succede lanciando lo script con "!python": il mount va fatto da una cella
            raise RuntimeError(
                "Drive non montato. Esegui in una cella del notebook "
                "'from google.colab import drive; drive.mount(\"/content/drive\")' "
                "e rilancia lo script."
            ) from e
    return DRIVE_ROOT


def get_base_dir(base_dir=None, project: str = PROJECT_NAME) -> Path:
    """
    Cartella radice dei risultati, in ordine di priorità:
    argomento 'base_dir', variabile d'ambiente AL_BASE_DIR,
    Drive (se siamo su Colab), cartella corrente.
    """
    base_dir = base_dir or os.environ.get("AL_BASE_DIR")
    if base_dir is None:
        base_dir = _mount_drive() / project if "COLAB_RELEASE_TAG" in os.environ else "."
    path = Path(base_dir).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_run_dir(base_dir, dataset: str, strategy: str, seed: int) -> Path:
    """base_dir/results/<dataset>/<strategia>/seed_<seed>"""
    run_dir = Path(base_dir) / "results" / dataset.lower() / strategy.lower() / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


# ==========================================
# Salvataggio
# ==========================================
def _atomic_write(path: Path, write_fn, mode: str = "w"):
    """Scrive su un file temporaneo e poi rinomina: un'interruzione non corrompe il file."""
    tmp = path.with_name(path.name + ".tmp")
    text_args = {} if "b" in mode else {"encoding": "utf-8", "newline": ""}
    with open(tmp, mode, **text_args) as f:
        write_fn(f)
    os.replace(tmp, path)


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _json_default(obj):
    """Converte tipi numpy/torch e Path in tipi serializzabili."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def save_config(run_dir, config: dict):
    """Salva gli iperparametri dell'esperimento in config.json."""
    _atomic_write(
        Path(run_dir) / "config.json",
        lambda f: json.dump(config, f, indent=2, default=_json_default),
    )


def load_metrics(run_dir) -> list:
    path = Path(run_dir) / "metrics.json"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def log_metrics(run_dir, record: dict):
    """
    Aggiunge le metriche di un round a metrics.json e metrics.csv.
    'record' deve contenere la chiave 'round'; un round già presente viene sovrascritto.
    """
    run_dir = Path(run_dir)
    record = json.loads(json.dumps(record, default=_json_default))
    history = [r for r in load_metrics(run_dir) if r["round"] != record["round"]]
    history = sorted(history + [record], key=lambda r: r["round"])

    _atomic_write(run_dir / "metrics.json", lambda f: json.dump(history, f, indent=2))

    fields = list(dict.fromkeys(key for r in history for key in r))

    def write_csv(f):
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)

    _atomic_write(run_dir / "metrics.csv", write_csv)


def save_embeddings(run_dir, round_idx: int, embeddings, **arrays) -> Path:
    """
    Salva embeddings/round_XX.npz. In 'arrays' si possono passare altri vettori,
    ad esempio indices=..., labels=..., selected=...
    """
    out_dir = Path(run_dir) / "embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"round_{round_idx:02d}.npz"

    data = {"embeddings": _to_numpy(embeddings).astype(np.float32)}
    data.update({name: _to_numpy(value) for name, value in arrays.items()})

    _atomic_write(path, lambda f: np.savez_compressed(f, **data), mode="wb")
    return path