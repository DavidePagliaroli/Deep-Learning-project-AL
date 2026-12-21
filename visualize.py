"""
Curve, tabelle e proiezioni 2D a partire dai risultati salvati con utils.py:

    <base>/results/<dataset>/<strategia>/seed_<n>/
        config.json, metrics.json          (chiavi: round, num_labeled, test_acc)
        embeddings/round_XX.npz            (embeddings, labels, labeled, selected)

Output in <base>/figures/<dataset>/

Esempi:
    python visualize.py                                  # curve e tabelle di tutti i dataset
    python visualize.py --method tsne --seed 42          # anche il t-SNE (round 0)
    python visualize.py --method umap --seed 42 --round 2
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # salva su file senza bisogno di uno schermo
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import get_base_dir, load_metrics

# Ordine, nomi e colori fissi, così tutte le figure della relazione sono coerenti
STYLES = {
    "random": ("Random", "tab:gray"),
    "entropy": ("Max-Entropy", "tab:orange"),
    "bald": ("BALD", "tab:green"),
    "coreset": ("Core-Set", "tab:red"),
}

# Usati solo se 'num_train' non è presente in config.json
NUM_TRAIN = {
    "mnist": 60000, "fashionmnist": 60000,
    "cifar10": 50000, "cifar100": 50000, "svhn": 73257,
    "bloodmnist": 11959, "pathmnist": 89996,
}


def style(strategy):
    return STYLES.get(strategy, (strategy, None))


def ordered(strategies):
    known = [s for s in STYLES if s in strategies]
    return known + sorted(set(strategies) - set(known))


# ==========================================
# Lettura dei risultati
# ==========================================
def _num_train(run_dir: Path, dataset: str) -> int:
    config_path = run_dir / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if "num_train" in config:
            return int(config["num_train"])
    if dataset not in NUM_TRAIN:
        raise ValueError(f"Aggiungi 'num_train' a config.json per il dataset '{dataset}'")
    return NUM_TRAIN[dataset]


def load_results(results_dir: Path, dataset: str) -> pd.DataFrame:
    """Una riga per ogni (strategia, seed, round)."""
    rows = []
    for run_dir in sorted((results_dir / dataset).glob("*/seed_*")):
        n = _num_train(run_dir, dataset)
        for r in load_metrics(run_dir):
            rows.append({
                "strategy": run_dir.parent.name,
                "seed": int(run_dir.name.split("_")[1]),
                "num_labeled": r["num_labeled"],
                "pct": round(100 * r["num_labeled"] / n, 1),
                "acc": r["test_acc"],
            })
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Media, deviazione standard campionaria e numero di seed per (strategia, budget)."""
    stats = df.groupby(["strategy", "pct"])["acc"].agg(["mean", "std", "count"]).reset_index()
    if stats["count"].nunique() > 1:
        print("  ATTENZIONE: non tutti i punti hanno lo stesso numero di seed (run incomplete?)")
        print(stats[["strategy", "pct", "count"]].to_string(index=False))
    return stats


# ==========================================
# Curve e tabelle
# ==========================================
def plot_curves(stats: pd.DataFrame, dataset: str, out_dir: Path):
    fig, ax = plt.subplots(figsize=(7, 5))
    for strategy in ordered(stats["strategy"].unique()):
        s = stats[stats["strategy"] == strategy].sort_values("pct")
        label, color = style(strategy)
        line, = ax.plot(s["pct"], s["mean"], marker="o", linewidth=2, label=label, color=color)
        std = s["std"].fillna(0)  # con un solo seed la std non è definita
        ax.fill_between(s["pct"], s["mean"] - std, s["mean"] + std,
                        color=line.get_color(), alpha=0.2, linewidth=0)
    ax.set_xlabel("Dati etichettati (%)")
    ax.set_ylabel("Test accuracy")
    ax.set_title(dataset)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):  # il PDF è vettoriale, adatto alla relazione
        fig.savefig(out_dir / f"curve_accuratezza.{ext}", dpi=200)
    plt.close(fig)


def make_table(stats: pd.DataFrame, out_dir: Path):
    """Righe = strategie, colonne = budget, celle = media ± std. Salva CSV, Markdown e LaTeX."""
    budgets = sorted(stats["pct"].unique())
    header = ["Strategia"] + [f"{p:g}%" for p in budgets]
    rows = []
    for strategy in ordered(stats["strategy"].unique()):
        s = stats[stats["strategy"] == strategy].set_index("pct")
        row = [style(strategy)[0]]
        for p in budgets:
            if p not in s.index:
                row.append("-")
                continue
            mean, std = s.loc[p, "mean"], s.loc[p, "std"]
            row.append(f"{mean:.2f}" if pd.isna(std) else f"{mean:.2f} ± {std:.2f}")
        rows.append(row)

    pd.DataFrame(rows, columns=header).to_csv(out_dir / "tabella.csv", index=False)

    markdown = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    markdown += ["| " + " | ".join(row) + " |" for row in rows]
    (out_dir / "tabella.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")

    def tex(cells):
        return " & ".join(cells).replace("%", r"\%").replace("±", r"$\pm$") + r" \\"

    latex = [r"\begin{tabular}{l" + "c" * len(budgets) + "}", r"\hline", tex(header), r"\hline"]
    latex += [tex(row) for row in rows] + [r"\hline", r"\end{tabular}"]
    (out_dir / "tabella.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")

    print("\n".join(markdown))


# ==========================================
# t-SNE / UMAP
# ==========================================
def project_2d(x: np.ndarray, method: str, random_state: int = 0) -> np.ndarray:
    if method == "tsne":
        from sklearn.manifold import TSNE

        return TSNE(n_components=2, perplexity=30, init="pca",
                    random_state=random_state).fit_transform(x)
    try:
        import umap
    except ImportError as e:
        raise ImportError("Per UMAP installa il pacchetto: pip install umap-learn") from e
    return umap.UMAP(n_components=2, random_state=random_state).fit_transform(x)


def plot_embeddings(results_dir: Path, dataset: str, out_dir: Path, method: str,
                    seed: int, round_idx: int, max_points: int):
    """
    Un pannello per strategia: pool etichettato (blu), punti selezionati (verde), resto (rosso).

    Al round 0, con lo stesso seed e lo stesso pool iniziale, si usa un'unica proiezione
    (dagli embedding della prima strategia) così i pannelli sono confrontabili punto a punto.
    Nei round successivi ogni modello è diverso e ha la propria proiezione.
    """
    files = {}
    for strategy_dir in (results_dir / dataset).iterdir():
        path = strategy_dir / f"seed_{seed}" / "embeddings" / f"round_{round_idx:02d}.npz"
        if path.exists():
            files[strategy_dir.name] = path
    if not files:
        print(f"  Nessun embedding per seed {seed}, round {round_idx}")
        return

    strategies = ordered(files)
    data = {s: dict(np.load(files[s])) for s in strategies}
    first = data[strategies[0]]

    n = len(first["embeddings"])
    # campione uniforme (identico per tutti): mantiene le proporzioni tra i tre gruppi
    sample = np.sort(np.random.default_rng(0).choice(n, size=min(max_points, n), replace=False))

    shared = round_idx == 0 and all(
        len(d["embeddings"]) == n
        and np.array_equal(np.sort(d["labeled"]), np.sort(first["labeled"]))
        for d in data.values()
    )
    shared_xy = project_2d(first["embeddings"][sample], method) if shared else None

    projections = {}
    fig, axes = plt.subplots(1, len(strategies), figsize=(5 * len(strategies), 5), squeeze=False)
    for ax, strategy in zip(axes[0], strategies):
        d = data[strategy]
        xy = shared_xy if shared else project_2d(d["embeddings"][sample], method)
        projections[strategy] = xy

        labeled = np.isin(sample, d["labeled"].astype(int))
        selected = np.isin(sample, d["selected"].astype(int))
        rest = ~(labeled | selected)
        for mask, color, name, size in [
            (rest, "tab:red", "Non etichettati", 2),
            (labeled, "tab:blue", "Già etichettati", 4),
            (selected, "tab:green", "Selezionati", 6),
        ]:
            ax.scatter(xy[mask, 0], xy[mask, 1], s=size, c=color, label=name, alpha=0.6, linewidths=0)
        ax.set_title(style(strategy)[0])
        ax.set_xticks([])
        ax.set_yticks([])

    axes[0, 0].legend(markerscale=3, loc="best")
    note = "proiezione condivisa" if shared else "proiezioni indipendenti"
    fig.suptitle(f"{dataset} - {method.upper()}, round {round_idx}, seed {seed} ({note})")
    fig.tight_layout()
    fig.savefig(out_dir / f"{method}_seed{seed}_round{round_idx:02d}.png", dpi=200)
    plt.close(fig)

    # Stessa mappa colorata per classe (1 pannello se condivisa, 1 per strategia altrimenti)
    if "labels" in first:
        to_plot = [strategies[0]] if shared else strategies
        fig, axes = plt.subplots(
            1, len(to_plot),
            figsize=(5 * len(to_plot) + 1, 5),
            squeeze=False,
            constrained_layout=True,
        )
        for ax, strategy in zip(axes[0], to_plot):
            d = data[strategy]
            xy = projections[strategy]
            labels = d["labels"].astype(int).ravel()[sample]
            num_classes = int(labels.max()) + 1
            sc = ax.scatter(
                xy[:, 0], xy[:, 1], s=2, c=labels, linewidths=0,
                cmap="tab10" if num_classes <= 10 else "turbo",
                vmin=-0.5, vmax=9.5 if num_classes <= 10 else num_classes - 0.5,
            )
            ax.set_title("Proiezione condivisa" if shared else style(strategy)[0])
            ax.set_xticks([])
            ax.set_yticks([])

        fig.colorbar(sc, ax=axes[0].tolist(), label="Classe", fraction=0.02, pad=0.02)
        fig.suptitle(f"{dataset} - Classi ({method.upper()}), round {round_idx}, seed {seed}")
        fig.savefig(out_dir / f"{method}_classi_seed{seed}_round{round_idx:02d}.png", dpi=200)
        plt.close(fig)


# ==========================================
# Main
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Grafici e tabelle degli esperimenti di Active Learning")
    parser.add_argument("--base-dir", help="cartella che contiene 'results' (default: come utils.py)")
    parser.add_argument("--datasets", nargs="*", help="default: tutti quelli trovati")
    parser.add_argument("--method", choices=["tsne", "umap"], help="genera anche la proiezione 2D")
    parser.add_argument("--seed", type=int, default=42, help="seed per la proiezione 2D")
    parser.add_argument("--round", type=int, default=0, help="round per la proiezione 2D")
    parser.add_argument("--max-points", type=int, default=10000, help="punti usati nella proiezione")
    args = parser.parse_args()

    base_dir = get_base_dir(args.base_dir)
    results_dir = base_dir / "results"
    if not results_dir.is_dir():
        raise SystemExit(f"Nessuna cartella 'results' in {base_dir.resolve()}")

    datasets = args.datasets or sorted(p.name for p in results_dir.iterdir() if p.is_dir())
    for dataset in datasets:
        print(f"\n=== {dataset} ===")
        df = load_results(results_dir, dataset)
        if df.empty:
            print("  Nessuna metrica trovata")
            continue
        out_dir = base_dir / "figures" / dataset
        out_dir.mkdir(parents=True, exist_ok=True)

        stats = aggregate(df)
        plot_curves(stats, dataset, out_dir)
        make_table(stats, out_dir)
        if args.method:
            plot_embeddings(results_dir, dataset, out_dir, args.method,
                            args.seed, args.round, args.max_points)
        print(f"File salvati in {out_dir}")


if __name__ == "__main__":
    main()