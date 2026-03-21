from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache") / "matplotlib"))

import matplotlib.pyplot as plt


METRIC_FIELDNAMES = [
    "step",
    "epoch",
    "split",
    "loss",
    "masked_token_accuracy",
    "exact_match_accuracy",
]


class CSVMetricLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=METRIC_FIELDNAMES)
        self.writer.writeheader()

    def log(
        self,
        *,
        step: int,
        epoch: int,
        split: str,
        loss: float,
        masked_token_accuracy: float,
        exact_match_accuracy: float,
    ) -> None:
        self.writer.writerow(
            {
                "step": step,
                "epoch": epoch,
                "split": split,
                "loss": loss,
                "masked_token_accuracy": masked_token_accuracy,
                "exact_match_accuracy": exact_match_accuracy,
            }
        )
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def read_metrics(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as file:
        return list(csv.DictReader(file))


def _paper_style() -> None:
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.6,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 1.15,
        }
    )


def _split_rows(rows: list[dict[str, str]], split: str) -> list[dict[str, float]]:
    split_rows = [row for row in rows if row["split"] == split]
    return [
        {
            "step": float(row["step"]),
            "epoch": float(row["epoch"]),
            "loss": float(row["loss"]),
            "masked_token_accuracy": float(row["masked_token_accuracy"]),
            "exact_match_accuracy": float(row["exact_match_accuracy"]),
        }
        for row in split_rows
    ]


def plot_metrics(csv_path: str | Path, plots_dir: str | Path) -> None:
    rows = read_metrics(csv_path)
    plots_path = Path(plots_dir)
    plots_path.mkdir(parents=True, exist_ok=True)

    _paper_style()

    palette = {
        "train": "#1f1f1f",
        "val": "#7a5ea6",
    }
    test_color = "#2b8c88"

    split_data = {split: _split_rows(rows, split) for split in ["train", "val", "test"]}

    fig_loss, ax_loss = plt.subplots(figsize=(7.5, 4.2))
    for split, color in palette.items():
        data = split_data[split]
        if not data:
            continue
        ax_loss.plot(
            [row["step"] for row in data],
            [row["loss"] for row in data],
            color=color,
            label=split,
        )
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend()
    fig_loss.tight_layout()
    fig_loss.savefig(plots_path / "loss_vs_step.png", bbox_inches="tight")
    plt.close(fig_loss)

    fig_acc, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    metric_specs = [
        ("masked_token_accuracy", "Masked Token Accuracy"),
        ("exact_match_accuracy", "Exact Match Accuracy"),
    ]
    test_data = split_data["test"]
    test_row = test_data[-1] if test_data else None
    for ax, (metric_name, title) in zip(axes, metric_specs, strict=True):
        for split, color in palette.items():
            data = split_data[split]
            if not data:
                continue
            ax.plot(
                [row["step"] for row in data],
                [row[metric_name] for row in data],
                color=color,
                label=split,
            )
        if test_row is not None:
            ax.axhline(
                y=test_row[metric_name],
                color=test_color,
                linewidth=1.0,
                linestyle="-",
                label="test" if metric_name == "exact_match_accuracy" else None,
            )
        ax.set_title(title, pad=8)
        ax.set_xlabel("Step")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0.0, 1.02)

    axes[1].legend()
    fig_acc.tight_layout()
    fig_acc.savefig(plots_path / "accuracy_vs_step.png", bbox_inches="tight")
    plt.close(fig_acc)
