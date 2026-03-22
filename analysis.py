import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache") / "matplotlib"))

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch

from main import CharTokenizer, make_example
from models import TinyTransformer, TransfomerConfig

CHECKPOINT_PATH = Path("checkpoints/model.pt")
PLOTS_DIR = Path("plots")
ROLLOUT_OUTPUT_PATH = PLOTS_DIR / "attention_rollout.png"
HEAD_ROLLOUT_OUTPUT_PATH = PLOTS_DIR / "attention_rollout_heads.png"
CASES = [
    ("no_carry", 12, 13),
    ("carry", 19, 18),
]


def _normal_example(a: int, b: int) -> str:
    return f"{a}+{b}={a + b}"


def _reverse_number_chunk(text: str) -> str:
    reversed_text = text[::-1]
    if reversed_text.isdigit():
        return str(int(reversed_text))
    return reversed_text


def _predicted_answer_to_normal(a: int, b: int, pred_answer_reversed: str) -> str:
    c = _reverse_number_chunk(pred_answer_reversed)
    return f"{a}+{b}={c}"


def _token_group_colors(text: str) -> list[str]:
    eq_idx = text.index("=")
    plus_idx = text.index("+")
    colors: list[str] = []
    for idx, _ in enumerate(text):
        if idx < plus_idx:
            colors.append("#7fbf7b")
        elif idx == plus_idx:
            colors.append("#cfcfcf")
        elif idx < eq_idx:
            colors.append("#80b1d3")
        elif idx == eq_idx:
            colors.append("#cfcfcf")
        else:
            colors.append("#f28e2b")
    return colors


def _setup_style() -> None:
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8a8175",
            "axes.linewidth": 0.6,
            "font.size": 10,
            "xtick.color": "#555555",
            "ytick.color": "#555555",
        }
    )


def load_model(checkpoint_path: Path) -> tuple[TinyTransformer, CharTokenizer, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = TransfomerConfig(**checkpoint["config"])
    tokenizer = CharTokenizer(chars=checkpoint["tokenizer_chars"])
    model = TinyTransformer(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    digits = int(checkpoint.get("digits", 2))
    return model, tokenizer, digits


@torch.no_grad()
def generate_answer_reversed(
    model: TinyTransformer,
    tokenizer: CharTokenizer,
    prompt_text: str,
    answer_len: int,
) -> tuple[str, list[dict[str, object]]]:
    current_text = prompt_text
    generation_steps: list[dict[str, object]] = []

    for _ in range(answer_len):
        x = torch.tensor([tokenizer.encode(current_text)], dtype=torch.long)
        logits, attention_maps = model(x, return_attention=True)
        next_id = int(logits[0, -1].argmax().item())
        next_char = tokenizer.decode([next_id])[0]
        generation_steps.append(
            {
                "context_text": current_text,
                "attention_maps": [layer.squeeze(0).cpu() for layer in attention_maps],
                "next_char": next_char,
            }
        )
        current_text += next_char

    return current_text[len(prompt_text) :], generation_steps


@torch.no_grad()
def run_example(
    model: TinyTransformer,
    tokenizer: CharTokenizer,
    a: int,
    b: int,
    digits: int,
) -> dict[str, object]:
    example = make_example(a, b, digits)
    prompt_text = example[: example.index("=") + 1]
    target_answer_reversed = example[example.index("=") + 1 :]
    pred_answer_reversed, generation_steps = generate_answer_reversed(
        model,
        tokenizer,
        prompt_text,
        len(target_answer_reversed),
    )
    return {
        "example": _normal_example(a, b),
        "prompt_text": prompt_text,
        "target_answer_reversed": target_answer_reversed,
        "pred_answer_reversed": pred_answer_reversed,
        "predicted_normal": _predicted_answer_to_normal(a, b, pred_answer_reversed),
        "generation_steps": generation_steps,
    }


def _layer_causal_attention(
    step: dict[str, object], layer_idx: int
) -> list[float]:
    attention_maps = step["attention_maps"]
    assert isinstance(attention_maps, list)
    layer_map = attention_maps[layer_idx]
    assert isinstance(layer_map, torch.Tensor)
    weights = layer_map[:, -1, :].mean(dim=0)
    return weights.tolist()


def _layer_head_causal_attention(
    step: dict[str, object], layer_idx: int, head_idx: int
) -> list[float]:
    attention_maps = step["attention_maps"]
    assert isinstance(attention_maps, list)
    layer_map = attention_maps[layer_idx]
    assert isinstance(layer_map, torch.Tensor)
    weights = layer_map[head_idx, -1, :]
    return weights.tolist()


def plot_attention_rollouts(results: list[tuple[str, dict[str, object]]], output_path: Path) -> None:
    _setup_style()

    assert results, "results must not be empty"
    first_generation_steps = results[0][1]["generation_steps"]
    assert isinstance(first_generation_steps, list)
    first_step = first_generation_steps[0]
    attention_maps = first_step["attention_maps"]
    assert isinstance(attention_maps, list)
    n_layers = len(attention_maps)
    n_steps = 3
    n_rows = n_layers
    n_cols = len(results)
    prompt_len = len(results[0][1]["prompt_text"])
    max_prefix_len = n_steps - 1
    total_width = prompt_len + max_prefix_len
    cmap = LinearSegmentedColormap.from_list(
        "paper_sand",
        ["#f7f2e8", "#dfccb2", "#b78b67", "#6a4a35"],
    ).copy()
    cmap.set_bad("white")

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5.2 * n_cols, 2.5 * n_rows + 0.8),
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    fig.suptitle("Attention Rollout", y=0.985, fontsize=15, color="#222222")

    color_mappable = None
    for case_idx, (label, result) in enumerate(results):
        prompt_text = result["prompt_text"]
        generation_steps = result["generation_steps"]
        pred_answer_reversed = result["pred_answer_reversed"]
        assert isinstance(prompt_text, str)
        assert isinstance(generation_steps, list)
        assert isinstance(pred_answer_reversed, str)

        prompt_colors = _token_group_colors(prompt_text)
        case_title = label.replace("_", " ")
        prefix_labels = list(pred_answer_reversed[:-1])
        xlabels = list(prompt_text) + prefix_labels
        for layer_idx in range(n_layers):
            ax = axes[layer_idx][case_idx]
            heatmap = torch.full((n_steps, total_width), float("nan"), dtype=torch.float32)
            row_labels: list[str] = []

            for step_idx in range(n_steps):
                if step_idx < len(generation_steps):
                    step = generation_steps[step_idx]
                    next_char = step["next_char"]
                    context_text = step["context_text"]
                    assert isinstance(next_char, str)
                    assert isinstance(context_text, str)
                    weights = _layer_causal_attention(step, layer_idx)
                    context_len = len(context_text)
                    heatmap[step_idx, :context_len] = torch.tensor(weights, dtype=torch.float32)
                    row_labels.append(f"{step_idx + 1}:{next_char}")
                else:
                    row_labels.append(f"{step_idx + 1}:-")

            image = ax.imshow(
                heatmap.numpy(),
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                aspect="auto",
                interpolation="nearest",
            )
            color_mappable = image
            ax.set_xticks(list(range(total_width)))
            ax.set_xticklabels(xlabels, fontsize=12)
            ax.set_yticks(list(range(n_steps)))
            ax.set_yticklabels(row_labels, fontsize=10)
            ax.tick_params(axis="x", length=0, pad=4)
            ax.tick_params(axis="y", length=0, pad=6, colors="#666666")
            ax.axvline(prompt_len - 0.5, color="#b8aea1", linewidth=0.8)

            for tick, color in zip(ax.get_xticklabels()[:prompt_len], prompt_colors, strict=True):
                tick.set_color(color)
            for tick in ax.get_xticklabels()[prompt_len:]:
                tick.set_color("#c47c45")

            for row in range(n_steps):
                for col in range(total_width):
                    if torch.isnan(heatmap[row, col]):
                        continue
                    value = float(heatmap[row, col].item())
                    ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=7, color="#111111")

            if layer_idx == 0:
                ax.set_title(case_title, fontsize=12, color="#2a2a2a", pad=16)

            if case_idx == 0:
                ax.set_ylabel(f"layer {layer_idx}", fontsize=11, color="#2a2a2a")
            else:
                ax.set_ylabel("")

    if color_mappable is not None:
        colorbar = fig.colorbar(color_mappable, ax=axes, shrink=0.88, fraction=0.028, pad=0.035)
        colorbar.ax.tick_params(labelsize=9, colors="#555555")
        colorbar.outline.set_linewidth(0.6)

    fig.subplots_adjust(top=0.83, bottom=0.12, left=0.08, right=0.83, wspace=0.18, hspace=0.42)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_attention_head_rollouts(results: list[tuple[str, dict[str, object]]], output_path: Path) -> None:
    _setup_style()

    assert results, "results must not be empty"
    first_generation_steps = results[0][1]["generation_steps"]
    assert isinstance(first_generation_steps, list)
    first_step = first_generation_steps[0]
    attention_maps = first_step["attention_maps"]
    assert isinstance(attention_maps, list)
    n_layers = len(attention_maps)
    first_layer_map = attention_maps[0]
    assert isinstance(first_layer_map, torch.Tensor)
    n_heads = int(first_layer_map.shape[0])
    n_steps = 3
    n_rows = n_layers
    n_cols = len(results) * n_heads
    prompt_len = len(results[0][1]["prompt_text"])
    max_prefix_len = n_steps - 1
    total_width = prompt_len + max_prefix_len
    cmap = LinearSegmentedColormap.from_list(
        "paper_sand",
        ["#f7f2e8", "#dfccb2", "#b78b67", "#6a4a35"],
    ).copy()
    cmap.set_bad("white")

    fig, axes = plt.subplots(
        n_rows * len(results),
        n_heads,
        figsize=(4.0 * n_heads, 2.3 * n_rows * len(results) + 0.8),
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    fig.suptitle("Attention Rollout By Head", y=0.985, fontsize=15, color="#222222")

    color_mappable = None
    for case_idx, (label, result) in enumerate(results):
        prompt_text = result["prompt_text"]
        generation_steps = result["generation_steps"]
        pred_answer_reversed = result["pred_answer_reversed"]
        assert isinstance(prompt_text, str)
        assert isinstance(generation_steps, list)
        assert isinstance(pred_answer_reversed, str)

        prompt_colors = _token_group_colors(prompt_text)
        case_title = label.replace("_", " ")
        prefix_labels = list(pred_answer_reversed[:-1])
        xlabels = list(prompt_text) + prefix_labels

        for layer_idx in range(n_layers):
            for head_idx in range(n_heads):
                plot_row_idx = layer_idx * len(results) + case_idx
                ax = axes[plot_row_idx][head_idx]
                heatmap = torch.full((n_steps, total_width), float("nan"), dtype=torch.float32)
                row_labels: list[str] = []

                for step_idx in range(n_steps):
                    if step_idx < len(generation_steps):
                        step = generation_steps[step_idx]
                        next_char = step["next_char"]
                        context_text = step["context_text"]
                        assert isinstance(next_char, str)
                        assert isinstance(context_text, str)
                        weights = _layer_head_causal_attention(step, layer_idx, head_idx)
                        context_len = len(context_text)
                        heatmap[step_idx, :context_len] = torch.tensor(weights, dtype=torch.float32)
                        row_labels.append(f"{step_idx + 1}:{next_char}")
                    else:
                        row_labels.append(f"{step_idx + 1}:-")

                image = ax.imshow(
                    heatmap.numpy(),
                    cmap=cmap,
                    vmin=0.0,
                    vmax=1.0,
                    aspect="auto",
                    interpolation="nearest",
                )
                color_mappable = image
                ax.set_xticks(list(range(total_width)))
                ax.set_xticklabels(xlabels, fontsize=12)
                ax.set_yticks(list(range(n_steps)))
                ax.set_yticklabels(row_labels, fontsize=10)
                ax.tick_params(axis="x", length=0, pad=4)
                ax.tick_params(axis="y", length=0, pad=6, colors="#666666")
                ax.axvline(prompt_len - 0.5, color="#b8aea1", linewidth=0.8)

                for tick, color in zip(ax.get_xticklabels()[:prompt_len], prompt_colors, strict=True):
                    tick.set_color(color)
                for tick in ax.get_xticklabels()[prompt_len:]:
                    tick.set_color("#c47c45")

                for row in range(n_steps):
                    for col in range(total_width):
                        if torch.isnan(heatmap[row, col]):
                            continue
                        value = float(heatmap[row, col].item())
                        ax.text(
                            col,
                            row,
                            f"{value:.2f}",
                            ha="center",
                            va="center",
                            fontsize=7,
                            color="#111111",
                        )

                if plot_row_idx == 0:
                    ax.set_title(f"head {head_idx}", fontsize=11, color="#2a2a2a", pad=16)

                if head_idx == 0:
                    ax.set_ylabel(
                        f"layer {layer_idx}\n{case_title}",
                        fontsize=11,
                        color="#2a2a2a",
                    )
                else:
                    ax.set_ylabel("")

    if color_mappable is not None:
        colorbar = fig.colorbar(color_mappable, ax=axes, shrink=0.88, fraction=0.022, pad=0.035)
        colorbar.ax.tick_params(labelsize=9, colors="#555555")
        colorbar.outline.set_linewidth(0.6)

    fig.subplots_adjust(top=0.82, bottom=0.12, left=0.14, right=0.84, wspace=0.2, hspace=0.5)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--digits", type=int, default=None)
    args = parser.parse_args()

    model, tokenizer, checkpoint_digits = load_model(CHECKPOINT_PATH)
    digits = checkpoint_digits if args.digits is None else args.digits

    results: list[tuple[str, dict[str, object]]] = []
    for label, a, b in CASES:
        result = run_example(model, tokenizer, a, b, digits)
        results.append((label, result))

        print(f"case: {label}")
        print(f"example: {result['example']}")
        print(f"model input: {result['prompt_text']}")
        print(f"target answer chars (reversed): {result['target_answer_reversed']}")
        print(f"predicted next chars: {result['pred_answer_reversed']}")
        print(f"predicted normal: {result['predicted_normal']}")

    plot_attention_rollouts(results, ROLLOUT_OUTPUT_PATH)
    print(f"saved attention rollout to {ROLLOUT_OUTPUT_PATH}")
    plot_attention_head_rollouts(results, HEAD_ROLLOUT_OUTPUT_PATH)
    print(f"saved head attention rollout to {HEAD_ROLLOUT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
