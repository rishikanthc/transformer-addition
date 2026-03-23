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
FINAL_ATTENTION_OUTPUT_PATH = PLOTS_DIR / "attention_rollout.png"
FINAL_HEAD_ATTENTION_OUTPUT_PATH = PLOTS_DIR / "attention_rollout_heads.png"
POSITION_SIMILARITY_OUTPUT_PATH = PLOTS_DIR / "position_similarity.png"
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


def _resolve_cases(
    no_carry_a: int | None,
    no_carry_b: int | None,
    carry_a: int | None,
    carry_b: int | None,
) -> list[tuple[str, int, int]]:
    resolved_cases: list[tuple[str, int, int]] = []
    for label, default_a, default_b in CASES:
        if label == "no_carry":
            a = default_a if no_carry_a is None else no_carry_a
            b = default_b if no_carry_b is None else no_carry_b
        else:
            a = default_a if carry_a is None else carry_a
            b = default_b if carry_b is None else carry_b
        resolved_cases.append((label, a, b))
    return resolved_cases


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


def _annotate_attention_heatmap(ax: plt.Axes, heatmap: torch.Tensor, context_len: int) -> None:
    for row_idx in range(context_len):
        for col_idx in range(context_len):
            if col_idx > row_idx:
                continue
            value = float(heatmap[row_idx, col_idx].item())
            if value <= 0.0:
                continue
            text_color = "white" if value >= 0.55 else "#111111"
            ax.text(
                col_idx,
                row_idx,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=text_color,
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
) -> tuple[str, list[torch.Tensor], str]:
    current_text = prompt_text
    final_attention_maps: list[torch.Tensor] | None = None
    final_context_text = current_text

    for _ in range(answer_len):
        x = torch.tensor([tokenizer.encode(current_text)], dtype=torch.long)
        logits, attention_maps = model(x, return_attention=True)
        next_id = int(logits[0, -1].argmax().item())
        next_char = tokenizer.decode([next_id])[0]
        final_attention_maps = [layer.squeeze(0).cpu() for layer in attention_maps]
        final_context_text = current_text
        current_text += next_char

    assert final_attention_maps is not None
    return (
        current_text[len(prompt_text) :],
        final_attention_maps,
        final_context_text,
    )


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
    pred_answer_reversed, final_attention_maps, final_text = generate_answer_reversed(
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
        "final_text": final_text,
        "final_attention_maps": final_attention_maps,
    }


def _layer_attention_matrix(attention_maps: list[torch.Tensor], layer_idx: int) -> torch.Tensor:
    assert isinstance(attention_maps, list)
    layer_map = attention_maps[layer_idx]
    assert isinstance(layer_map, torch.Tensor)
    return layer_map.mean(dim=0)


def _layer_head_attention_matrix(
    attention_maps: list[torch.Tensor], layer_idx: int, head_idx: int
) -> torch.Tensor:
    assert isinstance(attention_maps, list)
    layer_map = attention_maps[layer_idx]
    assert isinstance(layer_map, torch.Tensor)
    return layer_map[head_idx]


def plot_position_similarity(model: TinyTransformer, output_path: Path) -> None:
    _setup_style()

    pos_embed = model.pos_embed.weight.detach().cpu()
    normalized = pos_embed / pos_embed.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cosine_similarity = normalized @ normalized.T
    t = int(pos_embed.shape[0])

    fig, ax = plt.subplots(1, 1, figsize=(5.8, 4.8))
    fig.patch.set_facecolor("white")
    fig.suptitle("Positional Embedding Similarity", y=0.97, fontsize=13, color="#222222")

    image = ax.imshow(
        cosine_similarity.numpy(),
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        aspect="equal",
        interpolation="nearest",
    )
    tick_positions = list(range(t))
    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels([str(idx) for idx in tick_positions], fontsize=9)
    ax.set_yticklabels([str(idx) for idx in tick_positions], fontsize=9)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlabel("Keys / Positions", fontsize=9, color="#2a2a2a", labelpad=8)
    ax.set_ylabel("Queries / Positions", fontsize=9, color="#2a2a2a")
    for row_idx in range(t):
        for col_idx in range(t):
            value = float(cosine_similarity[row_idx, col_idx].item())
            ax.text(
                col_idx,
                row_idx,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="#111111",
            )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.ax.tick_params(labelsize=9, colors="#555555")
    colorbar.outline.set_linewidth(0.6)

    fig.subplots_adjust(top=0.86, bottom=0.08, left=0.12, right=0.92)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_attention_rollouts(results: list[tuple[str, dict[str, object]]], output_path: Path) -> None:
    _setup_style()

    assert results, "results must not be empty"
    attention_maps = results[0][1]["final_attention_maps"]
    assert isinstance(attention_maps, list)
    n_layers = len(attention_maps)
    n_rows = n_layers
    n_cols = len(results)
    cmap = LinearSegmentedColormap.from_list(
        "paper_sand",
        ["#f7f2e8", "#dfccb2", "#b78b67", "#6a4a35"],
    ).copy()
    cmap.set_bad("white")

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5.2 * n_cols, 4.8 * n_rows + 0.8),
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    fig.suptitle("Final Attention Map", y=0.985, fontsize=15, color="#222222")

    color_mappable = None
    for case_idx, (label, result) in enumerate(results):
        final_text = result["final_text"]
        final_attention_maps = result["final_attention_maps"]
        prompt_text = result["prompt_text"]
        assert isinstance(final_text, str)
        assert isinstance(final_attention_maps, list)
        assert isinstance(prompt_text, str)

        prompt_colors = _token_group_colors(final_text)
        case_title = label.replace("_", " ")
        token_labels = list(final_text)
        prompt_len = len(prompt_text)
        context_len = len(final_text)
        for layer_idx in range(n_layers):
            ax = axes[layer_idx][case_idx]
            heatmap = torch.full((context_len, context_len), float("nan"), dtype=torch.float32)
            attention_matrix = _layer_attention_matrix(final_attention_maps, layer_idx)
            heatmap[:, :] = attention_matrix[:context_len, :context_len]

            image = ax.imshow(
                heatmap.numpy(),
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                aspect="equal",
                interpolation="nearest",
            )
            color_mappable = image
            visible_positions = list(range(context_len))
            ax.set_xticks(visible_positions)
            ax.set_yticks(visible_positions)
            ax.set_xticklabels(token_labels[:context_len], fontsize=11)
            ax.set_yticklabels(token_labels[:context_len], fontsize=11)
            ax.tick_params(axis="x", length=0, pad=3)
            ax.tick_params(axis="y", length=0, pad=3, colors="#666666")
            ax.xaxis.set_label_position("top")
            ax.xaxis.tick_top()

            if context_len > prompt_len:
                ax.axvline(prompt_len - 0.5, color="#b8aea1", linewidth=0.8)
                ax.axhline(prompt_len - 0.5, color="#b8aea1", linewidth=0.8)

            for tick, color in zip(
                ax.get_xticklabels()[: min(prompt_len, context_len)],
                prompt_colors[: min(prompt_len, context_len)],
                strict=True,
            ):
                tick.set_color(color)
            for tick in ax.get_xticklabels()[prompt_len:]:
                tick.set_color("#c47c45")
            for tick, color in zip(
                ax.get_yticklabels()[: min(prompt_len, context_len)],
                prompt_colors[: min(prompt_len, context_len)],
                strict=True,
            ):
                tick.set_color(color)
            for tick in ax.get_yticklabels()[prompt_len:]:
                tick.set_color("#c47c45")

            _annotate_attention_heatmap(ax, heatmap, context_len)

            if layer_idx == 0:
                ax.set_title(case_title, fontsize=12, color="#2a2a2a", pad=12)
            ax.set_xlabel("Keys", fontsize=10, color="#2a2a2a", labelpad=6)
            if case_idx == 0:
                ax.set_ylabel(f"Queries\nlayer {layer_idx}", fontsize=10, color="#2a2a2a")
            else:
                ax.set_ylabel("Queries", fontsize=10, color="#2a2a2a")

    if color_mappable is not None:
        colorbar = fig.colorbar(color_mappable, ax=axes, shrink=0.88, fraction=0.028, pad=0.035)
        colorbar.ax.tick_params(labelsize=9, colors="#555555")
        colorbar.outline.set_linewidth(0.6)

    fig.subplots_adjust(top=0.92, bottom=0.08, left=0.14, right=0.87, wspace=0.22, hspace=0.28)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_attention_head_rollouts(results: list[tuple[str, dict[str, object]]], output_path: Path) -> None:
    _setup_style()

    assert results, "results must not be empty"
    attention_maps = results[0][1]["final_attention_maps"]
    assert isinstance(attention_maps, list)
    n_layers = len(attention_maps)
    first_layer_map = attention_maps[0]
    assert isinstance(first_layer_map, torch.Tensor)
    n_heads = int(first_layer_map.shape[0])
    n_cols = n_layers * n_heads
    cmap = LinearSegmentedColormap.from_list(
        "paper_sand",
        ["#f7f2e8", "#dfccb2", "#b78b67", "#6a4a35"],
    ).copy()
    cmap.set_bad("white")

    fig, axes = plt.subplots(
        len(results),
        n_cols,
        figsize=(4.4 * n_cols, 4.8 * len(results) + 0.8),
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    fig.suptitle("Final Attention Map By Head", y=0.985, fontsize=15, color="#222222")

    color_mappable = None
    for case_idx, (label, result) in enumerate(results):
        final_text = result["final_text"]
        final_attention_maps = result["final_attention_maps"]
        prompt_text = result["prompt_text"]
        assert isinstance(final_text, str)
        assert isinstance(final_attention_maps, list)
        assert isinstance(prompt_text, str)

        prompt_colors = _token_group_colors(final_text)
        case_title = label.replace("_", " ")
        token_labels = list(final_text)
        prompt_len = len(prompt_text)
        context_len = len(final_text)

        for layer_idx in range(n_layers):
            for head_idx in range(n_heads):
                col_idx = layer_idx * n_heads + head_idx
                ax = axes[case_idx][col_idx]
                heatmap = torch.full((context_len, context_len), float("nan"), dtype=torch.float32)
                attention_matrix = _layer_head_attention_matrix(final_attention_maps, layer_idx, head_idx)
                heatmap[:, :] = attention_matrix[:context_len, :context_len]

                image = ax.imshow(
                    heatmap.numpy(),
                    cmap=cmap,
                    vmin=0.0,
                    vmax=1.0,
                    aspect="equal",
                    interpolation="nearest",
                )
                color_mappable = image
                visible_positions = list(range(context_len))
                ax.set_xticks(visible_positions)
                ax.set_yticks(visible_positions)
                ax.set_xticklabels(token_labels[:context_len], fontsize=11)
                ax.set_yticklabels(token_labels[:context_len], fontsize=11)
                ax.tick_params(axis="x", length=0, pad=3)
                ax.tick_params(axis="y", length=0, pad=3, colors="#666666")
                ax.xaxis.set_label_position("top")
                ax.xaxis.tick_top()

                if context_len > prompt_len:
                    ax.axvline(prompt_len - 0.5, color="#b8aea1", linewidth=0.8)
                    ax.axhline(prompt_len - 0.5, color="#b8aea1", linewidth=0.8)

                for tick, color in zip(
                    ax.get_xticklabels()[: min(prompt_len, context_len)],
                    prompt_colors[: min(prompt_len, context_len)],
                    strict=True,
                ):
                    tick.set_color(color)
                for tick in ax.get_xticklabels()[prompt_len:]:
                    tick.set_color("#c47c45")
                for tick, color in zip(
                    ax.get_yticklabels()[: min(prompt_len, context_len)],
                    prompt_colors[: min(prompt_len, context_len)],
                    strict=True,
                ):
                    tick.set_color(color)
                for tick in ax.get_yticklabels()[prompt_len:]:
                    tick.set_color("#c47c45")

                _annotate_attention_heatmap(ax, heatmap, context_len)

                if case_idx == 0:
                    ax.set_title(
                        f"layer {layer_idx} head {head_idx}",
                        fontsize=11,
                        color="#2a2a2a",
                        pad=12,
                    )
                ax.set_xlabel("Keys", fontsize=10, color="#2a2a2a", labelpad=6)
                if col_idx == 0:
                    ax.set_ylabel(f"Queries\n{case_title}", fontsize=10, color="#2a2a2a")
                else:
                    ax.set_ylabel("Queries", fontsize=10, color="#2a2a2a")

    if color_mappable is not None:
        colorbar = fig.colorbar(color_mappable, ax=axes, shrink=0.88, fraction=0.022, pad=0.035)
        colorbar.ax.tick_params(labelsize=9, colors="#555555")
        colorbar.outline.set_linewidth(0.6)

    fig.subplots_adjust(top=0.92, bottom=0.08, left=0.14, right=0.87, wspace=0.22, hspace=0.28)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--digits", type=int, default=None)
    parser.add_argument("--no-carry-a", type=int, default=None)
    parser.add_argument("--no-carry-b", type=int, default=None)
    parser.add_argument("--carry-a", type=int, default=None)
    parser.add_argument("--carry-b", type=int, default=None)
    args = parser.parse_args()

    model, tokenizer, checkpoint_digits = load_model(CHECKPOINT_PATH)
    digits = checkpoint_digits if args.digits is None else args.digits
    cases = _resolve_cases(
        args.no_carry_a,
        args.no_carry_b,
        args.carry_a,
        args.carry_b,
    )

    results: list[tuple[str, dict[str, object]]] = []
    for label, a, b in cases:
        result = run_example(model, tokenizer, a, b, digits)
        results.append((label, result))

        print(f"case: {label}")
        print(f"example: {result['example']}")
        print(f"model input: {result['prompt_text']}")
        print(f"target answer chars (reversed): {result['target_answer_reversed']}")
        print(f"predicted next chars: {result['pred_answer_reversed']}")
        print(f"predicted normal: {result['predicted_normal']}")

    plot_attention_rollouts(results, FINAL_ATTENTION_OUTPUT_PATH)
    print(f"saved attention rollout to {FINAL_ATTENTION_OUTPUT_PATH}")
    plot_attention_head_rollouts(results, FINAL_HEAD_ATTENTION_OUTPUT_PATH)
    print(f"saved head attention rollout to {FINAL_HEAD_ATTENTION_OUTPUT_PATH}")
    plot_position_similarity(model, POSITION_SIMILARITY_OUTPUT_PATH)
    print(f"saved positional similarity plot to {POSITION_SIMILARITY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
