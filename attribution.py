import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache") / "matplotlib"))

import matplotlib.pyplot as plt
import torch
from einops import rearrange

from analysis import CHECKPOINT_PATH
from main import CharTokenizer, make_example
from models import TinyTransformer, TransfomerConfig

PLOTS_DIR = Path("plots")
ROLLOUT_OUTPUT_PATH = PLOTS_DIR / "attribution_rollout.png"
INTEGRATED_GRADIENT_STEPS = 32
CASES = [
    ("no_carry", 12, 13),
    ("carry", 19, 18),
]
DISPLAY_POWER = 0.5


def load_model(checkpoint_path: Path) -> tuple[TinyTransformer, CharTokenizer, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = TransfomerConfig(**checkpoint["config"])
    tokenizer = CharTokenizer(chars=checkpoint["tokenizer_chars"])
    model = TinyTransformer(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    digits = int(checkpoint.get("digits", 2))
    return model, tokenizer, digits


def token_group_colors(text: str) -> list[str]:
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


def reverse_number_chunk(text: str) -> str:
    reversed_text = text[::-1]
    if reversed_text.isdigit():
        return str(int(reversed_text))
    return reversed_text


def predicted_answer_to_normal(a: int, b: int, pred_answer_reversed: str) -> str:
    c = reverse_number_chunk(pred_answer_reversed)
    return f"{a}+{b}={c}"


def signed_power(values: list[float], power: float = DISPLAY_POWER) -> list[float]:
    return [(-1 if value < 0 else 1) * (abs(value) ** power) for value in values]


def forward_from_embeddings(
    model: TinyTransformer, token_embeddings: torch.Tensor
) -> torch.Tensor:
    _, t, _ = token_embeddings.shape
    pos = torch.arange(t, dtype=torch.long)
    pos = model.pos_embed(pos)
    pos = rearrange(pos, "t d -> 1 t d")
    out = token_embeddings + pos
    out = model.dropout(out)
    for block in model.blocks:
        out = block(out)
    out = model.final_ln(out)
    out = model.head(out)
    return out


def integrated_gradients_for_next_token(
    model: TinyTransformer,
    input_ids: torch.Tensor,
    target_token_id: int,
    integration_steps: int = INTEGRATED_GRADIENT_STEPS,
) -> list[float]:
    input_embeddings = model.token_embed(input_ids).detach()
    baseline_embeddings = torch.zeros_like(input_embeddings)
    embedding_delta = input_embeddings - baseline_embeddings
    grad_accumulator = torch.zeros_like(input_embeddings)

    for step in range(1, integration_steps + 1):
        alpha = step / integration_steps
        scaled_embeddings = (
            baseline_embeddings + alpha * embedding_delta
        ).detach().requires_grad_(True)

        logits = forward_from_embeddings(model, scaled_embeddings)
        selected_logit = logits[0, -1, target_token_id]
        selected_logit.backward()

        assert scaled_embeddings.grad is not None
        grad_accumulator += scaled_embeddings.grad.detach()
        model.zero_grad(set_to_none=True)

    avg_grads = grad_accumulator / integration_steps
    integrated_grads = embedding_delta * avg_grads
    token_scores = integrated_grads[0].sum(dim=-1)
    return token_scores.tolist()


def generate_with_attributions(
    model: TinyTransformer,
    tokenizer: CharTokenizer,
    prompt_text: str,
    answer_len: int,
) -> tuple[str, list[dict[str, object]]]:
    current_text = prompt_text
    steps: list[dict[str, object]] = []

    for _ in range(answer_len):
        input_ids = torch.tensor([tokenizer.encode(current_text)], dtype=torch.long)
        token_embeddings = model.token_embed(input_ids).detach()
        logits = forward_from_embeddings(model, token_embeddings)

        next_id = int(logits[0, -1].argmax().item())
        next_char = tokenizer.decode([next_id])[0]
        attribution = integrated_gradients_for_next_token(model, input_ids, next_id)
        abs_max = max(max(abs(v) for v in attribution), 1e-8)
        attribution_norm = [v / abs_max for v in attribution]

        steps.append(
            {
                "context_text": current_text,
                "next_char": next_char,
                "attribution": attribution,
                "attribution_norm": attribution_norm,
                "context_colors": token_group_colors(current_text),
            }
        )

        current_text += next_char

    return current_text[len(prompt_text) :], steps


def build_result(
    model: TinyTransformer,
    tokenizer: CharTokenizer,
    a: int,
    b: int,
    digits: int,
) -> dict[str, object]:
    example = make_example(a, b, digits)
    prompt_text = example[: example.index("=") + 1]
    target_answer_reversed = example[example.index("=") + 1 :]
    pred_answer_reversed, steps = generate_with_attributions(
        model,
        tokenizer,
        prompt_text,
        len(target_answer_reversed),
    )
    return {
        "example": f"{a}+{b}={a + b}",
        "prompt_text": prompt_text,
        "target_answer_reversed": target_answer_reversed,
        "pred_answer_reversed": pred_answer_reversed,
        "predicted_normal": predicted_answer_to_normal(a, b, pred_answer_reversed),
        "steps": steps,
    }


def setup_style() -> None:
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "figure.facecolor": "#f7f5ef",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#666666",
            "axes.linewidth": 0.7,
            "font.size": 10,
            "xtick.color": "#555555",
            "ytick.color": "#555555",
        }
    )


def plot_rollouts(results: list[tuple[str, dict[str, object]]], output_path: Path) -> None:
    setup_style()

    n_steps = 3
    fig, axes = plt.subplots(2, n_steps, figsize=(4.6 * n_steps, 7.4), squeeze=False)
    fig.patch.set_facecolor("#f7f5ef")
    fig.suptitle("Integrated Gradients Rollout", y=0.985, fontsize=15, color="#222222")

    header_y = 0.94
    for idx, (label, result) in enumerate(results):
        example = result["example"]
        prompt_text = result["prompt_text"]
        predicted_normal = result["predicted_normal"]
        target_answer_reversed = result["target_answer_reversed"]
        pred_answer_reversed = result["pred_answer_reversed"]
        assert isinstance(example, str)
        assert isinstance(prompt_text, str)
        assert isinstance(predicted_normal, str)
        assert isinstance(target_answer_reversed, str)
        assert isinstance(pred_answer_reversed, str)

        fig.text(
            0.02,
            header_y - idx * 0.05,
            (
                f"{label.replace('_', ' ')} | prompt {prompt_text} | "
                f"predicted {predicted_normal} | reversed {pred_answer_reversed} | "
                f"target {target_answer_reversed}"
            ),
            fontsize=10,
            color="#333333",
            ha="left",
            va="top",
        )

    for row_idx, (label, result) in enumerate(results):
        steps = result["steps"]
        assert isinstance(steps, list)
        case_title = label.replace("_", " ")

        for step_idx in range(n_steps):
            ax = axes[row_idx][step_idx]
            ax.axhline(0.0, color="#bdb7ab", linewidth=0.8)

            if step_idx < len(steps):
                step = steps[step_idx]
                context_text = step["context_text"]
                attribution = step["attribution"]
                attribution_norm = step["attribution_norm"]
                context_colors = step["context_colors"]

                assert isinstance(context_text, str)
                assert isinstance(attribution, list)
                assert isinstance(attribution_norm, list)
                assert isinstance(context_colors, list)

                x = list(range(len(context_text)))
                display_values = signed_power(attribution_norm)
                bar_colors = ["#5b8fc0" if value >= 0 else "#c87d7d" for value in display_values]
                bars = ax.bar(x, display_values, color=bar_colors, width=0.72, edgecolor="none")
                ax.set_xticks(x)
                ax.set_xticklabels(list(context_text), fontsize=12)

                for tick, color in zip(ax.get_xticklabels(), context_colors, strict=True):
                    tick.set_color(color)

                for bar, raw_value in zip(bars, attribution, strict=True):
                    height = bar.get_height()
                    y = height + (0.03 if height >= 0 else -0.03)
                    va = "bottom" if height >= 0 else "top"
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        y,
                        f"{raw_value:.2f}",
                        ha="center",
                        va=va,
                        fontsize=8,
                        color="#555555",
                        rotation=90,
                    )
            else:
                ax.set_xticks([])

            if row_idx == 0:
                ax.set_title(f"step {step_idx + 1}", fontsize=12, color="#2a2a2a", pad=10)

            ax.set_ylim(-1.15, 1.15)
            ax.set_yticks([-1.0, -0.71, 0.0, 0.71, 1.0])
            ax.set_yticklabels(["-1.0", "-0.5", "0.0", "0.5", "1.0"])
            ax.tick_params(axis="x", length=0, pad=4)
            ax.tick_params(axis="y", labelsize=9, colors="#666666")

            if step_idx == 0:
                ax.set_ylabel(case_title, fontsize=11, color="#2a2a2a")
            else:
                ax.set_ylabel("")

    fig.subplots_adjust(top=0.82, bottom=0.16, left=0.07, right=0.98, wspace=0.28, hspace=0.36)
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
        result = build_result(model, tokenizer, a, b, digits)
        results.append((label, result))

        print(f"case: {label}")
        print(f"example: {result['example']}")
        print(f"model input: {result['prompt_text']}")
        print(f"target answer chars (reversed): {result['target_answer_reversed']}")
        print(f"predicted next chars: {result['pred_answer_reversed']}")
        print(f"predicted normal: {result['predicted_normal']}")

    plot_rollouts(results, ROLLOUT_OUTPUT_PATH)
    print(f"saved attribution rollout to {ROLLOUT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
