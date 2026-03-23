import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from einops import rearrange
from torch.utils.data import DataLoader, Dataset, random_split

from models import TinyTransformer, TransfomerConfig
from utils import CSVMetricLogger, plot_metrics


def reverse_padded(x: int, width: int):
    return str(x).zfill(width)[::-1]


def make_example(a: int, b: int, digits: int = 2):
    c = a + b
    a_str = reverse_padded(a, digits)
    b_str = reverse_padded(b, digits)
    c_str = reverse_padded(c, digits + 1)

    return f"{a_str}+{b_str}={c_str}"


@dataclass
class CharTokenizer:
    chars: str = "0123456789+="

    def __post_init__(self) -> None:
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(self.chars)}
        self.itos: Dict[int, str] = {i: ch for i, ch in enumerate(self.chars)}
        self.vocab_size: int = len(self.chars)

    def encode(self, s: str) -> List[int]:
        return [self.stoi[_s] for _s in s]

    def decode(self, ids: List[int]) -> List[str]:
        return [self.itos[_i] for _i in ids]


def generate_examples(
    digits: int = 2, shuffle: bool = True, seed: int = 0
) -> List[str]:
    max_val = 10**digits
    examples = [
        make_example(a, b, digits) for a in range(max_val) for b in range(max_val)
    ]

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(examples)

    return examples


class AddDataset(Dataset):
    def __init__(self, examples: List[str], tokenizer: CharTokenizer) -> None:
        super().__init__()
        self.examples = examples
        self.tokenizer = tokenizer

        self.seq_len = len(self.examples[0])

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # ty:ignore[invalid-method-override]
        s = self.examples[idx]
        ids = self.tokenizer.encode(s)

        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)

        eq_pos = s.index("=")
        mask = torch.zeros(len(y), dtype=torch.float32)

        for j in range(len(y)):
            orig = j + 1
            if orig > eq_pos:
                mask[j] = 1.0

        return x, y, mask


def masked_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    b, t, v = logits.shape

    token_loss = F.cross_entropy(
        rearrange(logits, "b t v -> (b t) v"),
        rearrange(targets, "b t -> (b t)"),
        reduction="none",
    ).reshape(b, t)

    masked_loss = token_loss * mask
    loss = masked_loss.sum() / mask.sum().clamp_min(1.0)

    return loss


@torch.no_grad()
def masked_token_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
) -> float:
    preds = logits.argmax(dim=-1)  # (B, T)
    correct = (preds == targets).float() * loss_mask
    acc = correct.sum() / loss_mask.sum().clamp_min(1.0)
    return acc.item()


@torch.no_grad()
def exact_match_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
) -> float:
    """
    Exact-match over the masked region only.

    For each example, all masked positions must be correct.
    """
    preds = logits.argmax(dim=-1)  # (B, T)

    # Compare only masked positions
    matches = (preds == targets) | (loss_mask == 0)

    # Each row is correct only if all relevant positions are correct
    seq_correct = matches.all(dim=1).float()

    return seq_correct.mean().item()


def evaluate(
    model: TinyTransformer,
    dataloader: DataLoader,
) -> Tuple[float, float, float]:
    model.eval()

    total_loss = 0.0
    total_token_acc = 0.0
    total_exact_acc = 0.0
    num_batches = 0

    with torch.no_grad():
        for x, y, loss_mask in dataloader:
            logits = model(x)
            loss = masked_cross_entropy(logits, y, loss_mask)

            total_loss += loss.item()
            total_token_acc += masked_token_accuracy(logits, y, loss_mask)
            total_exact_acc += exact_match_accuracy(logits, y, loss_mask)
            num_batches += 1

    num_batches = max(num_batches, 1)
    return (
        total_loss / num_batches,
        total_token_acc / num_batches,
        total_exact_acc / num_batches,
    )


@torch.no_grad()
def collect_test_errors(
    model: TinyTransformer,
    dataset: Dataset,
    tokenizer: CharTokenizer,
    max_examples: int = 10,
) -> Tuple[int, List[Tuple[str, str]]]:
    model.eval()
    wrong_count = 0
    wrong_examples: List[Tuple[str, str]] = []

    for idx in range(len(dataset)):
        x, y, loss_mask = dataset[idx]
        x = x.unsqueeze(0)
        y = y.unsqueeze(0)
        loss_mask = loss_mask.unsqueeze(0)

        logits = model(x)
        preds = logits.argmax(dim=-1)
        matches = (preds == y) | (loss_mask == 0)
        is_correct = bool(matches.all().item())

        if is_correct:
            continue

        wrong_count += 1
        if len(wrong_examples) < max_examples:
            input_text = "".join(tokenizer.decode(x.squeeze(0).tolist()))
            target_text = "".join(tokenizer.decode(y.squeeze(0).tolist()))
            pred_text = "".join(tokenizer.decode(preds.squeeze(0).tolist()))
            wrong_examples.append((input_text, target_text, pred_text))

    return wrong_count, wrong_examples


if __name__ == "__main__":
    torch.manual_seed(0)

    examples = generate_examples(2)
    tokenizer = CharTokenizer()

    # Tests
    encoded = tokenizer.encode(examples[0])
    decoded = tokenizer.decode(encoded)
    assert encoded == [7, 9, 10, 0, 7, 11, 7, 6, 1]
    assert "".join(decoded) == "79+07=761"

    ds = AddDataset(examples, tokenizer)
    total_size = len(ds)
    train_size = int(0.70 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size
    train_ds, val_ds, test_ds = random_split(
        ds,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(0),
    )

    train_dl = DataLoader(train_ds, 256, True)
    val_dl = DataLoader(val_ds, 256, False)
    test_dl = DataLoader(test_ds, 256, False)

    metrics_path = Path("plots") / "metrics.csv"
    logger = CSVMetricLogger(metrics_path)

    config = TransfomerConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=ds.seq_len - 1,
    )
    model = TinyTransformer(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    epochs = 500
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_token_acc_sum = 0.0
        train_exact_acc_sum = 0.0
        train_batches = 0

        for x, y, loss_mask in train_dl:
            logits = model(x)
            loss = masked_cross_entropy(logits, y, loss_mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            global_step += 1
            train_loss_value = loss.item()
            train_token_acc = masked_token_accuracy(logits, y, loss_mask)
            train_exact_acc = exact_match_accuracy(logits, y, loss_mask)
            train_loss_sum += train_loss_value
            train_token_acc_sum += train_token_acc
            train_exact_acc_sum += train_exact_acc
            train_batches += 1
            logger.log(
                step=global_step,
                epoch=epoch,
                split="train",
                loss=train_loss_value,
                masked_token_accuracy=train_token_acc,
                exact_match_accuracy=train_exact_acc,
            )

        train_batches = max(train_batches, 1)
        train_loss = train_loss_sum / train_batches
        train_token_acc = train_token_acc_sum / train_batches
        train_exact_acc = train_exact_acc_sum / train_batches
        val_loss, val_token_acc, val_exact_acc = evaluate(model, val_dl)

        logger.log(
            step=global_step,
            epoch=epoch,
            split="val",
            loss=val_loss,
            masked_token_accuracy=val_token_acc,
            exact_match_accuracy=val_exact_acc,
        )
        print(
            f"epoch {epoch:03d} | "
            f"train loss {train_loss:.4f} | "
            f"train token acc {train_token_acc:.4f} | "
            f"train exact acc {train_exact_acc:.4f} | "
            f"val loss {val_loss:.4f} | "
            f"val token acc {val_token_acc:.4f} | "
            f"val exact acc {val_exact_acc:.4f}"
        )

    test_loss, test_token_acc, test_exact_acc = evaluate(model, test_dl)
    logger.log(
        step=global_step,
        epoch=epochs,
        split="test",
        loss=test_loss,
        masked_token_accuracy=test_token_acc,
        exact_match_accuracy=test_exact_acc,
    )
    print(
        f"final test | "
        f"loss {test_loss:.4f} | "
        f"token acc {test_token_acc:.4f} | "
        f"exact acc {test_exact_acc:.4f}"
    )
    wrong_count, wrong_examples = collect_test_errors(model, test_ds, tokenizer)
    print(f"wrong test samples: {wrong_count}")
    for i, (input_text, target_text, pred_text) in enumerate(wrong_examples, start=1):
        print(
            f"wrong sample {i:02d} | "
            f"input {input_text} | "
            f"target {target_text} | "
            f"pred {pred_text}"
        )

    checkpoint_path = Path("checkpoints") / "model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "tokenizer_chars": tokenizer.chars,
            "digits": 2,
        },
        checkpoint_path,
    )
    print(f"saved checkpoint to {checkpoint_path}")

    logger.close()
    plot_metrics(metrics_path, "plots")
