import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from einops import rearrange
from torch.utils.data import DataLoader, Dataset, random_split

from models import TinyTransformer, TransfomerConfig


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


def run_epoch(
    model: TinyTransformer,
    dataloader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, float, float]:
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_token_acc = 0.0
    total_exact_acc = 0.0
    num_batches = 0

    for x, y, loss_mask in dataloader:
        x = x.to(device)
        y = y.to(device)
        loss_mask = loss_mask.to(device)

        logits = model(x)
        loss = masked_cross_entropy(logits, y, loss_mask)

        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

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


if __name__ == "__main__":
    examples = generate_examples(2)
    tokenizer = CharTokenizer()

    # Tests
    encoded = tokenizer.encode(examples[0])
    decoded = tokenizer.decode(encoded)
    assert encoded == [7, 9, 10, 0, 7, 11, 7, 6, 1]
    assert "".join(decoded) == "79+07=761"

    ds = AddDataset(examples, tokenizer)
    train_size = 0.75 * len(ds)
    val_size = 0.25 * len(ds)
    train_ds, val_ds = random_split(ds, [int(train_size), int(val_size)])

    train_dl = DataLoader(train_ds, 128, True)
    val_dl = DataLoader(val_ds, 128, False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = TransfomerConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=ds.seq_len - 1,
    )
    model = TinyTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    epochs = 100
    for epoch in range(1, epochs + 1):
        train_loss, train_token_acc, train_exact_acc = run_epoch(
            model, train_dl, device, optimizer
        )

        with torch.no_grad():
            val_loss, val_token_acc, val_exact_acc = run_epoch(model, val_dl, device)

        print(
            f"epoch {epoch:02d} | "
            f"train loss {train_loss:.4f} | "
            f"train token acc {train_token_acc:.4f} | "
            f"train exact acc {train_exact_acc:.4f} | "
            f"val loss {val_loss:.4f} | "
            f"val token acc {val_token_acc:.4f} | "
            f"val exact acc {val_exact_acc:.4f}"
        )
