"""A character-level convolutional network, a reference for the hashed n-gram models.

Each character of the cleaned text, in lower case, is hashed to one of ``BUCKETS``
embeddings; three convolutions of widths 3, 5 and 7 and a maximum over the text give a
vector, and a linear layer gives the scores. ``onnx_file`` gives the model for ONNX
Runtime, which runs it on a GPU or the CPU.
"""

import tempfile
from pathlib import Path
from typing import cast, override

import numpy as np
import torch
from torch import nn

from models import Training, balanced

BUCKETS = 8192
"""Embeddings of characters, hashed by code point."""

LONGEST = 256
"""Characters of a text the network reads, from its start."""

SHORTEST_DETECTED = 12
"""The crate's ``SHORTEST_DETECTED``."""


def cleaned(text: str) -> str | None:
    """Give the words of ``text`` the crate reads, joined by spaces, as its ``cleaned``.

    ``None`` iff they have fewer than ``SHORTEST_DETECTED`` characters.
    """
    words = [word for word in text.split() if "://" not in word and "@" not in word and word[:4].lower() != "www."]
    return " ".join(words) if sum(len(word) for word in words) >= SHORTEST_DETECTED else None


def encoded(texts: list[str]) -> torch.Tensor:
    """Give the hashed characters of each text in lower case, a row per text.

    Rows are padded with bucket 0, the padding.
    """
    out = np.zeros((len(texts), LONGEST), dtype=np.int64)
    for row, text in enumerate(texts):
        codes = [1 + ord(character) % (BUCKETS - 1) for character in text.lower()[:LONGEST]]
        out[row, : len(codes)] = codes
    return torch.from_numpy(out)


class Network(nn.Module):
    """Convolutions over embedded characters, a maximum over the text, then a linear layer."""

    def __init__(self, classes: int, width: int) -> None:
        super().__init__()
        self.embeddings = nn.Embedding(BUCKETS, 64, padding_idx=0)
        self.convolutions = nn.ModuleList(nn.Conv1d(64, width, size, padding=size // 2) for size in (3, 5, 7))
        self.output = nn.Linear(3 * width, classes)

    @override
    def forward(self, characters: torch.Tensor) -> torch.Tensor:
        """Give the scores of each row of hashed characters."""
        mask = (characters > 0).unsqueeze(1)
        embedded = self.embeddings(characters).transpose(1, 2)
        pooled = [
            torch.relu(convolution(embedded)).masked_fill(~mask, 0).amax(dim=2) for convolution in self.convolutions
        ]
        return cast(torch.Tensor, self.output(torch.cat(pooled, dim=1)))


def fit(training: Training, texts: list[str], labels: np.ndarray, classes: int) -> Network:
    """Train a network on ``texts``, already cleaned, and their class indices ``labels``."""
    torch.manual_seed(training.seed)
    generator = np.random.default_rng(training.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Network(classes, training.hidden).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay)
    loss = nn.CrossEntropyLoss(weight=balanced(labels, classes).to(device))
    steps = training.epochs * -(-len(texts) // training.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=training.learning_rate, total_steps=steps)
    characters, targets = encoded(texts), torch.from_numpy(labels.astype(np.int64))
    model.train()
    for _ in range(training.epochs):
        order = torch.from_numpy(generator.permutation(len(texts)))
        for start in range(0, len(order), training.batch):
            rows = order[start : start + training.batch]
            optimiser.zero_grad()
            value = loss(model(characters[rows].to(device)), targets[rows].to(device))
            value.backward()
            optimiser.step()
            schedule.step()
    return model.eval()


def predictions(model: Network, texts: list[str | None], tags: list[str], size: int = 2048) -> list[str]:
    """Give the class tag of each text, ``none`` for a text without one."""
    device = next(model.parameters()).device
    present = [index for index, text in enumerate(texts) if text is not None]
    out = ["none"] * len(texts)
    with torch.no_grad():
        for start in range(0, len(present), size):
            rows = present[start : start + size]
            best = model(encoded([texts[row] or "" for row in rows]).to(device)).argmax(1).cpu().numpy()
            for row, index in zip(rows, best, strict=True):
                out[row] = tags[index]
    return out


def onnx_file(model: Network, tags: list[str]) -> bytes:
    """Give ``model`` as an ONNX file: ``characters``, rows of ``encoded``, in; ``scores`` out.

    The batch and the text length are dynamic; the scores are the network's, before softmax.
    The metadata ``classes`` holds ``tags``, the class of each score, joined by commas.
    """
    example = encoded(["exemple de texte"]).to(next(model.parameters()).device)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.onnx"
        torch.onnx.export(
            model,
            (example,),
            path,
            input_names=["characters"],
            output_names=["scores"],
            dynamic_axes={"characters": {0: "batch", 1: "length"}, "scores": {0: "batch"}},
            opset_version=18,
            dynamo=False,
        )
        return with_classes(path.read_bytes(), tags)


def with_classes(content: bytes, tags: list[str]) -> bytes:
    """Give the ONNX file ``content`` with its metadata ``classes`` set to ``tags`` joined by commas."""
    import onnx

    proto = onnx.load_from_string(content)
    onnx.helper.set_model_props(proto, {"classes": ",".join(tags)})
    return cast(bytes, proto.SerializeToString())
