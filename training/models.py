"""Models over hashed features and their model files.

``linear`` is a multinomial logistic regression over the rows of ``features.scaled``, the
crate's model; ``hidden`` adds a hidden layer to it: an embedding per feature, summed, a
ReLU, then a linear layer to the classes. Both are trained with PyTorch. ``naive-bayes`` is
a multinomial naive Bayes over the feature counts with uniform class priors (scikit-learn),
which the crate reads as a linear model: dividing every score by the same positive number
leaves the best class unchanged.
"""

import struct
from dataclasses import dataclass
from typing import cast, override

import numpy as np
import scipy.sparse
import torch
from sklearn.naive_bayes import MultinomialNB
from torch import nn

from features import Space, scaled


@dataclass(frozen=True)
class Training:
    """Hyperparameters of a training run."""

    kind: str
    """``linear``, ``hidden`` or ``naive-bayes``."""

    hidden: int
    """Size of the hidden layer of ``hidden``; ignored by ``linear``."""

    epochs: int
    batch: int
    learning_rate: float
    weight_decay: float
    """Decoupled weight decay of AdamW on the feature weights; for ``naive-bayes``, the
    additive smoothing of the counts."""

    seed: int


class Linear(nn.Module):
    """A multinomial logistic regression over hashed features."""

    def __init__(self, features: int, classes: int) -> None:
        super().__init__()
        self.weights = nn.EmbeddingBag(features, classes, mode="sum")
        nn.init.zeros_(self.weights.weight)
        self.bias = nn.Parameter(torch.zeros(classes))

    @override
    def forward(self, indices: torch.Tensor, offsets: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Give the scores of each row of the batch."""
        return cast(torch.Tensor, self.weights(indices, offsets, per_sample_weights=values) + self.bias)


class Hidden(nn.Module):
    """A hidden layer over hashed features, then a linear layer to the classes."""

    def __init__(self, features: int, hidden: int, classes: int) -> None:
        super().__init__()
        self.embeddings = nn.EmbeddingBag(features, hidden, mode="sum")
        nn.init.normal_(self.embeddings.weight, std=0.05)
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.output = nn.Linear(hidden, classes)

    @override
    def forward(self, indices: torch.Tensor, offsets: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Give the scores of each row of the batch."""
        summed = self.embeddings(indices, offsets, per_sample_weights=values) + self.bias
        return cast(torch.Tensor, self.output(torch.relu(summed)))


def batch(matrix: scipy.sparse.csr_matrix, rows: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Give the indices, offsets and values of ``rows`` of ``matrix`` on ``device``."""
    part = matrix[rows]
    indices = torch.from_numpy(part.indices.astype(np.int64)).to(device)
    offsets = torch.from_numpy(part.indptr[:-1].astype(np.int64)).to(device)
    values = torch.from_numpy(part.data.astype(np.float32)).to(device)
    return indices, offsets, values


def balanced(labels: np.ndarray, classes: int) -> torch.Tensor:
    """Give per class the weight that makes every class weigh the same in the loss."""
    counts = np.bincount(labels, minlength=classes).astype(np.float64)
    weights = np.divide(len(labels) / classes, counts, out=np.zeros(classes), where=counts > 0)
    return torch.tensor(weights, dtype=torch.float32)


def build(training: Training, space: Space, classes: int) -> nn.Module:
    """Give an untrained model of ``training.kind``."""
    if training.kind == "linear":
        return Linear(space.size, classes)
    if training.kind == "hidden":
        return Hidden(space.size, training.hidden, classes)
    raise ValueError(f"unknown kind {training.kind}")


def fit(
    training: Training,
    space: Space,
    counts: scipy.sparse.csr_matrix,
    labels: np.ndarray,
    classes: int,
) -> nn.Module | MultinomialNB:
    """Train a model on the feature counts ``counts`` and their class indices ``labels``.

    :precondition: every class index below ``classes`` is in ``labels``.
    """
    if training.kind == "naive-bayes":
        bayes = MultinomialNB(alpha=training.weight_decay, fit_prior=False)
        bayes.fit(counts, labels)
        return bayes
    matrix = scaled(counts)
    torch.manual_seed(training.seed)
    generator = np.random.default_rng(training.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(training, space, classes).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay)
    loss = nn.CrossEntropyLoss(weight=balanced(labels, classes).to(device))
    steps = training.epochs * -(-matrix.shape[0] // training.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=training.learning_rate, total_steps=steps)
    targets = torch.from_numpy(labels.astype(np.int64))
    for _ in range(training.epochs):
        order = generator.permutation(matrix.shape[0])
        for start in range(0, len(order), training.batch):
            rows = order[start : start + training.batch]
            optimiser.zero_grad()
            value = loss(model(*batch(matrix, rows, device)), targets[rows].to(device))
            value.backward()
            optimiser.step()
            schedule.step()
    return model.cpu().eval()


def scores(model: nn.Module | MultinomialNB, counts: scipy.sparse.csr_matrix, size: int = 8192) -> np.ndarray:
    """Give the scores of every row of the feature counts ``counts``, a column per class."""
    if isinstance(model, MultinomialNB):
        return np.asarray(counts @ model.feature_log_prob_.T)
    matrix = scaled(counts)
    out = []
    with torch.no_grad():
        for start in range(0, matrix.shape[0], size):
            rows = np.arange(start, min(start + size, matrix.shape[0]))
            out.append(model(*batch(matrix, rows, torch.device("cpu"))).numpy())
    return np.concatenate(out)


def quantised(weights: np.ndarray) -> tuple[float, np.ndarray]:
    """Give the scale and the ``int8`` weights whose products with it are nearest ``weights``."""
    scale = float(np.abs(weights).max()) / 127.0
    return scale, np.clip(np.rint(weights / scale), -127, 127).astype(np.int8)


def linear_file(space: Space, tags: list[str], weights: np.ndarray, intercepts: np.ndarray) -> bytes:
    """Give the ``LDM1`` model file of a linear model.

    ``weights`` has a row per feature and a column per class, in the order of ``tags``.
    """
    scale, values = quantised(weights)
    header = b"LDM1" + bytes([space.bits, space.longest_ngram, int(space.words), len(tags)])
    names = b"".join(tag.encode("ascii").ljust(8, b"\0") for tag in tags)
    floats = struct.pack(f"<{1 + len(tags)}f", scale, *intercepts.astype(np.float32))
    return header + names + floats + values.tobytes()


def file_of(model: nn.Module | MultinomialNB, space: Space, tags: list[str]) -> bytes | None:
    """Give the model file of ``model``, ``None`` iff the crate reads no file of its kind."""
    if isinstance(model, MultinomialNB):
        logs = model.feature_log_prob_.T
        return linear_file(space, tags, logs - logs.mean(axis=1, keepdims=True), np.zeros(len(tags)))
    if isinstance(model, Linear):
        weights = model.weights.weight.detach().numpy()
        return linear_file(space, tags, weights, model.bias.detach().numpy())
    return None
