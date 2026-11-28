"""The second stage: reorder retrieved candidates with a model that sees more.

Retrieval has to score every item for every user, so it is limited to one dot product
between two vectors. That leaves out anything that is not a property of the pair's
embeddings, such as how popular the item is or how the user tends to rate. Ranking only
looks at the hundred or so candidates retrieval returned, so it can afford a feature
vector per candidate and a small network over it.

The ranker is trained listwise: for each user, a softmax over that user's candidates
with the held-out item as the correct class. Users whose held-out item was not retrieved
teach the ranker nothing and are skipped, which is also why retrieval recall is the
ceiling for anything ranking can do.

To keep the evaluation honest, the ranker is trained on one held-out interaction per
user (validation) and scored on a later one (test), and every count and average it uses
as a feature comes from interactions that precede both.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from recsys.index import ItemIndex, retrieve
from recsys.model import TwoTower

FEATURES = (
    "retrieval score",
    "item popularity (log count)",
    "user activity (log count)",
    "item mean rating",
    "user mean rating",
)


@dataclass(frozen=True)
class Stats:
    """Counts and average ratings per item and per user, from past interactions."""

    item_count: np.ndarray
    item_rating: np.ndarray
    user_count: np.ndarray
    user_rating: np.ndarray


def interaction_stats(history: pd.DataFrame, n_users: int, n_items: int) -> Stats:
    """Items and users with no history get a count of 0 and the overall mean rating."""
    overall = float(history["rating"].mean())

    def summarise(column: str, size: int) -> tuple[np.ndarray, np.ndarray]:
        ids = history[column].to_numpy()
        count = np.bincount(ids, minlength=size).astype(np.float64)
        total = np.bincount(ids, weights=history["rating"].to_numpy(), minlength=size)
        mean = np.where(count > 0, total / np.maximum(count, 1), overall)
        return count, mean

    item_count, item_rating = summarise("item_idx", n_items)
    user_count, user_rating = summarise("user_idx", n_users)
    return Stats(item_count, item_rating, user_count, user_rating)


@dataclass(frozen=True)
class Candidates:
    users: np.ndarray  # (U,)
    items: np.ndarray  # (U, n) item ids, best retrieval score first, -1 where unfilled
    scores: np.ndarray  # (U, n) the retrieval score of each candidate

    def position_of(self, targets: np.ndarray) -> np.ndarray:
        """Where each user's target sits in their list, or -1 if it was not retrieved."""
        found = self.items == np.asarray(targets)[:, None]
        return np.where(found.any(axis=1), found.argmax(axis=1), -1)


def candidates(
    model: TwoTower,
    index: ItemIndex,
    users: np.ndarray,
    seen: Sequence[Collection[int]],
    n: int = 100,
) -> Candidates:
    """The ``n`` best unseen items per user from the index, with their scores."""
    with torch.no_grad():
        user_vectors = model.user_embeddings(torch.as_tensor(users)).numpy()
        item_vectors = model.item_embeddings().numpy()
    items = retrieve(index, user_vectors, n, seen)
    safe = np.where(items >= 0, items, 0)
    scores = np.einsum("ud,und->un", user_vectors, item_vectors[safe])
    return Candidates(np.asarray(users), items, np.where(items >= 0, scores, 0.0))


def features(found: Candidates, stats: Stats) -> np.ndarray:
    """One row of ``FEATURES`` per candidate: shape (U, n, len(FEATURES))."""
    safe = np.where(found.items >= 0, found.items, 0)
    shape = found.items.shape

    def per_user(values: np.ndarray) -> np.ndarray:
        return np.broadcast_to(values[found.users][:, None], shape)

    return np.stack(
        [
            found.scores,
            np.log1p(stats.item_count[safe]),
            per_user(np.log1p(stats.user_count)),
            stats.item_rating[safe],
            per_user(stats.user_rating),
        ],
        axis=-1,
    ).astype(np.float32)


@dataclass(frozen=True)
class RankerConfig:
    hidden: int = 32
    epochs: int = 60
    learning_rate: float = 1e-2
    weight_decay: float = 1e-4
    seed: int = 0


@dataclass
class Ranker:
    network: nn.Module
    mean: np.ndarray
    scale: np.ndarray
    trained_on: int  # users whose held-out item was among their candidates

    def scores(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out: np.ndarray = self.network(self._standardise(x)).squeeze(-1).numpy()
        return out

    def _standardise(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor((x - self.mean) / self.scale, dtype=torch.float32)


def fit_ranker(
    x: np.ndarray, positions: np.ndarray, filled: np.ndarray, config: RankerConfig | None = None
) -> Ranker:
    """Train on the users whose target was retrieved.

    ``x`` is (U, n, F) from ``features``, ``positions`` the index of each user's target
    in their list (-1 when absent) and ``filled`` a (U, n) mask of real candidates.
    """
    cfg = config or RankerConfig()
    usable = positions >= 0
    if not usable.any():
        raise ValueError("no user's target was among the candidates; nothing to learn from")
    x, positions, filled = x[usable], positions[usable], filled[usable]
    flat = x[filled]
    mean = flat.mean(axis=0)
    scale = np.where(flat.std(axis=0) > 1e-8, flat.std(axis=0), 1.0)

    torch.manual_seed(cfg.seed)
    network = nn.Sequential(nn.Linear(x.shape[-1], cfg.hidden), nn.ReLU(), nn.Linear(cfg.hidden, 1))
    ranker = Ranker(network, mean, scale, int(usable.sum()))
    inputs = ranker._standardise(x)
    target = torch.as_tensor(positions, dtype=torch.long)
    mask = torch.as_tensor(~filled)
    optimiser = torch.optim.AdamW(
        network.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    for _ in range(cfg.epochs):
        optimiser.zero_grad()
        logits = network(inputs).squeeze(-1).masked_fill(mask, float("-inf"))
        loss = nn.functional.cross_entropy(logits, target)
        loss.backward()  # type: ignore[no-untyped-call]
        optimiser.step()
    network.eval()
    return ranker


def reorder(items: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """``items`` sorted by ``scores``, highest first, with unfilled places kept last."""
    keyed = np.where(items >= 0, scores, -np.inf)
    order = np.argsort(-keyed, axis=1, kind="stable")
    return np.take_along_axis(items, order, axis=1)


def rerank(ranker: Ranker, found: Candidates, stats: Stats) -> np.ndarray:
    """Each user's candidates in the ranker's order."""
    return reorder(found.items, ranker.scores(features(found, stats)))
