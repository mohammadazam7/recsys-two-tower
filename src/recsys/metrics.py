"""Ranking metrics for a list of recommended items per user.

Recall@k asks whether a relevant item is anywhere in the top k. The metrics here also
ask where: a relevant item in first place is worth more than one in tenth place.

- NDCG@k gives a relevant item at rank r the gain 1 / log2(r + 1), sums over the top k
  and divides by the best sum possible for that user, so 1.0 is a perfect order.
- AP@k is the mean of precision at each rank where a relevant item appears; MAP@k is
  its mean over users.
- MRR@k is 1 / rank of the first relevant item, or 0 when there is none in the top k.

With one relevant item per user, as in leave-one-out evaluation, AP@k and MRR@k are the
same number and NDCG@k is 1 / log2(rank + 1).

Item id -1 marks an unfilled place and is never relevant.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np

Relevant = Sequence[Collection[int]]


def _check(ranked: np.ndarray, relevant: Relevant, k: int) -> np.ndarray:
    lists = np.asarray(ranked)
    if lists.ndim != 2 or lists.shape[0] == 0:
        raise ValueError("ranked must be a non-empty matrix of item ids, one row per user")
    if len(relevant) != lists.shape[0]:
        raise ValueError("need one collection of relevant items per user")
    if not 1 <= k <= lists.shape[1]:
        raise ValueError(f"k must be between 1 and the list length {lists.shape[1]}")
    return lists[:, :k]


def as_relevant(targets: Sequence[int] | np.ndarray) -> list[set[int]]:
    """One held-out item per user, in the form the metrics take."""
    return [{int(t)} for t in targets]


def ndcg_values(ranked: np.ndarray, relevant: Relevant, k: int) -> np.ndarray:
    """NDCG@k for each user."""
    top = _check(ranked, relevant, k)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    values = np.zeros(len(top))
    for u, (row, wanted) in enumerate(zip(top, relevant, strict=True)):
        if not wanted:
            continue  # a user with nothing relevant scores 0
        gains = np.array([item != -1 and int(item) in wanted for item in row], dtype=float)
        ideal = discounts[: min(len(wanted), k)].sum()
        values[u] = (gains * discounts).sum() / ideal
    return values


def ap_values(ranked: np.ndarray, relevant: Relevant, k: int) -> np.ndarray:
    """Average precision at k for each user."""
    top = _check(ranked, relevant, k)
    values = np.zeros(len(top))
    for u, (row, wanted) in enumerate(zip(top, relevant, strict=True)):
        if not wanted:
            continue
        hits, precision_sum = 0, 0.0
        for position, item in enumerate(row, start=1):
            if item != -1 and int(item) in wanted:
                hits += 1
                precision_sum += hits / position
        values[u] = precision_sum / min(len(wanted), k)
    return values


def rr_values(ranked: np.ndarray, relevant: Relevant, k: int) -> np.ndarray:
    """Reciprocal rank of the first relevant item in the top k for each user."""
    top = _check(ranked, relevant, k)
    values = np.zeros(len(top))
    for u, (row, wanted) in enumerate(zip(top, relevant, strict=True)):
        for position, item in enumerate(row, start=1):
            if item != -1 and int(item) in wanted:
                values[u] = 1.0 / position
                break
    return values


def recall_values(ranked: np.ndarray, relevant: Relevant, k: int) -> np.ndarray:
    """The share of each user's relevant items found in the top k."""
    top = _check(ranked, relevant, k)
    values = np.zeros(len(top))
    for u, (row, wanted) in enumerate(zip(top, relevant, strict=True)):
        if wanted:
            values[u] = len({int(i) for i in row if i != -1} & set(wanted)) / len(wanted)
    return values


def ndcg_at_k(ranked: np.ndarray, relevant: Relevant, k: int) -> float:
    return float(ndcg_values(ranked, relevant, k).mean())


def map_at_k(ranked: np.ndarray, relevant: Relevant, k: int) -> float:
    return float(ap_values(ranked, relevant, k).mean())


def mrr_at_k(ranked: np.ndarray, relevant: Relevant, k: int) -> float:
    return float(rr_values(ranked, relevant, k).mean())


def recall_at_k(ranked: np.ndarray, relevant: Relevant, k: int) -> float:
    return float(recall_values(ranked, relevant, k).mean())


def paired_difference(
    a: np.ndarray, b: np.ndarray, *, resamples: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """The mean of ``a - b`` over users with a 95% bootstrap interval.

    Both orderings are scored on the same users, so the comparison resamples users and
    keeps each user's two scores together. An interval that includes 0 means the
    difference could be an accident of which users were in the test set.
    """
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("need two non-empty arrays of per-user values of the same length")
    difference = a - b
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(difference), size=(resamples, len(difference)))
    means = difference[picks].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(difference.mean()), float(low), float(high)


def catalog_coverage(ranked: np.ndarray, n_items: int, k: int) -> float:
    """Share of the catalogue that appears in at least one user's top k.

    Accuracy metrics can rise while every user is shown the same few hundred items;
    a popularity list has the lowest coverage possible, k items out of the whole
    catalogue. Unfilled places (-1) are ignored.
    """
    if n_items <= 0:
        raise ValueError("n_items must be positive")
    lists = np.asarray(ranked)
    if lists.ndim != 2 or lists.shape[0] == 0:
        raise ValueError("ranked must be a non-empty matrix of item ids, one row per user")
    if k <= 0:
        raise ValueError("k must be positive")
    top = lists[:, :k]
    shown = np.unique(top[top >= 0])
    if shown.size and shown.max() >= n_items:
        raise ValueError(f"item id {int(shown.max())} is outside a catalogue of {n_items}")
    return float(shown.size / n_items)


def exposure_gini(ranked: np.ndarray, n_items: int, k: int) -> float:
    """How unevenly top-k places are spread over the catalogue, from 0 to almost 1.

    Counts how often each item is shown across all users' top k and returns the Gini
    coefficient of those counts, items never shown included. 0 means every item is
    shown equally often; a value near 1 means a few items take nearly every place.
    """
    if n_items <= 0:
        raise ValueError("n_items must be positive")
    lists = np.asarray(ranked)
    if lists.ndim != 2 or lists.shape[0] == 0:
        raise ValueError("ranked must be a non-empty matrix of item ids, one row per user")
    if k <= 0:
        raise ValueError("k must be positive")
    top = lists[:, :k]
    items = top[top >= 0]
    if items.size and items.max() >= n_items:
        raise ValueError(f"item id {int(items.max())} is outside a catalogue of {n_items}")
    counts = np.sort(np.bincount(items, minlength=n_items)).astype(float)
    total = counts.sum()
    if total == 0:
        return 0.0
    ranks = np.arange(1, n_items + 1)
    return float((2 * (ranks * counts).sum()) / (n_items * total) - (n_items + 1) / n_items)


def mean_popularity_percentile(ranked: np.ndarray, item_counts: np.ndarray, k: int) -> float:
    """How mainstream the shown items are, from 0 (rarest) to 1 (most popular).

    Each item gets the share of the catalogue that is less popular than it, by
    ``item_counts`` (training interactions per item, ties sharing the average); the
    result is the mean over every filled top-k place. A popularity list scores close to
    1; a model that surfaces long-tail items scores lower. Unfilled places (-1) are
    ignored.
    """
    counts = np.asarray(item_counts, dtype=float)
    if counts.ndim != 1 or counts.size == 0:
        raise ValueError("item_counts must be a non-empty vector, one count per item")
    lists = np.asarray(ranked)
    if lists.ndim != 2 or lists.shape[0] == 0:
        raise ValueError("ranked must be a non-empty matrix of item ids, one row per user")
    if k <= 0:
        raise ValueError("k must be positive")
    top = lists[:, :k]
    items = top[top >= 0]
    if items.size == 0:
        raise ValueError("no filled places to score")
    if items.max() >= counts.size:
        raise ValueError(f"item id {int(items.max())} is outside a catalogue of {counts.size}")
    order = counts.argsort(kind="stable")
    ranks = np.empty(counts.size)
    ranks[order] = np.arange(counts.size)
    # Average rank among ties, so equally popular items get the same value.
    for value in np.unique(counts):
        tied = counts == value
        ranks[tied] = ranks[tied].mean()
    percentile = ranks / max(counts.size - 1, 1)
    return float(percentile[items].mean())


def mean_overlap(first: np.ndarray, second: np.ndarray, k: int) -> float:
    """Mean share of each user's top k that two rankings have in common, from 0 to 1.

    Two models with similar accuracy can still show users different items; this says
    how different. Both matrices hold one row per user in the same order. Unfilled
    places (-1) do not count as shared, and the share is over k, so short lists lower
    it.
    """
    a, b = np.asarray(first), np.asarray(second)
    if a.ndim != 2 or a.shape[0] == 0 or b.shape[0] != a.shape[0]:
        raise ValueError("both rankings need one row per user, for the same users")
    if k <= 0:
        raise ValueError("k must be positive")
    shares = [
        len({int(i) for i in x[:k] if i >= 0} & {int(i) for i in y[:k] if i >= 0}) / k
        for x, y in zip(a, b, strict=True)
    ]
    return float(np.mean(shares))
