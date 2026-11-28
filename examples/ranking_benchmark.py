"""Does a ranking stage improve on retrieval order? Measured on synthetic data.

Usage: python examples/ranking_benchmark.py [--users 8000] [--items 2000]

A two-tower model is trained on the training interactions. For every user with held-out
interactions, 100 unseen candidates are retrieved. The ranker is fitted on each user's
validation item and scored on their later test item, against two other orderings of the
same candidates: the retrieval order, and item popularity alone. Differences come with a
95% interval from a paired bootstrap over users.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from recsys.data import IdMap, temporal_split
from recsys.datasets import synthetic_interactions
from recsys.index import ItemIndex
from recsys.metrics import (
    ap_values,
    as_relevant,
    ndcg_values,
    paired_difference,
    recall_at_k,
    recall_values,
)
from recsys.model import TowerConfig, TwoTower
from recsys.ranking import (
    Candidates,
    candidates,
    features,
    fit_ranker,
    interaction_stats,
    reorder,
    rerank,
)
from recsys.train import TrainConfig, fit


def seen_items(frames: list[pd.DataFrame], users: np.ndarray) -> list[set[int]]:
    seen: dict[int, set[int]] = {}
    for frame in frames:
        for user, item in zip(frame["user_idx"], frame["item_idx"], strict=True):
            seen.setdefault(int(user), set()).add(int(item))
    return [seen.get(int(user), set()) for user in users]


def retrieve_for(
    model: TwoTower, index: ItemIndex, held_out: pd.DataFrame, history: list[pd.DataFrame], n: int
) -> tuple[Candidates, np.ndarray]:
    users = held_out["user_idx"].to_numpy(copy=True)
    found = candidates(model, index, users, seen_items(history, users), n)
    return found, held_out["item_idx"].to_numpy(copy=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--users", type=int, default=8000)
    parser.add_argument("--items", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    frame = synthetic_interactions(n_users=args.users, n_items=args.items, seed=1)
    ids = IdMap.fit(frame)
    split = temporal_split(ids.encode(frame))
    n_users, n_items = len(ids.users), len(ids.items)
    tower = TowerConfig(n_users=n_users, n_items=n_items, output_dim=32)
    model, _ = fit(split.train, tower, TrainConfig(epochs=args.epochs, seed=0))
    with torch.no_grad():
        index = ItemIndex(model.item_embeddings().numpy())
    stats = interaction_stats(split.train, n_users, n_items)

    validation, validation_targets = retrieve_for(
        model, index, split.validation, [split.train], args.candidates
    )
    test, test_targets = retrieve_for(
        model, index, split.test, [split.train, split.validation], args.candidates
    )
    ranker = fit_ranker(
        features(validation, stats),
        validation.position_of(validation_targets),
        validation.items >= 0,
    )

    relevant = as_relevant(test_targets)
    popularity = stats.item_count[np.where(test.items >= 0, test.items, 0)]
    orders = {
        "retrieval order": test.items,
        "popularity only": reorder(test.items, popularity),
        "ranker": rerank(ranker, test, stats),
    }
    k = args.k
    print(f"{len(test_targets)} test users, {n_items} items, {args.candidates} candidates each")
    print(
        f"candidate recall@{args.candidates}: "
        f"{recall_at_k(test.items, relevant, args.candidates):.3f} (the ceiling for any reordering)"
    )
    print(f"ranker fitted on {ranker.trained_on} validation users whose item was retrieved\n")
    print(f"| Order of the candidates | recall@{k} | NDCG@{k} | MAP@{k} |")
    print("|---|---|---|---|")
    values = {
        name: (
            recall_values(o, relevant, k),
            ndcg_values(o, relevant, k),
            ap_values(o, relevant, k),
        )
        for name, o in orders.items()
    }
    for name, (recall, ndcg, ap) in values.items():
        print(f"| {name} | {recall.mean():.3f} | {ndcg.mean():.3f} | {ap.mean():.3f} |")
    print()
    base = values["retrieval order"]
    for name in ("popularity only", "ranker"):
        mean, low, high = paired_difference(values[name][1], base[1])
        interval = f"95% interval {low:+.4f} to {high:+.4f}"
        print(f"NDCG@{k}, {name} minus retrieval order: {mean:+.4f} ({interval})")


if __name__ == "__main__":
    main()
