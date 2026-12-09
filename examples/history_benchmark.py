"""When is the model worth more than the popularity fallback? By length of history.

Usage: python examples/history_benchmark.py [--users 2000] [--items 400]

The service falls back to the most popular items for users it has never seen. This
asks the neighbouring question: for users it has seen, how much history does the model
need before it beats that fallback? Users in the validation split are grouped by how
many interactions they had in training (in quarters), and for each group the share
whose held-out item is in the top k is compared for the model and for popularity. Both leave out the
items the user already interacted with. Each group's difference comes with a paired
bootstrap interval.
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import torch

from recsys.data import IdMap, temporal_split
from recsys.datasets import synthetic_interactions
from recsys.index import IndexConfig, ItemIndex, retrieve
from recsys.metrics import (
    catalog_coverage,
    exposure_gini,
    mean_popularity_percentile,
    paired_difference,
)
from recsys.model import TowerConfig
from recsys.train import TrainConfig, fit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=2000)
    parser.add_argument("--items", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--k", type=int, default=20)
    args = parser.parse_args()

    frame = synthetic_interactions(n_users=args.users, n_items=args.items, seed=1)
    ids = IdMap.fit(frame)
    split = temporal_split(ids.encode(frame))
    tower = TowerConfig(n_users=len(ids.users), n_items=len(ids.items), output_dim=16)
    model, _ = fit(split.train, tower, TrainConfig(epochs=args.epochs, seed=0))

    seen: dict[int, set[int]] = {}
    for user, item in zip(split.train["user_idx"], split.train["item_idx"], strict=True):
        seen.setdefault(int(user), set()).add(int(item))
    users = split.validation["user_idx"].to_numpy(copy=True)
    targets = split.validation["item_idx"].to_numpy()
    history = np.array([len(seen.get(int(u), ())) for u in users])

    with torch.no_grad():
        queries = model.user_embeddings(torch.as_tensor(users)).numpy()
        items = model.item_embeddings().numpy()
    found = retrieve(
        ItemIndex(items, IndexConfig()), queries, args.k, [seen.get(int(u), set()) for u in users]
    )
    model_hit = np.array([t in row for row, t in zip(found, targets, strict=True)], dtype=float)

    counts = np.bincount(split.train["item_idx"].to_numpy(), minlength=len(ids.items))
    order = np.lexsort((np.arange(len(counts)), -counts))
    popular_hit = np.zeros(len(users))
    popular_top: list[list[int]] = []
    for i, (user, target) in enumerate(zip(users, targets, strict=True)):
        skip = seen.get(int(user), set())
        top = [int(item) for item in order[: args.k + len(skip)] if int(item) not in skip][: args.k]
        popular_top.append(top)
        popular_hit[i] = float(int(target) in top)

    model_sets = [set(map(int, row)) for row in found]
    overlap = np.mean([len(m & set(popular_top[i])) / args.k for i, m in enumerate(model_sets)])
    print(
        f"{len(users):,} users, {len(ids.items):,} items, hit rate at {args.k}; the model's "
        f"top {args.k} shares {overlap:.0%} of its items with popularity's"
    )
    print("| Interactions in training | Users | Model | Popularity | Model minus popularity |")
    print("|---|---|---|---|---|")
    edges = np.quantile(history, [0, 0.25, 0.5, 0.75, 1.0])
    for low, high in itertools.pairwise(edges):
        last = high == edges[-1]
        chosen = (history >= low) & ((history <= high) if last else (history < high))
        if not chosen.any():
            continue
        top_seen = int(history[chosen].max())
        mean, lower, upper = paired_difference(model_hit[chosen], popular_hit[chosen], seed=0)
        print(
            f"| {int(low)} to {top_seen} | {int(chosen.sum()):,} "
            f"| {model_hit[chosen].mean():.3f} | {popular_hit[chosen].mean():.3f} "
            f"| {mean:+.3f} ({lower:+.3f} to {upper:+.3f}) |"
        )
    mean, lower, upper = paired_difference(model_hit, popular_hit, seed=0)
    print(
        f"| all | {len(users):,} | {model_hit.mean():.3f} | {popular_hit.mean():.3f} "
        f"| {mean:+.3f} ({lower:+.3f} to {upper:+.3f}) |"
    )

    n_items = len(ids.items)
    model_ranked = np.array([list(row) for row in found])
    popular_ranked = np.array(popular_top)
    for name, ranked in (("model", model_ranked), ("popularity", popular_ranked)):
        print(
            f"{name}: catalogue coverage {catalog_coverage(ranked, n_items, args.k):.0%}, "
            f"exposure Gini {exposure_gini(ranked, n_items, args.k):.2f}, "
            f"mean popularity percentile {mean_popularity_percentile(ranked, counts, args.k):.2f}"
        )


if __name__ == "__main__":
    main()
