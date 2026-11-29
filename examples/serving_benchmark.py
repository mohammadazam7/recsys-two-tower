"""Measure what one recommendation request costs, in the process and over HTTP.

Usage: python examples/serving_benchmark.py [--items 20000] [--users 4000] [--requests 2000]

A two-tower model is trained on the synthetic dataset and served three ways, one request
at a time from one client:

1. ``Recommender.recommend`` called directly: the user tower, the index search and the
   filter for seen items.
2. The same call as timed inside the HTTP route (what ``/latency`` reports).
3. The whole request as the client sees it, against a uvicorn server on localhost:
   HTTP parsing, routing, validation and JSON on top of 2.

One in ten requests is for a user the model has not seen, to include the fallback.
After training, torch and FAISS are each limited to one thread: a single small query
gains nothing from more, and two thread pools competing for the same cores made the
direct call many times slower than the same call inside the server.
"""

from __future__ import annotations

import argparse
import threading
import time

import faiss
import httpx
import numpy as np
import torch
import uvicorn

from recsys.data import IdMap, temporal_split
from recsys.datasets import synthetic_interactions
from recsys.index import IndexConfig
from recsys.model import TowerConfig
from recsys.serving import Recommender, create_app
from recsys.train import TrainConfig, fit


def percentiles(milliseconds: list[float]) -> str:
    p50, p95, p99 = np.percentile(milliseconds, [50, 95, 99])
    return f"{p50:.2f} | {p95:.2f} | {p99:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=20000)
    parser.add_argument("--users", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    frame = synthetic_interactions(n_users=args.users, n_items=args.items, seed=1)
    ids = IdMap.fit(frame)
    split = temporal_split(ids.encode(frame))
    tower = TowerConfig(n_users=len(ids.users), n_items=len(ids.items), output_dim=32)
    model, _ = fit(split.train, tower, TrainConfig(epochs=args.epochs, seed=0))
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)

    rng = np.random.default_rng(0)
    known = rng.choice(np.asarray(ids.users), size=args.requests)
    users = [int(u) if i % 10 else -1 - i for i, u in enumerate(known)]  # negatives are unknown

    print(f"{len(ids.items)} items, {len(ids.users)} users, {args.requests} requests, k={args.k}")
    print("| Index | Where it is timed | p50 ms | p95 ms | p99 ms |")
    print("|---|---|---|---|---|")
    for label, config in (
        ("flat (exact)", IndexConfig()),
        ("IVF, nprobe 4", IndexConfig("ivf", nlist=128, nprobe=4)),
    ):
        recommender = Recommender(model, ids, split.train, config)
        for user in users[:200]:
            recommender.recommend(user, args.k)  # warm up
        direct = []
        for user in users:
            started = time.perf_counter()
            recommender.recommend(user, args.k)
            direct.append((time.perf_counter() - started) * 1000)
        print(f"| {label} | direct call | {percentiles(direct)} |")

        server = uvicorn.Server(
            uvicorn.Config(create_app(recommender), port=args.port, log_level="error")
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(0.01)
        seen_by_client = []
        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}") as client:
            for user in users[:200]:
                client.get(f"/recommendations/{user}", params={"k": args.k})
            warm = client.get("/latency").json()["requests"]
            for user in users:
                started = time.perf_counter()
                response = client.get(f"/recommendations/{user}", params={"k": args.k})
                seen_by_client.append((time.perf_counter() - started) * 1000)
                response.raise_for_status()
            inside = client.get("/latency").json()
        assert inside["requests"] == warm + len(users)
        print(
            f"| {label} | inside the route | {inside['p50_ms']:.2f} | {inside['p95_ms']:.2f} "
            f"| {inside['p99_ms']:.2f} |"
        )
        print(f"| {label} | whole HTTP request | {percentiles(seen_by_client)} |")
        server.should_exit = True
        thread.join()


if __name__ == "__main__":
    main()
