"""Serve top-k recommendations over HTTP, and measure what a request costs.

Two layers, so that the part worth testing does not need a web server:

- :class:`Recommender` holds what a request needs in memory: the user tower, an item index
  built once at start, the raw IDs behind the dense indices, and what each user has
  already interacted with. ``recommend`` maps a raw user ID to raw item IDs.
- :func:`create_app` wraps it in a FastAPI application with three routes:
  ``/recommendations/{user_id}``, ``/health`` and ``/latency``.

A user the model was not trained on has no embedding. The service does not fail for
them: it returns the most popular items and says so in the response (``"source":
"popular"``), because a caller that cannot tell a personal list from a fallback cannot
measure either.

Latency is recorded inside the route, around the recommendation only, and reported as
percentiles over the most recent requests. It leaves out the network and the JSON
encoding, which ``examples/serving_benchmark.py`` measures from the client side.

``save_bundle`` and ``load_bundle`` move a trained model between the process that trained
it and the one that serves it, as one folder.

FastAPI is an optional dependency (``pip install recsys-two-tower[serve]``); importing
this module does not need it, only ``create_app`` does.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch

from recsys.data import IdMap
from recsys.index import IndexConfig, ItemIndex, retrieve
from recsys.model import TwoTower
from recsys.model import load as load_model
from recsys.model import save as save_model

if TYPE_CHECKING:
    from fastapi import FastAPI

PERSONAL, POPULAR = "model", "popular"


@dataclass(frozen=True)
class Recommendation:
    user_id: Hashable
    items: tuple[Hashable, ...]  # raw item IDs, best first
    source: str  # "model" for a known user, "popular" for one the model has not seen


class Recommender:
    """Everything a request needs, built once.

    ``train`` is the encoded training frame (``user_idx`` and ``item_idx`` columns); it
    gives the items to leave out for each user and the popularity order for the fallback.
    """

    def __init__(
        self,
        model: TwoTower,
        ids: IdMap,
        train: pd.DataFrame,
        index: IndexConfig | None = None,
    ) -> None:
        self._model = model.eval()
        self._ids = ids
        with torch.no_grad():
            items = model.item_embeddings().numpy()
        if len(items) != len(ids.items):
            raise ValueError(
                f"the model has {len(items)} items and the ID map {len(ids.items)}; "
                "they must come from the same training run"
            )
        self._index = ItemIndex(items, index)
        self._seen: dict[int, set[int]] = {}
        for user, item in zip(train["user_idx"], train["item_idx"], strict=True):
            self._seen.setdefault(int(user), set()).add(int(item))
        counts = np.bincount(train["item_idx"].to_numpy(), minlength=len(items))
        # Most interactions first; ties by item index so the order is stable.
        self._popular = np.lexsort((np.arange(len(items)), -counts))
        self._user_position: Mapping[Hashable, int] = {
            user: position for position, user in enumerate(ids.users)
        }

    @property
    def users(self) -> int:
        return len(self._ids.users)

    @property
    def items(self) -> int:
        return int(self._index.size)

    @property
    def index_kind(self) -> str:
        return str(self._index.config.kind)

    def _raw(self, found: Sequence[int] | np.ndarray) -> tuple[Hashable, ...]:
        return tuple(_plain(self._ids.items[int(i)]) for i in found if i >= 0)

    def recommend(
        self, user_id: Hashable, k: int = 10, *, exclude_seen: bool = True
    ) -> Recommendation:
        if not 1 <= k <= self.items:
            raise ValueError(f"k must be between 1 and the {self.items} items in the catalog")
        position = self._user_position.get(user_id)
        if position is None:
            return Recommendation(user_id, self._raw(self._popular[:k]), POPULAR)
        with torch.no_grad():
            query = self._model.user_embeddings(torch.as_tensor([position])).numpy()
        skip: Collection[int] = self._seen.get(position, set()) if exclude_seen else set()
        found = retrieve(self._index, query, k, [skip])[0]
        return Recommendation(user_id, self._raw(found), PERSONAL)


def recommend_many(
    recommender: Recommender,
    user_ids: Sequence[Hashable],
    k: int = 10,
    *,
    exclude_seen: bool = True,
) -> list[Recommendation]:
    """Recommendations for several users, in the order asked.

    Known users share one pass through the user tower and one index search, which is
    what a caller scoring a page of users wants. Each result is identical to what
    ``Recommender.recommend`` returns for that user alone; unknown users get the
    popularity fallback as usual.
    """
    if not 1 <= k <= recommender.items:
        raise ValueError(f"k must be between 1 and the {recommender.items} items in the catalog")
    positions = [recommender._user_position.get(user) for user in user_ids]
    known = [p for p in positions if p is not None]
    found: dict[int, tuple[Hashable, ...]] = {}
    if known:
        unique = sorted(set(known))
        with torch.no_grad():
            queries = recommender._model.user_embeddings(torch.as_tensor(unique)).numpy()
        skips: list[Collection[int]] = [
            recommender._seen.get(p, set()) if exclude_seen else set() for p in unique
        ]
        rows = retrieve(recommender._index, queries, k, skips)
        found = {p: recommender._raw(row) for p, row in zip(unique, rows, strict=True)}
    popular = recommender._raw(recommender._popular[:k])
    return [
        Recommendation(user, popular, POPULAR)
        if position is None
        else Recommendation(user, found[position], PERSONAL)
        for user, position in zip(user_ids, positions, strict=True)
    ]


MODEL_FILE, IDS_FILE, SEEN_FILE = "model.pt", "ids.json", "interactions.npz"
BUNDLE_ENV = "RECSYS_BUNDLE"


class BundleError(ValueError):
    """A folder does not hold a complete, consistent bundle."""


def save_bundle(directory: Path, model: TwoTower, ids: IdMap, train: pd.DataFrame) -> Path:
    """Write everything a server needs to start into one folder: the model, the raw IDs
    in index order, and the training interactions as two integer arrays. Nothing in it
    is pickled, so loading a bundle cannot run code."""
    directory.mkdir(parents=True, exist_ok=True)
    save_model(model, str(directory / MODEL_FILE))
    raw = {
        "users": [_plain(u) for u in ids.users],
        "items": [_plain(i) for i in ids.items],
    }
    (directory / IDS_FILE).write_text(json.dumps(raw), encoding="utf-8")
    np.savez_compressed(
        directory / SEEN_FILE,
        user_idx=train["user_idx"].to_numpy(dtype=np.int64),
        item_idx=train["item_idx"].to_numpy(dtype=np.int64),
    )
    return directory


def load_bundle(directory: Path, index: IndexConfig | None = None) -> Recommender:
    """A :class:`Recommender` from a folder written by :func:`save_bundle`."""
    missing = [n for n in (MODEL_FILE, IDS_FILE, SEEN_FILE) if not (directory / n).is_file()]
    if missing:
        raise BundleError(f"{directory} is not a bundle: {', '.join(missing)} missing")
    model, _ = load_model(str(directory / MODEL_FILE))
    try:
        raw = json.loads((directory / IDS_FILE).read_text(encoding="utf-8"))
        ids = IdMap(users=pd.Index(raw["users"]), items=pd.Index(raw["items"]))
        with np.load(directory / SEEN_FILE, allow_pickle=False) as arrays:
            train = pd.DataFrame({"user_idx": arrays["user_idx"], "item_idx": arrays["item_idx"]})
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as err:
        raise BundleError(f"{directory} holds a damaged bundle: {err!r}") from None
    if len(train) and (
        train["user_idx"].max() >= len(ids.users) or train["item_idx"].max() >= len(ids.items)
    ):
        raise BundleError(f"{directory}: the interactions name users or items the ID map lacks")
    try:
        return Recommender(model, ids, train, index)
    except ValueError as err:
        raise BundleError(f"{directory}: {err}") from None


def app_from_env() -> FastAPI:
    """The application for the bundle named by ``RECSYS_BUNDLE``. This is the factory a
    server process starts from: ``uvicorn recsys.serving:app_from_env --factory``."""
    location = os.environ.get(BUNDLE_ENV)
    if not location:
        raise BundleError(f"set {BUNDLE_ENV} to a folder written by save_bundle")
    return create_app(load_bundle(Path(location)))


def _plain(value: object) -> Hashable:
    """A numpy scalar as the Python value JSON can carry."""
    plain: Hashable = value.item() if isinstance(value, np.generic) else value
    return plain


class LatencyLog:
    """Durations of the most recent requests, in milliseconds."""

    def __init__(self, keep: int = 10_000) -> None:
        if keep < 1:
            raise ValueError("keep must be at least 1")
        self._recent: deque[float] = deque(maxlen=keep)
        self.requests = 0

    def add(self, milliseconds: float) -> None:
        self._recent.append(milliseconds)
        self.requests += 1

    def summary(self) -> dict[str, float | int | None]:
        values = np.array(self._recent)
        some = len(values) > 0
        return {
            "requests": self.requests,
            "window": len(values),
            "p50_ms": float(np.percentile(values, 50)) if some else None,
            "p95_ms": float(np.percentile(values, 95)) if some else None,
            "p99_ms": float(np.percentile(values, 99)) if some else None,
        }


def create_app(recommender: Recommender, *, max_k: int = 100, max_users: int = 256) -> FastAPI:
    """The HTTP application. User IDs arrive as text; ``user_id`` is tried as an integer
    first, because that is what every dataset this project loads uses."""
    from fastapi import Body, FastAPI, HTTPException, Query

    app = FastAPI(title="recsys-two-tower", docs_url=None, redoc_url=None)
    log = LatencyLog()
    served = {PERSONAL: 0, POPULAR: 0}  # results by where they came from
    limit = min(max_k, recommender.items)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "users": recommender.users,
            "items": recommender.items,
            "index": recommender.index_kind,
        }

    @app.get("/recommendations/{user_id}")
    def recommendations(
        user_id: str,
        k: int | None = Query(None, ge=1),
        exclude_seen: bool = True,
    ) -> dict[str, Any]:
        k = min(10, limit) if k is None else k
        if k > limit:
            raise HTTPException(status_code=422, detail=f"k must be at most {limit}")
        key: Hashable = int(user_id) if user_id.lstrip("-").isdigit() else user_id
        started = time.perf_counter()
        result = recommender.recommend(key, k, exclude_seen=exclude_seen)
        log.add((time.perf_counter() - started) * 1000)
        served[result.source] += 1
        return {"user_id": result.user_id, "items": list(result.items), "source": result.source}

    @app.post("/recommendations")
    def batch(body: dict[str, Any] = Body(...)) -> dict[str, Any]:  # noqa: B008
        users = body.get("user_ids")
        k = body.get("k", min(10, limit))
        exclude = body.get("exclude_seen", True)
        if not isinstance(users, list) or not users or len(users) > max_users:
            raise HTTPException(422, f"user_ids must be a list of 1 to {max_users} IDs")
        if not all(isinstance(u, int | str) and not isinstance(u, bool) for u in users):
            raise HTTPException(422, "each user ID must be a number or a string")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= limit:
            raise HTTPException(422, f"k must be a whole number from 1 to {limit}")
        if not isinstance(exclude, bool):
            raise HTTPException(422, "exclude_seen must be true or false")
        started = time.perf_counter()
        results = recommend_many(recommender, users, k, exclude_seen=exclude)
        log.add((time.perf_counter() - started) * 1000)
        for result in results:
            served[result.source] += 1
        return {
            "results": [
                {"user_id": r.user_id, "items": list(r.items), "source": r.source} for r in results
            ]
        }

    @app.get("/latency")
    def latency() -> dict[str, float | int | None]:
        total = served[PERSONAL] + served[POPULAR]
        return {
            **log.summary(),
            "model_results": served[PERSONAL],
            "popular_results": served[POPULAR],
            # The share of results that were the fallback and not a recommendation. A
            # service can be fast and healthy while most of its users are unknown to it.
            "popular_share": served[POPULAR] / total if total else None,
        }

    return app
