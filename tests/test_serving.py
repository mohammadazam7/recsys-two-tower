import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from recsys.data import IdMap
from recsys.index import IndexConfig
from recsys.model import TowerConfig, TwoTower
from recsys.serving import LatencyLog, Recommender, create_app


def interactions() -> pd.DataFrame:
    """Users 10, 20 and 30 over items 100 to 107. Item 103 is the most popular."""
    rows = [
        (10, 100), (10, 103), (10, 104),
        (20, 101), (20, 103), (20, 105), (20, 106),
        (30, 103), (30, 102), (30, 101),
    ]  # fmt: skip
    extra = [(10, 107)]  # every item appears at least once
    frame = pd.DataFrame(rows + extra, columns=["user_id", "item_id"])
    frame["timestamp"] = range(len(frame))
    return frame


@pytest.fixture(scope="module")
def recommender() -> Recommender:
    torch.manual_seed(0)
    frame = interactions()
    ids = IdMap.fit(frame)
    model = TwoTower(TowerConfig(n_users=len(ids.users), n_items=len(ids.items), output_dim=8))
    return Recommender(model, ids, ids.encode(frame))


def test_a_known_user_gets_raw_item_ids_they_have_not_seen(recommender: Recommender) -> None:
    result = recommender.recommend(10, k=4)
    assert result.source == "model" and result.user_id == 10
    assert len(result.items) == 4 and len(set(result.items)) == 4
    assert set(result.items) == {101, 102, 105, 106}  # the four items user 10 has not seen
    assert all(type(item) is int for item in result.items)


def test_the_order_is_the_models_own_scores(recommender: Recommender) -> None:
    model, ids = recommender._model, recommender._ids
    with torch.no_grad():
        scores = (model.user_embeddings(torch.tensor([1])) @ model.item_embeddings().T)[0].numpy()
    expected = [int(ids.items[i]) for i in np.argsort(-scores)]
    assert list(recommender.recommend(20, k=8, exclude_seen=False).items) == expected
    unseen = [item for item in expected if item not in {101, 103, 105, 106}]
    assert list(recommender.recommend(20, k=4).items) == unseen


def test_fewer_items_come_back_when_the_user_has_seen_most_of_the_catalog(
    recommender: Recommender,
) -> None:
    assert len(recommender.recommend(20, k=8).items) == 4


def test_an_unknown_user_gets_the_most_popular_items_and_is_told_so(
    recommender: Recommender,
) -> None:
    result = recommender.recommend(999, k=3)
    assert result.source == "popular"
    assert result.items == (103, 101, 100)  # 3 interactions, then 2, then the lowest ID with 1
    assert recommender.recommend("nobody", k=1).items == (103,)


def test_k_outside_the_catalog_is_refused(recommender: Recommender) -> None:
    with pytest.raises(ValueError, match="between 1 and the 8 items"):
        recommender.recommend(10, k=9)
    with pytest.raises(ValueError):
        recommender.recommend(10, k=0)


def test_a_model_and_an_id_map_from_different_runs_are_refused() -> None:
    frame = interactions()
    ids = IdMap.fit(frame)
    model = TwoTower(TowerConfig(n_users=3, n_items=5, output_dim=8))
    with pytest.raises(ValueError, match="same training run"):
        Recommender(model, ids, ids.encode(frame))


def test_an_approximate_index_can_be_used(recommender: Recommender) -> None:
    frame = interactions()
    ids = IdMap.fit(frame)
    ivf = Recommender(
        recommender._model, ids, ids.encode(frame), IndexConfig("ivf", nlist=2, nprobe=2)
    )
    assert ivf.index_kind == "ivf"
    assert ivf.recommend(30, k=5).items == recommender.recommend(30, k=5).items


def test_the_latency_log_keeps_a_window_and_counts_everything() -> None:
    log = LatencyLog(keep=4)
    assert log.summary() == {
        "requests": 0, "window": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None
    }  # fmt: skip
    for value in (100.0, 1.0, 2.0, 3.0, 4.0):
        log.add(value)
    summary = log.summary()
    assert (summary["requests"], summary["window"]) == (5, 4)
    assert summary["p50_ms"] == pytest.approx(2.5)  # the 100 has left the window
    with pytest.raises(ValueError):
        LatencyLog(keep=0)


def test_the_http_routes(recommender: Recommender) -> None:
    client = TestClient(create_app(recommender, max_k=5))
    assert client.get("/health").json() == {"status": "ok", "users": 3, "items": 8, "index": "flat"}
    assert client.get("/latency").json()["requests"] == 0

    body = client.get("/recommendations/10", params={"k": 4}).json()
    assert body == {
        "user_id": 10,
        "items": list(recommender.recommend(10, k=4).items),
        "source": "model",
    }
    seen_too = client.get("/recommendations/10", params={"k": 5, "exclude_seen": "false"}).json()
    assert seen_too["items"] == list(recommender.recommend(10, k=5, exclude_seen=False).items)
    assert len(client.get("/recommendations/10").json()["items"]) == 4  # default k capped by unseen

    stranger = client.get("/recommendations/someone-new", params={"k": 2}).json()
    assert stranger == {"user_id": "someone-new", "items": [103, 101], "source": "popular"}

    assert client.get("/recommendations/10", params={"k": 6}).status_code == 422
    assert client.get("/recommendations/10", params={"k": 0}).status_code == 422
    assert client.get("/recommendations/10", params={"k": "many"}).status_code == 422

    latency = client.get("/latency").json()
    assert latency["requests"] == 4  # refused requests are not timed
    assert 0 < latency["p50_ms"] <= latency["p95_ms"] <= latency["p99_ms"]
