from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from recsys.data import IdMap
from recsys.index import IndexConfig
from recsys.model import TowerConfig, TwoTower
from recsys.serving import (
    BundleError,
    LatencyLog,
    Recommender,
    app_from_env,
    create_app,
    load_bundle,
    save_bundle,
)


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


def test_a_bundle_round_trip_serves_the_same_recommendations(
    recommender: Recommender, tmp_path: Path
) -> None:
    frame = interactions()
    ids = IdMap.fit(frame)
    folder = save_bundle(tmp_path / "bundle", recommender._model, ids, ids.encode(frame))
    assert sorted(p.name for p in folder.iterdir()) == ["ids.json", "interactions.npz", "model.pt"]
    loaded = load_bundle(folder)
    assert (loaded.users, loaded.items) == (3, 8)
    for user in (10, 20, 30, 999):
        assert loaded.recommend(user, k=4) == recommender.recommend(user, k=4)
    assert loaded.recommend(20, k=8, exclude_seen=False) == recommender.recommend(
        20, k=8, exclude_seen=False
    )
    assert load_bundle(folder, IndexConfig("ivf", nlist=2, nprobe=2)).index_kind == "ivf"


def test_text_ids_survive_the_round_trip(tmp_path: Path) -> None:
    frame = interactions()
    frame["user_id"] = "u" + frame["user_id"].astype(str)
    frame["item_id"] = "sku-" + frame["item_id"].astype(str)
    ids = IdMap.fit(frame)
    torch.manual_seed(1)
    model = TwoTower(TowerConfig(n_users=3, n_items=8, output_dim=8))
    before = Recommender(model, ids, ids.encode(frame))
    after = load_bundle(save_bundle(tmp_path, model, ids, ids.encode(frame)))
    assert after.recommend("u10", k=3) == before.recommend("u10", k=3)
    assert after.recommend("u10", k=3).source == "model"
    assert all(str(item).startswith("sku-") for item in after.recommend("u10", k=3).items)


def test_incomplete_and_inconsistent_bundles_are_refused(
    recommender: Recommender, tmp_path: Path
) -> None:
    frame = interactions()
    ids = IdMap.fit(frame)
    folder = save_bundle(tmp_path / "b", recommender._model, ids, ids.encode(frame))
    with pytest.raises(BundleError, match=r"ids\.json, interactions\.npz missing"):
        (tmp_path / "half").mkdir()
        (tmp_path / "half" / "model.pt").write_bytes((folder / "model.pt").read_bytes())
        load_bundle(tmp_path / "half")
    (folder / "ids.json").write_text('{"users": [10, 20, 30], "items": [100, 101]}')
    with pytest.raises(BundleError, match="users or items the ID map lacks"):
        load_bundle(folder)
    (folder / "ids.json").write_text("not json")
    with pytest.raises(BundleError, match="damaged bundle"):
        load_bundle(folder)


def test_the_app_factory_reads_the_bundle_named_in_the_environment(
    recommender: Recommender, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = interactions()
    ids = IdMap.fit(frame)
    save_bundle(tmp_path, recommender._model, ids, ids.encode(frame))
    monkeypatch.delenv("RECSYS_BUNDLE", raising=False)
    with pytest.raises(BundleError, match="set RECSYS_BUNDLE"):
        app_from_env()
    monkeypatch.setenv("RECSYS_BUNDLE", str(tmp_path))
    client = TestClient(app_from_env())
    assert client.get("/health").json()["items"] == 8
    assert client.get("/recommendations/10", params={"k": 4}).json()["items"] == list(
        recommender.recommend(10, k=4).items
    )


def test_many_users_get_exactly_what_each_would_get_alone(recommender: Recommender) -> None:
    from recsys.serving import recommend_many

    users = [30, 999, 10, 20, 10, "nobody"]
    for exclude in (True, False):
        many = recommend_many(recommender, users, k=4, exclude_seen=exclude)
        assert many == [recommender.recommend(u, k=4, exclude_seen=exclude) for u in users]
    assert [r.source for r in recommend_many(recommender, users, k=2)] == [
        "model", "popular", "model", "model", "model", "popular"
    ]  # fmt: skip
    assert recommend_many(recommender, [], k=3) == []
    with pytest.raises(ValueError, match="between 1 and the 8 items"):
        recommend_many(recommender, [10], k=9)


def test_the_batch_route(recommender: Recommender) -> None:
    client = TestClient(create_app(recommender, max_k=5, max_users=3))
    reply = client.post("/recommendations", json={"user_ids": [10, "someone-new", 20], "k": 3})
    assert reply.status_code == 200
    assert reply.json()["results"] == [
        {"user_id": 10, "items": list(recommender.recommend(10, k=3).items), "source": "model"},
        {"user_id": "someone-new", "items": [103, 101, 100], "source": "popular"},
        {"user_id": 20, "items": list(recommender.recommend(20, k=3).items), "source": "model"},
    ]
    seen_too = client.post(
        "/recommendations", json={"user_ids": [10], "k": 5, "exclude_seen": False}
    ).json()
    assert seen_too["results"][0]["items"] == list(
        recommender.recommend(10, k=5, exclude_seen=False).items
    )
    assert client.get("/latency").json()["requests"] == 2  # one timing per batch
    for bad in (
        {"user_ids": []},
        {"user_ids": [1, 2, 3, 4]},
        {"user_ids": "10"},
        {"user_ids": [10, None]},
        {"user_ids": [10], "k": 6},
        {"user_ids": [10], "k": "3"},
        {"user_ids": [10], "exclude_seen": "no"},
        {},
    ):
        assert client.post("/recommendations", json=bad).status_code == 422
    assert client.get("/latency").json()["requests"] == 2  # refused batches are not timed


def test_the_service_reports_how_often_it_fell_back_to_popular_items(
    recommender: Recommender,
) -> None:
    client = TestClient(create_app(recommender, max_k=5))
    start = client.get("/latency").json()
    assert (start["model_results"], start["popular_results"], start["popular_share"]) == (
        0,
        0,
        None,
    )
    client.get("/recommendations/10")
    client.get("/recommendations/nobody")
    client.post("/recommendations", json={"user_ids": [20, "x", "y", 30], "k": 2})
    client.get("/recommendations/10", params={"k": 99})  # refused, so not counted
    after = client.get("/latency").json()
    assert (after["model_results"], after["popular_results"]) == (3, 3)
    assert after["popular_share"] == 0.5
    assert after["requests"] == 3  # the batch is one request and four results
