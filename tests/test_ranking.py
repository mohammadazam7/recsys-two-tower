import numpy as np
import pandas as pd
import pytest
import torch

from recsys.data import IdMap, temporal_split
from recsys.datasets import synthetic_interactions
from recsys.index import ItemIndex
from recsys.metrics import as_relevant, ndcg_at_k, ndcg_values, paired_difference
from recsys.model import TowerConfig
from recsys.ranking import (
    FEATURES,
    Candidates,
    RankerConfig,
    Stats,
    candidates,
    features,
    fit_ranker,
    interaction_stats,
    reorder,
    rerank,
)
from recsys.train import TrainConfig, fit


def test_stats_count_and_average_and_fall_back_to_the_overall_mean() -> None:
    history = pd.DataFrame(
        {"user_idx": [0, 0, 1], "item_idx": [0, 1, 1], "rating": [5.0, 3.0, 4.0]}
    )
    stats = interaction_stats(history, n_users=3, n_items=3)
    assert stats.item_count.tolist() == [1, 2, 0]
    assert stats.item_rating.tolist() == [5.0, 3.5, 4.0]  # item 2 unseen: overall mean 4.0
    assert stats.user_count.tolist() == [2, 1, 0]
    assert stats.user_rating.tolist() == [4.0, 4.0, 4.0]


def test_features_are_one_row_per_candidate_in_the_documented_order() -> None:
    stats = Stats(
        item_count=np.array([0.0, 9.0, 99.0]),
        item_rating=np.array([3.0, 4.0, 5.0]),
        user_count=np.array([4.0, 0.0]),
        user_rating=np.array([2.5, 3.5]),
    )
    found = Candidates(
        users=np.array([0, 1]),
        items=np.array([[2, 1], [0, -1]]),
        scores=np.array([[0.9, 0.4], [0.2, 0.0]]),
    )
    x = features(found, stats)
    assert x.shape == (2, 2, len(FEATURES))
    assert x[0, 0].tolist() == pytest.approx([0.9, np.log(100), np.log(5), 5.0, 2.5])
    assert x[0, 1].tolist() == pytest.approx([0.4, np.log(10), np.log(5), 4.0, 2.5])
    assert x[1, 0].tolist() == pytest.approx([0.2, 0.0, 0.0, 3.0, 3.5])


def test_position_of_finds_the_target_or_says_it_is_absent() -> None:
    found = Candidates(
        np.array([0, 1, 2]), np.array([[5, 6, 7], [5, 6, 7], [1, 2, -1]]), np.zeros((3, 3))
    )
    assert found.position_of(np.array([7, 9, 1])).tolist() == [2, -1, 0]


def test_reorder_sorts_by_score_and_keeps_unfilled_places_last() -> None:
    items = np.array([[10, 11, 12, -1], [20, 21, -1, -1]])
    scores = np.array([[0.1, 0.9, 0.5, 9.9], [0.3, 0.3, 9.9, 9.9]])
    assert reorder(items, scores).tolist() == [
        [11, 12, 10, -1],
        [20, 21, -1, -1],
    ]  # ties keep order


def test_the_ranker_learns_a_signal_retrieval_does_not_have() -> None:
    rng = np.random.default_rng(0)
    users, n = 400, 20
    x = rng.normal(size=(users, n, len(FEATURES))).astype(np.float32)
    # The target is the candidate with the largest second feature; the first feature,
    # which stands for the retrieval score, says nothing.
    positions = x[:, :, 1].argmax(axis=1)
    filled = np.ones((users, n), dtype=bool)
    ranker = fit_ranker(x[:300], positions[:300], filled[:300], RankerConfig(epochs=200))
    assert ranker.trained_on == 300
    items = np.tile(np.arange(n), (100, 1))
    held_out = as_relevant(positions[300:])
    by_first_feature = ndcg_at_k(reorder(items, x[300:, :, 0]), held_out, 5)
    by_ranker = ndcg_at_k(reorder(items, ranker.scores(x[300:])), held_out, 5)
    assert by_first_feature < 0.3 and by_ranker > 0.9


def test_users_whose_target_was_not_retrieved_are_skipped_and_none_left_is_an_error() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(10, 5, len(FEATURES))).astype(np.float32)
    filled = np.ones((10, 5), dtype=bool)
    positions = np.array([0, -1, 2, -1, -1, 1, -1, -1, -1, 4])
    assert fit_ranker(x, positions, filled, RankerConfig(epochs=2)).trained_on == 4
    with pytest.raises(ValueError, match="nothing to learn from"):
        fit_ranker(x, np.full(10, -1), filled)


def test_unfilled_candidates_never_win_during_training() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=(50, 6, len(FEATURES))).astype(np.float32)
    x[:, 5] = 100.0  # an unfilled place with huge features must not disturb anything
    filled = np.ones((50, 6), dtype=bool)
    filled[:, 5] = False
    positions = x[:, :5, 1].argmax(axis=1)
    ranker = fit_ranker(x, positions, filled, RankerConfig(epochs=100))
    assert np.all(np.isfinite(ranker.mean)) and ranker.mean.max() < 5  # stats from real rows only


@pytest.fixture(scope="module")
def trained():  # type: ignore[no-untyped-def]
    frame = synthetic_interactions(n_users=300, n_items=200, seed=1)
    ids = IdMap.fit(frame)
    split = temporal_split(ids.encode(frame))
    tower = TowerConfig(n_users=len(ids.users), n_items=len(ids.items), output_dim=16)
    model, _ = fit(split.train, tower, TrainConfig(epochs=3, seed=0))
    return model, split, len(ids.users), len(ids.items)


def test_candidates_are_unseen_ordered_by_score_and_scored_correctly(trained) -> None:  # type: ignore[no-untyped-def]
    model, split, _, _ = trained
    with torch.no_grad():
        item_vectors = model.item_embeddings().numpy()
    users = split.validation["user_idx"].to_numpy(copy=True)[:40]
    seen = [set(split.train.loc[split.train["user_idx"] == u, "item_idx"]) for u in users]
    found = candidates(model, ItemIndex(item_vectors), users, seen, n=25)
    assert found.items.shape == found.scores.shape == (40, 25)
    for row, skip in zip(found.items, seen, strict=True):
        assert not set(row.tolist()) & skip and len(set(row.tolist())) == 25
    assert np.all(np.diff(found.scores, axis=1) <= 1e-6)  # best first
    with torch.no_grad():
        user_vector = model.user_embeddings(torch.as_tensor(users[:1])).numpy()[0]
    assert found.scores[0, 0] == pytest.approx(
        float(user_vector @ item_vectors[found.items[0, 0]]), abs=1e-5
    )


def test_reranking_returns_the_same_candidates_in_another_order(trained) -> None:  # type: ignore[no-untyped-def]
    model, split, n_users, n_items = trained
    with torch.no_grad():
        index = ItemIndex(model.item_embeddings().numpy())
    stats = interaction_stats(split.train, n_users, n_items)
    users = split.validation["user_idx"].to_numpy(copy=True)
    targets = split.validation["item_idx"].to_numpy(copy=True)
    seen = [set(split.train.loc[split.train["user_idx"] == u, "item_idx"]) for u in users]
    found = candidates(model, index, users, seen, n=50)
    ranker = fit_ranker(
        features(found, stats), found.position_of(targets), found.items >= 0, RankerConfig(epochs=5)
    )
    ordered = rerank(ranker, found, stats)
    assert ordered.shape == found.items.shape
    assert all(
        sorted(a) == sorted(b) for a, b in zip(ordered.tolist(), found.items.tolist(), strict=True)
    )


def test_a_paired_difference_knows_noise_from_a_real_gap() -> None:
    rng = np.random.default_rng(0)
    base = rng.random(2000)
    assert paired_difference(base, base) == (0.0, 0.0, 0.0)
    mean, low, high = paired_difference(base + 0.05, base)
    assert mean == pytest.approx(0.05) and low > 0
    noisy = base + rng.normal(scale=0.2, size=2000)
    mean, low, high = paired_difference(noisy, base)
    assert low < 0 < high  # no real difference: the interval says so
    relevant = as_relevant([1, 2])
    values = ndcg_values(np.array([[1, 9], [9, 2]]), relevant, 2)
    assert values.tolist() == pytest.approx([1.0, 1 / np.log2(3)])
    with pytest.raises(ValueError, match="same length"):
        paired_difference(base, base[:10])
