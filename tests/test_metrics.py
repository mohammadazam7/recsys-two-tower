import math

import numpy as np
import pytest

from recsys.metrics import as_relevant, map_at_k, mrr_at_k, ndcg_at_k, recall_at_k


def test_one_relevant_item_scores_by_its_rank() -> None:
    ranked = np.array([[7, 1, 2, 3], [1, 7, 2, 3], [1, 2, 3, 7], [1, 2, 3, 4]])
    relevant = as_relevant([7, 7, 7, 7])
    # Ranks 1, 2, 4 and absent.
    assert ndcg_at_k(ranked, relevant, 4) == pytest.approx(
        (1 + 1 / math.log2(3) + 1 / math.log2(5) + 0) / 4
    )
    assert mrr_at_k(ranked, relevant, 4) == pytest.approx((1 + 1 / 2 + 1 / 4 + 0) / 4)
    assert map_at_k(ranked, relevant, 4) == mrr_at_k(ranked, relevant, 4)
    assert recall_at_k(ranked, relevant, 4) == 0.75


def test_the_cutoff_ignores_everything_after_k() -> None:
    ranked = np.array([[1, 2, 3, 7]])
    relevant = as_relevant([7])
    assert ndcg_at_k(ranked, relevant, 3) == mrr_at_k(ranked, relevant, 3) == 0.0
    assert recall_at_k(ranked, relevant, 3) == 0.0
    assert recall_at_k(ranked, relevant, 4) == 1.0


def test_several_relevant_items_on_a_case_worked_by_hand() -> None:
    # Relevant: 1, 2, 3. Ranked: hit, miss, hit, miss, miss.
    ranked = np.array([[1, 9, 3, 8, 7]])
    relevant = [{1, 2, 3}]
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    ideal = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(ranked, relevant, 5) == pytest.approx(dcg / ideal)
    # Precision at the two hits: 1/1 and 2/3, divided by the 3 relevant items.
    assert map_at_k(ranked, relevant, 5) == pytest.approx((1 + 2 / 3) / 3)
    assert mrr_at_k(ranked, relevant, 5) == 1.0
    assert recall_at_k(ranked, relevant, 5) == pytest.approx(2 / 3)


def test_a_perfect_order_scores_one_and_a_better_order_never_scores_less() -> None:
    relevant = [{1, 2}]
    perfect = np.array([[1, 2, 8, 9]])
    worse = np.array([[8, 1, 9, 2]])
    for metric in (ndcg_at_k, map_at_k, mrr_at_k, recall_at_k):
        assert metric(perfect, relevant, 4) == pytest.approx(1.0)
        assert metric(worse, relevant, 4) <= 1.0
    assert ndcg_at_k(worse, relevant, 4) < 1.0 and map_at_k(worse, relevant, 4) < 1.0


def test_more_relevant_items_than_places_can_still_score_one() -> None:
    ranked = np.array([[1, 2]])
    assert ndcg_at_k(ranked, [{1, 2, 3, 4}], 2) == pytest.approx(1.0)
    assert map_at_k(ranked, [{1, 2, 3, 4}], 2) == pytest.approx(1.0)
    assert recall_at_k(ranked, [{1, 2, 3, 4}], 2) == 0.5


def test_unfilled_places_and_users_with_nothing_relevant_score_zero() -> None:
    ranked = np.array([[-1, -1, 5], [1, 2, 3]])
    relevant = [{-1, 5}, set()]
    assert mrr_at_k(ranked, relevant, 3) == pytest.approx((1 / 3 + 0) / 2)
    assert ndcg_at_k(ranked, relevant, 3) > 0
    assert recall_at_k(ranked, [{5}, set()], 3) == 0.5


@pytest.mark.parametrize(
    ("ranked", "relevant", "k", "message"),
    [
        (np.zeros((0, 3), dtype=int), [], 1, "non-empty matrix"),
        (np.array([1, 2, 3]), [{1}], 1, "non-empty matrix"),
        (np.array([[1, 2]]), [{1}, {2}], 1, "one collection of relevant items per user"),
        (np.array([[1, 2]]), [{1}], 3, "k must be between 1 and the list length 2"),
        (np.array([[1, 2]]), [{1}], 0, "k must be between"),
    ],
)
def test_bad_inputs_are_refused(
    ranked: np.ndarray, relevant: list[set[int]], k: int, message: str
) -> None:
    for metric in (ndcg_at_k, map_at_k, mrr_at_k, recall_at_k):
        with pytest.raises(ValueError, match=message):
            metric(ranked, relevant, k)


def test_catalog_coverage_counts_items_shown_to_anyone() -> None:
    from recsys.metrics import catalog_coverage

    ranked = np.array([[0, 1, 2], [0, 1, 3], [0, -1, -1]])
    assert catalog_coverage(ranked, n_items=10, k=2) == pytest.approx(0.2)
    assert catalog_coverage(ranked, n_items=10, k=3) == pytest.approx(0.4)
    with pytest.raises(ValueError, match="outside a catalogue"):
        catalog_coverage(ranked, n_items=3, k=3)


def test_exposure_gini_is_zero_when_even_and_high_when_one_item_dominates() -> None:
    from recsys.metrics import exposure_gini

    even = np.array([[0, 1], [2, 3]])
    assert exposure_gini(even, n_items=4, k=2) == pytest.approx(0.0)
    same = np.array([[0], [0], [0], [0]])
    assert exposure_gini(same, n_items=4, k=1) == pytest.approx(0.75)
    assert exposure_gini(np.array([[-1, -1]]), n_items=4, k=2) == 0.0


def test_mean_popularity_percentile_is_high_for_popular_items() -> None:
    from recsys.metrics import mean_popularity_percentile

    counts = np.array([1, 2, 3, 4, 5])
    assert mean_popularity_percentile(np.array([[4], [4]]), counts, k=1) == 1.0
    assert mean_popularity_percentile(np.array([[0, -1]]), counts, k=2) == 0.0
    assert mean_popularity_percentile(np.array([[1, 3]]), counts, k=2) == pytest.approx(0.5)
    tied = np.array([2, 2, 9])
    assert mean_popularity_percentile(np.array([[0], [1]]), tied, k=1) == pytest.approx(0.25)
    with pytest.raises(ValueError, match="no filled places"):
        mean_popularity_percentile(np.array([[-1]]), counts, k=1)


def test_mean_overlap_counts_shared_items_per_user() -> None:
    from recsys.metrics import mean_overlap

    first = np.array([[1, 2, 3], [4, 5, -1]])
    second = np.array([[3, 2, 9], [6, 7, -1]])
    assert mean_overlap(first, second, k=3) == pytest.approx((2 / 3 + 0) / 2)
    assert mean_overlap(first, first, k=2) == 1.0
    with pytest.raises(ValueError, match="same users"):
        mean_overlap(first, second[:1], k=3)
