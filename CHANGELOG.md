# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `metrics.mean_overlap`: the mean share of each user's top k two rankings have in common;
  the history benchmark uses it for its overlap with popularity.
- `metrics.mean_popularity_percentile`: how mainstream the shown items are; the history
  benchmark prints it.
- `metrics.catalog_coverage` and `metrics.exposure_gini`: how much of the catalogue the
  top k lists reach and how unevenly places are spread; the history benchmark prints both.
- `examples/history_benchmark.py`: the model against popularity by length of user
  history, with paired bootstrap intervals.
- `/latency` reports how many results came from the model and how many were the
  popularity fallback, with the fallback's share.
- `POST /recommendations` and `recommend_many`: several users in one request, each
  result identical to the single-user answer.

### Fixed
- Cap `opentelemetry-api` below 1.46: its 1.46.0 release breaks the FastAPI request logger, so every HTTP test failed.

## [1.0.0] - 2026-12-01

The first release: retrieval, approximate search, ranking, and serving, each with its
measured result in the README.

### Added
- `save_bundle`, `load_bundle` and `app_from_env`: a trained model, its IDs and its
  interactions as one folder with nothing pickled, and a factory that starts the
  server from it with `uvicorn recsys.serving:app_from_env --factory`.
- `recsys.serving`: a `Recommender` built once from the model, the item index and the
  training interactions, a FastAPI app with `/recommendations/{user_id}`, `/health` and
  `/latency`, a popularity fallback for unknown users, and
  `examples/serving_benchmark.py`, which times a request in three places.
- `recsys.ranking`: a listwise ranker over retrieved candidates, and
  `examples/ranking_benchmark.py`, which compares it with retrieval order and reports
  the difference with a bootstrap interval.
- `recsys.metrics`: NDCG, MAP, MRR and recall at k, per user and averaged, and a paired
  bootstrap for comparing two orderings.
- `recsys.index`: exact (flat) and approximate (IVF) item indexes with FAISS, retrieval
  that excludes items a user has already seen, recall against the exact answer, and
  `examples/ann_benchmark.py` to reproduce the README tables.
- Two-tower retrieval model: MLP towers, in-batch sampled softmax with the log-Q
  correction, deterministic training, recall@k against a popularity baseline, and
  `examples/train_synthetic.py` to reproduce the README table.
- Milestone 1: data. Interaction schema validation, `IdMap` for contiguous user
  and item indices, a per-user temporal split with a minimum training history, a
  MovieLens loader and a schema-compatible synthetic generator with latent-factor
  preferences and Zipf item popularity.
- Project foundation: package layout, CI (ruff, mypy in strict mode, pytest on Python
  3.11 to 3.13), roadmap, issue and pull request templates.
