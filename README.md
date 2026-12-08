# recsys-two-tower

[![CI](https://github.com/mohammadazam7/recsys-two-tower/actions/workflows/ci.yml/badge.svg)](https://github.com/mohammadazam7/recsys-two-tower/actions/workflows/ci.yml)

A two-stage recommender: a two-tower model retrieves a few hundred candidates per user from
an approximate nearest neighbour index, and a ranking model orders them. Both stages are
evaluated offline on a held-out temporal split and served behind a FastAPI endpoint.

> **Status:** version 1.0. Retrieval, approximate search, the ranking stage and the
> serving API are built and measured. See the
> [roadmap](docs/ROADMAP.md) for milestone dates.

## Overview

Large-catalog recommenders separate recall from precision. Scoring every item for every
request is too expensive, so a cheap retrieval stage narrows the catalog and a richer
ranking stage spends its compute only on the candidates. This project implements both
stages on MovieLens and measures each one separately, so a regression can be traced to
the stage that caused it.

## Architecture

```mermaid
flowchart LR
    R[Ratings and metadata] --> S[Temporal split]
    S --> T[Two-tower training]
    T --> UE[User tower]
    T --> IE[Item tower]
    IE --> IX[FAISS index]
    Q[Request: user ID] --> UE
    UE --> IX
    IX --> C[Top-k candidates]
    C --> RK[Ranking model]
    RK --> API[FastAPI response]
    S --> EV[Offline evaluation]
    C --> EV
    RK --> EV
```

| Stage | Responsibility |
|---|---|
| Temporal split | Hold out each user's most recent interactions so evaluation never sees the future |
| Two-tower model | Learn user and item embeddings with in-batch negatives |
| ANN index | Inner-product search over item embeddings with FAISS |
| Ranking model | Rescore candidates with richer user, item and context features |
| Evaluation | Recall@k for retrieval; NDCG@k and MAP@k for the ranked list |

## Results so far: retrieval on synthetic data

MovieLens could not be downloaded in the environment these were measured in, so this
table comes from the synthetic dataset in `recsys.datasets` (2000 users, 400 items,
latent-factor preferences times a Zipf-like popularity prior). It is not a MovieLens
result. Each user's most recent interaction is held out; items the user already
interacted with in training are excluded before taking the top 20.

| Configuration | recall@20 | train seconds |
|---|---|---|
| Two-tower, log-Q correction | 0.266 | 22 |
| Two-tower, no correction | 0.119 | 20 |
| Popularity | 0.234 | - |

20 epochs, batch 512, temperature 0.1, 16 dimension output, on 2 vCPUs of an Intel Xeon
at 2.10GHz with PyTorch 2.15 (CPU) and Python 3.11.

- The model beats popularity, but not by much. The generator gives each user only a
  weak personal preference on top of a strong popularity prior, so popularity is a hard
  baseline here, as it often is on real data.
- The log-Q correction matters more than any other setting I tried. In-batch negatives
  are drawn in proportion to popularity, so without the correction the loss pushes
  popular items down and the model ends up well below the popularity baseline.
- One held-out item per user means 2000 events, so a difference of 0.01 is within noise.

Split by how much history each user had in training (`examples/history_benchmark.py`,
the same model and data, hit rate at 20 with a paired bootstrap interval):

| Interactions in training | Users | Model | Popularity | Model minus popularity |
|---|---|---|---|---|
| 18 to 42 | 493 | 0.298 | 0.286 | +0.012 (-0.016 to +0.041) |
| 43 to 65 | 488 | 0.273 | 0.225 | +0.047 (+0.010 to +0.084) |
| 66 to 92 | 513 | 0.234 | 0.224 | +0.010 (-0.019 to +0.041) |
| 93 to 118 | 506 | 0.259 | 0.202 | +0.057 (+0.024 to +0.089) |
| all | 2,000 | 0.266 | 0.234 | +0.032 (+0.016 to +0.048) |

- **Over all users the model's lead is real**: +0.032, with an interval clear of zero.
- **There is no clean trend with history length.** The lead is clear in two quarters
  and not in the other two; 500 users a group is too few to say more.
- **Popularity gets worse as history grows** (0.286 to 0.202) and the model does not
  fall as fast. A user with a long history has already interacted with most popular
  items, which are then excluded, so the fallback runs out of good guesses first.
- **The two lists overlap a lot**: 55% of the model's top 20 are also in popularity's,
  which is what the weak personal signal in this generator allows.
- **The model spreads its places over far more of the catalogue.** Across all 2,000
  top-20 lists, 89% of the 400 items appear at least once for the model against 18% for
  popularity, and the exposure Gini (0 when every item is shown equally often) is 0.72
  against 0.89. Popularity reaches 18% rather than 5% (20 of 400) only because each
  user's already-seen items are skipped. `recsys.metrics.catalog_coverage` and
  `exposure_gini` compute both.
- **But it still leans on popular items.** The mean popularity percentile of the items
  it shows is 0.85 against 0.94 for popularity, where 1 is the most popular item and 0
  the rarest (`recsys.metrics.mean_popularity_percentile`, from training interactions).
  The wider coverage comes mostly from items that are still fairly popular, not from
  the long tail.

```bash
python examples/train_synthetic.py
```

## Approximate search: what it costs and what it saves

`recsys.index.ItemIndex` puts the item embeddings behind FAISS, either as a flat index
(exact: every item is scored) or as an inverted-file index (IVF: items are clustered
once, and a query opens only the `nprobe` closest clusters). An approximate index is
reported with its recall against the exact answer, never with speed alone.

**On trained embeddings**, approximate search loses nothing that matters. A two-tower
model trained on the synthetic dataset (4,000 users, 19,823 items, 5 epochs), each
user's held-out item looked for in the top 20 after removing items already seen:

| Index | recall@20 of the held-out item | overlap with exact top 20 |
|---|---|---|
| flat (exact) | 0.086 | 1.000 |
| IVF, 128 clusters, nprobe 1 | 0.085 | 0.997 |
| IVF, 128 clusters, nprobe 4 | 0.086 | 0.999 |
| IVF, 128 clusters, nprobe 16 | 0.086 | 1.000 |

A catalog of 20,000 items is too small for the index to matter for speed, and the
trained embeddings are tightly clustered, which is the easy case for IVF.

**At scale** the trade is visible. One million random clustered unit vectors in 32
dimensions, top 20, single-query latency (median of 500 queries):

| Index | overlap with exact | ms per query | build seconds |
|---|---|---|---|
| flat (exact) | 1.000 | 13.181 | 0.1 |
| IVF, 4,000 clusters, nprobe 1 | 0.464 | 0.031 | 59.3 |
| IVF, 4,000 clusters, nprobe 4 | 0.823 | 0.047 | 59.3 |
| IVF, 4,000 clusters, nprobe 16 | 0.973 | 0.102 | 59.3 |
| IVF, 4,000 clusters, nprobe 64 | 0.998 | 0.322 | 59.3 |

Opening 16 of 4,000 clusters finds 97.3% of the exact neighbours about 130 times faster
than scoring every vector; opening one cluster is faster still and misses more than half
of them. The price is a minute of clustering when the index is built. These vectors are
random, not embeddings of real items, so the recall at a given `nprobe` will differ on
real data; the shape of the trade does not.

Measured on one thread of an Intel Xeon at 2.80GHz (2 vCPUs) with faiss-cpu 1.16.

```bash
python examples/ann_benchmark.py
```

## Ranking: a null result, reported as one

`recsys.ranking` is the second stage. For each user it takes the 100 candidates retrieval
returned, builds a feature vector per candidate (retrieval score, item popularity, user
activity, the item's and the user's mean rating) and reorders them with a small network
trained listwise. It is fitted on each user's validation item and scored on their later
test item.

On the synthetic dataset (8,000 users, 2,000 items) it does not beat the order retrieval
already gave:

| Order of the 100 candidates | recall@10 | NDCG@10 | MAP@10 |
|---|---|---|---|
| Retrieval order | 0.106 | 0.059 | 0.044 |
| Popularity only | 0.092 | 0.051 | 0.039 |
| Ranker | 0.106 | 0.059 | 0.044 |

NDCG@10 of the ranker minus retrieval order is +0.0001, with a 95% interval of -0.0010
to +0.0013 from a paired bootstrap over users: no difference. Sorting the same
candidates by popularity alone is worse by 0.0072 (interval -0.0098 to -0.0046). The
target is among the 100 candidates for 34.5% of users, which is the ceiling for any
reordering.

Why nothing is gained here: the synthetic interactions are generated from user and item
vectors and a popularity prior, and that is all there is to know about them. The
two-tower model has already learned it from the same interactions, so the features the
ranker is given say nothing new. Training the ranker longer only fits the validation
users better and scores lower on test. A ranking stage earns its place when it can use
what retrieval cannot, such as item metadata, context or freshness, and this dataset has
none. MovieLens, which does, could not be downloaded in the environment these numbers
come from; `load_movielens` reads a local copy.

The test suite does check that the ranker can learn: on features where the answer lies
in a column retrieval does not use, it takes NDCG@5 from below 0.3 to above 0.9.

```bash
python examples/ranking_benchmark.py
```

## Serving: where a request spends its time

`recsys.serving` puts the model behind HTTP. A `Recommender` is built once at start: the
user tower, an item index, the raw IDs behind the dense indices and what each user has
already interacted with. `create_app` wraps it in a FastAPI application:

```text
GET /recommendations/42?k=3
{"user_id": 42, "items": [1873, 12, 990], "source": "model"}

GET /recommendations/someone-new?k=3
{"user_id": "someone-new", "items": [7, 51, 3], "source": "popular"}
```

The process that trains and the process that serves are usually not the same one, so a
trained model is handed over as a folder:

```python
from pathlib import Path

from recsys.serving import save_bundle

save_bundle(Path("bundle"), model, ids, train)
```

```bash
pip install -e ".[serve]"
RECSYS_BUNDLE=bundle uvicorn recsys.serving:app_from_env --factory
```

`model`, `ids` and `train` are the trained two-tower model, its `IdMap` and the encoded
training interactions. The bundle is three files: the model weights, the raw IDs in
index order as JSON, and the interactions as two integer arrays. Nothing in it is
pickled, so loading a bundle cannot run code. Within one process,
`create_app(Recommender(model, ids, train))` skips the folder.

Several users can be scored in one request, sharing one pass through the user tower and
one index search. Each result is identical to the single-user answer, which a test
checks:

```text
POST /recommendations
{"user_ids": [42, "someone-new"], "k": 3}
```

`/latency` also reports `popular_share`, the share of results that were the fallback.
A service can be fast and healthy while most of the users it is asked about are
unknown to it, and latency alone would not show that.

A user the model was not trained on has no embedding. They get the most popular items,
and the response says so, because a caller that cannot tell a personal list from a
fallback cannot measure either. The item IDs above are illustrative.

One request at a time from one client, 2,000 requests, 19,823 items, top 10, one in ten
for an unknown user (`examples/serving_benchmark.py`):

| Index | Where it is timed | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|
| flat (exact) | direct call | 0.38 | 0.45 | 0.49 |
| flat (exact) | inside the route | 0.62 | 0.83 | 3.53 |
| flat (exact) | whole HTTP request | 1.99 | 2.51 | 6.49 |
| IVF, nprobe 4 | direct call | 0.11 | 0.18 | 0.25 |
| IVF, nprobe 4 | inside the route | 0.34 | 0.54 | 0.75 |
| IVF, nprobe 4 | whole HTTP request | 1.76 | 2.42 | 2.70 |

- **The search is not where the time goes.** Finding the items takes 0.1 to 0.4 ms; a
  whole request takes about 2 ms. HTTP parsing, validation and JSON cost several times
  more than the model and the index together.
- **So the index barely shows from outside.** IVF is over three times faster than exact
  search in a direct call and about a tenth faster for the whole request. At this
  catalog size a faster index is not what would make the service faster.
- **The route is slower than the direct call** by 0.2 to 0.3 ms for the same work.
  FastAPI runs it on a worker thread; this benchmark does not separate that from
  other overhead.

Read the differences loosely: a second run of the same script gave 1.38 ms (exact) and
1.95 ms (IVF) for the whole request at the median, so run-to-run variation is as large
as the gap between the two indexes. Measured on 2 vCPUs of an Intel Xeon at 2.30GHz
with the server and the client on the same machine, torch and FAISS limited to one
thread each, FastAPI 0.165 and uvicorn 0.55. No concurrency and no network are
involved, so this is a floor for latency, not a capacity figure.

## Design decisions

- **Temporal, per-user holdout.** A random split leaks future behaviour into training and
  inflates offline metrics. Holding out each user's latest interactions mirrors how the
  model is used.
- **Stages evaluated separately.** Retrieval recall bounds what ranking can achieve, so
  both are reported.
- **Dataset fallback.** If MovieLens cannot be downloaded in an environment, a synthetic
  dataset with the same schema is generated and the README states which one produced each
  result.

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
make install
make check
```

## License

MIT
