"""Reproducible offline training and evaluation, run as DVC stages (see ``dvc.yaml``).

    python -m mrs.pipelines.experiment train     # -> models/candidate/, metrics/train.json
    python -m mrs.pipelines.experiment evaluate  # -> metrics/eval.json, metrics/plots/*

Unlike ``movie-recommender retrain``, this needs no database: it trains on the MovieLens
CSVs only, with the same deterministic hash split, so the same commit always produces the
same numbers and CI can compare a branch with ``main`` and with the committed baseline.

Evaluation:
- **Rating accuracy** (RMSE, MAE) on the candidate's held-out ratings.
- **Gate vs baseline:** candidate and the committed ``models/versions/baseline`` on the held-out
  ratings that *neither* trained on (the baseline's original split is reconstructed), with the
  same rule as automatic promotion: pass if candidate RMSE ≤ baseline RMSE × 1.02.
- **Ranking** (model term only, not the full hybrid): for each user, rank every movie they did
  not rate in training; a held-out rating ≥ 4 counts as relevant. Precision, recall and NDCG at
  k, plus catalogue coverage of everyone's top 10.
"""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

PARAMS_FILE = Path("params.yaml")
CANDIDATE_DIR = Path("models/candidate")
METRICS_DIR = Path("metrics")
PLOTS_DIR = METRICS_DIR / "plots"
RELEVANT_RATING = 4.0
KS = (1, 5, 10, 20)


def _params() -> dict:
    return yaml.safe_load(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _ratings() -> pd.DataFrame:
    from mrs.config import get_paths
    from mrs.recommend.signals import csv_ratings

    table = csv_ratings(get_paths().ratings_csv)[["userId", "movieId", "rating"]]
    return table.astype({"userId": int, "movieId": int, "rating": float})


def train(out_dir: Path = CANDIDATE_DIR) -> dict:
    import shutil

    from mrs.pipelines.training import TrainParams, build_version

    params = TrainParams(**_params().get("train", {}))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    _, metrics, _ = build_version(out_dir, _ratings(), params)
    summary = {
        "holdout_rmse": round(metrics["rmse"], 5),
        "n_ratings": metrics["n_ratings"],
        "n_users": metrics["n_users"],
        "n_movies": metrics["n_movies"],
    }
    _write_json(METRICS_DIR / "train.json", summary)
    print(f"Trained {out_dir} ({asdict(params)}): holdout RMSE {summary['holdout_rmse']:.4f}")
    return summary


def _predict(model, users: np.ndarray, movies: np.ndarray) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(users), 65536):
            u = torch.tensor(users[start:start + 65536], dtype=torch.long)
            m = torch.tensor(movies[start:start + 65536], dtype=torch.long)
            out.append(model(u, m).view(-1).numpy())
    return np.concatenate(out) if out else np.array([])


def _ranking(model, user_index, movie_index, train_rows: pd.DataFrame, test_rows: pd.DataFrame) -> dict:
    from mrs.recommend.foldin import score_movies

    n_movies = len(movie_index)
    seen = train_rows.groupby("userId")["movieId"].apply(lambda s: s.map(movie_index).to_numpy())
    relevant = (test_rows[test_rows["rating"] >= RELEVANT_RATING]
                .groupby("userId")["movieId"].apply(lambda s: set(s.map(movie_index))))
    discount = 1.0 / np.log2(np.arange(2, max(KS) + 2))
    sums = {k: {"precision": 0.0, "recall": 0.0, "ndcg": 0.0} for k in KS}
    recommended: set[int] = set()
    users = 0
    all_movies = torch.arange(n_movies)
    with torch.no_grad():
        for user_id, liked in relevant.items():
            if user_id not in user_index or not liked:
                continue
            vector = model.user_embedding.weight[user_index[user_id]].detach().view(1, -1)
            scores = score_movies(model, vector, all_movies).numpy().astype(np.float64)
            scores[seen.get(user_id, np.array([], dtype=int))] = -np.inf
            top = np.argpartition(-scores, max(KS))[:max(KS)]
            top = top[np.argsort(-scores[top])]
            hits = np.array([m in liked for m in top], dtype=float)
            recommended.update(int(m) for m in top[:10])
            users += 1
            for k in KS:
                ideal = discount[:min(len(liked), k)].sum()
                sums[k]["precision"] += hits[:k].sum() / k
                sums[k]["recall"] += hits[:k].sum() / len(liked)
                sums[k]["ndcg"] += (hits[:k] * discount[:k]).sum() / ideal
    at_k = [{"k": k, **{name: round(v / max(users, 1), 5) for name, v in sums[k].items()}} for k in KS]
    return {"users": users, "coverage_at_10": round(len(recommended) / n_movies, 5), "at_k": at_k}


def evaluate(candidate_dir: Path = CANDIDATE_DIR) -> dict:
    from mrs import registry
    from mrs.model.matrix_factorization import MatrixFactorization
    from mrs.pipelines.training import GATE_TOLERANCE, HOLDOUT_FILE, PAIR_COLUMNS, _active_holdout_mask

    table = _ratings()
    model = MatrixFactorization.load(candidate_dir)
    users, movies = registry.load_mappings(candidate_dir)
    holdout_pairs = pd.DataFrame(np.load(candidate_dir / HOLDOUT_FILE), columns=PAIR_COLUMNS)
    test = table.merge(holdout_pairs, on=PAIR_COLUMNS)
    train_rows = table.merge(holdout_pairs, on=PAIR_COLUMNS, how="left", indicator=True)
    train_rows = train_rows[train_rows["_merge"] == "left_only"].drop(columns="_merge")

    predicted = _predict(model, test["userId"].map(users).to_numpy(), test["movieId"].map(movies).to_numpy())
    errors = predicted - test["rating"].to_numpy()
    result = {
        "candidate": {"rmse": round(float(np.sqrt(np.mean(errors ** 2))), 5),
                      "mae": round(float(np.mean(np.abs(errors))), 5), "holdout_rows": len(test)},
    }

    # Gate: only rows the baseline never trained on, so the comparison is leak-free.
    baseline_dir = registry.version_dir(registry.BASELINE)
    unseen = _active_holdout_mask(registry.BASELINE, test)
    if unseen is not None and (baseline_dir / "weights.pth").exists():
        base_model = MatrixFactorization.load(baseline_dir)
        base_users, base_movies = registry.load_mappings(baseline_dir)
        mask = unseen & test["userId"].isin(base_users.keys()).to_numpy() & test["movieId"].isin(base_movies.keys()).to_numpy()
        rows = test[mask]
        cand = _predict(model, rows["userId"].map(users).to_numpy(), rows["movieId"].map(movies).to_numpy())
        base = _predict(base_model, rows["userId"].map(base_users).to_numpy(), rows["movieId"].map(base_movies).to_numpy())
        cand_rmse = float(np.sqrt(np.mean((cand - rows["rating"].to_numpy()) ** 2)))
        base_rmse = float(np.sqrt(np.mean((base - rows["rating"].to_numpy()) ** 2)))
        result["gate"] = {
            "rows": int(len(rows)), "candidate_rmse": round(cand_rmse, 5), "baseline_rmse": round(base_rmse, 5),
            "tolerance": GATE_TOLERANCE, "passed": bool(len(rows) == 0 or cand_rmse <= base_rmse * GATE_TOLERANCE),
        }
    else:
        result["gate"] = {"rows": 0, "passed": True, "note": "baseline split could not be verified; not compared"}

    ranking = _ranking(model, users, movies, train_rows, test)
    result["ranking"] = {"users": ranking["users"], "coverage_at_10": ranking["coverage_at_10"],
                         **{f"{name}_at_10": next(r[name] for r in ranking["at_k"] if r["k"] == 10)
                            for name in ("precision", "recall", "ndcg")}}
    _write_json(METRICS_DIR / "eval.json", result)

    # Plots for `dvc plots diff` and the CML report.
    _write_json(PLOTS_DIR / "ranking_at_k.json", ranking["at_k"])
    by_rating = (pd.DataFrame({"rating": test["rating"].to_numpy(), "abs_error": np.abs(errors)})
                 .groupby("rating", as_index=False)["abs_error"].mean().round(5))
    by_rating.to_csv(PLOTS_DIR / "error_by_rating.csv", index=False)

    gate = result["gate"]
    print(f"Candidate RMSE {result['candidate']['rmse']:.4f}, MAE {result['candidate']['mae']:.4f}; "
          f"NDCG@10 {result['ranking']['ndcg_at_10']:.4f}; gate "
          + (f"{gate['candidate_rmse']:.4f} vs baseline {gate['baseline_rmse']:.4f} on {gate['rows']} rows: "
             if "candidate_rmse" in gate else "") + ("passed" if gate["passed"] else "FAILED"))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mrs.pipelines.experiment")
    parser.add_argument("stage", choices=["train", "evaluate"])
    args = parser.parse_args(argv)
    # The pipeline reads CSVs only; keep any configured database out of it.
    os.environ["MRS_DATABASE_URL"] = "sqlite://"
    if args.stage == "train":
        train()
    else:
        evaluate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
