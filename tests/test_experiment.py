"""The DVC pipeline stages (train, evaluate) on the tiny synthetic dataset."""

import json
import os

from tests.conftest import write_dataset


def test_train_then_evaluate_writes_metrics_and_plots(tmp_path, monkeypatch):
    from mrs.pipelines import experiment

    write_dataset(tmp_path / "data")
    (tmp_path / "params.yaml").write_text("train:\n  epochs: 5\n  batch_size: 32\n  embedding_size: 8\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MRS_HOME", str(tmp_path))
    try:
        assert experiment.main(["train"]) == 0
        train = json.loads((tmp_path / "metrics/train.json").read_text())
        assert train["n_users"] == 12 and train["holdout_rmse"] > 0
        assert (tmp_path / "models/candidate/weights.pth").exists()

        assert experiment.main(["evaluate"]) == 0
        result = json.loads((tmp_path / "metrics/eval.json").read_text())
        assert result["candidate"]["rmse"] == train["holdout_rmse"]
        # No committed baseline in this home: reported, not failed.
        assert result["gate"]["passed"] and result["gate"]["rows"] == 0
        ranking = json.loads((tmp_path / "metrics/plots/ranking_at_k.json").read_text())
        assert [r["k"] for r in ranking] == [1, 5, 10, 20]
        assert all(0 <= r["precision"] <= 1 and 0 <= r["ndcg"] <= 1 for r in ranking)
        assert (tmp_path / "metrics/plots/error_by_rating.csv").read_text().startswith("rating,abs_error")
        assert not (tmp_path / "db").exists()  # the pipeline never touches a database file
    finally:
        os.environ.pop("MRS_DATABASE_URL", None)
