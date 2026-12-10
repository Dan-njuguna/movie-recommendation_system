import torch

from movie_recommendation_system.recommend.foldin import fold_in, score_movies


def test_fold_in_moves_predictions_towards_the_users_ratings(client):
    art = client.app.state.model_store.get()
    loved = [21, 22, 23, 24]  # Animation cluster
    hated = [1, 2, 3, 4]  # Action cluster
    ratings = {m: 5.0 for m in loved} | {m: 1.0 for m in hated}
    start = art.mean_user_embedding
    vector = fold_in(art.model, art.movie_index, ratings, start)
    assert vector is not None and torch.isfinite(vector).all()

    idx = torch.tensor([art.movie_index[m] for m in loved + hated])
    with torch.no_grad():
        before = score_movies(art.model, start.view(1, -1), idx)
        after = score_movies(art.model, vector.view(1, -1), idx)
    gap_before = before[:4].mean() - before[4:].mean()
    gap_after = after[:4].mean() - after[4:].mean()
    assert gap_after > gap_before + 0.5


def test_fold_in_needs_three_known_movies(client):
    art = client.app.state.model_store.get()
    assert fold_in(art.model, art.movie_index, {21: 5.0, 22: 5.0}, art.mean_user_embedding) is None
