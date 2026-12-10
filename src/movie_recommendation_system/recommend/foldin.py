"""Per-user fold-in: fit one user's embedding against the frozen model.

This is how personalisation keeps up between global retrains. Only the user's embedding
is optimised (movie embeddings and the MLP stay fixed), starting from the user's trained
embedding or the mean user, with an L2 pull back towards that start so a handful of
ratings can't throw it far.
"""

import torch
import torch.nn.functional as F

from movie_recommendation_system.model.matrix_factorization import MatrixFactorization

MIN_SIGNALS = 3
STEPS = 100
LEARNING_RATE = 0.05
L2_PULL = 0.01


def score_movies(model: MatrixFactorization, user_vector: torch.Tensor, movie_idx: torch.Tensor) -> torch.Tensor:
    """Predicted ratings of ``movie_idx`` for a user given as an embedding vector."""
    movie_vectors = model.movie_embedding.weight[movie_idx].detach()
    x = torch.cat([user_vector.expand(len(movie_idx), -1), movie_vectors], dim=1)
    x = F.relu(F.linear(x, model.fc1.weight.detach(), model.fc1.bias.detach()))
    x = F.relu(F.linear(x, model.fc2.weight.detach(), model.fc2.bias.detach()))
    return F.linear(x, model.fc3.weight.detach(), model.fc3.bias.detach()).view(-1)


def fold_in(
    model: MatrixFactorization,
    movie_index: dict[int, int],
    ratings: dict[int, float],
    start: torch.Tensor,
) -> torch.Tensor | None:
    """Fit a user embedding to ``ratings`` (movie id -> 1–5). None if too few known movies."""
    known = [(movie_index[m], r) for m, r in ratings.items() if m in movie_index]
    if len(known) < MIN_SIGNALS:
        return None
    movie_idx = torch.tensor([i for i, _ in known], dtype=torch.long)
    target = torch.tensor([r for _, r in known], dtype=torch.float32)

    start = start.detach().reshape(1, -1)
    user = start.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([user], lr=LEARNING_RATE)
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = F.mse_loss(score_movies(model, user, movie_idx), target) + L2_PULL * (user - start).pow(2).sum()
        loss.backward()
        optimizer.step()

    result = user.detach().view(-1)
    if not torch.isfinite(result).all():
        return None
    return result
