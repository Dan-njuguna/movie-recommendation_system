"""
Matrix factorization model for collaborative filtering.

AUTHOR: DAN NJUGUNA
DATE: 2025-04-03
"""

import json
from pathlib import Path

import torch
import torch.nn as nn

WEIGHTS_FILE = "weights.pth"
ARCHITECTURE_FILE = "architecture.json"


class MatrixFactorization(nn.Module):
    """Matrix Factorization model for collaborative filtering recommendation systems.

    This class implements a neural network-based matrix factorization model that learns
    latent representations of users and movies for rating prediction.

    Args:
        num_users (int): Total number of unique users in the dataset
        num_movies (int): Total number of unique movies in the dataset
        embedding_size (int): Size of the embedding vectors for users and movies

    Attributes:
        user_embedding (nn.Embedding): Embedding layer for users
        movie_embedding (nn.Embedding): Embedding layer for movies
        fc1, fc2, fc3 (nn.Linear): Fully connected layers for the final prediction
    """

    def __init__(self, num_users: int, num_movies: int, embedding_size: int):
        super().__init__()
        self.num_users = num_users
        self.num_movies = num_movies
        self.embedding_size = embedding_size

        self.user_embedding = nn.Embedding(num_users, embedding_size)
        self.movie_embedding = nn.Embedding(num_movies, embedding_size)
        self.fc1 = nn.Linear(embedding_size * 2, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, user: torch.Tensor, movie: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.

        Args:
            user (torch.Tensor): Tensor of user IDs
            movie (torch.Tensor): Tensor of movie IDs

        Returns:
            torch.Tensor: Predicted ratings for the user-movie pairs
        """
        user_embed = self.user_embedding(user)
        movie_embed = self.movie_embedding(movie)
        x = torch.cat([user_embed, movie_embed], dim=1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def architecture(self) -> dict:
        return {
            "num_users": self.num_users,
            "num_movies": self.num_movies,
            "embedding_size": self.embedding_size,
        }

    def save(self, directory: Path) -> None:
        """Write ``weights.pth`` and ``architecture.json`` into ``directory``."""
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / WEIGHTS_FILE)
        (directory / ARCHITECTURE_FILE).write_text(json.dumps(self.architecture()))

    @classmethod
    def load(cls, directory: Path) -> "MatrixFactorization":
        """Rebuild a model saved with :meth:`save`."""
        architecture = json.loads((directory / ARCHITECTURE_FILE).read_text())
        model = cls(**architecture)
        model.load_state_dict(torch.load(directory / WEIGHTS_FILE, weights_only=True))
        model.eval()
        return model
