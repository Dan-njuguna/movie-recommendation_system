"""Put external 1–10 ratings on the app's 1–5 scale by learning from movies in both.

A straight line from 1–10 to 1–5 is wrong: IMDb voters rate higher than MovieLens raters,
so linear conversion put *Dune: Part Two* (IMDb 8.4) above *The Godfather* (IMDb 9.2,
MovieLens 4.2). Instead, for every MovieLens movie that also has a well-voted IMDb rating,
pair the IMDb rating with the movie's Bayesian average from MovieLens (the same number the
app shows), and fit an isotonic (monotone) regression: "what do our raters give, on average,
to a movie IMDb rates x?". Only the knots are stored, so serving needs no scikit-learn.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sqlalchemy.orm import Session

from mrs.catalog import Calibration  # noqa: F401  (re-exported)
from mrs.config import get_paths
from mrs.db.tables import RatingCalibration
from mrs.recommend.signals import csv_ratings
from mrs.recommend.similarity import PRIOR_WEIGHT

MIN_PAIRS = 200
MIN_MOVIELENS_RATINGS = 10


def movielens_averages(ratings: pd.DataFrame) -> pd.Series:
    """Bayesian average (1–5) per movie, as in ``similarity.quality_scores``, for movies with
    enough ratings to trust."""
    mu = float(ratings["rating"].mean())
    grouped = ratings.groupby("movieId")["rating"].agg(["sum", "count"])
    grouped = grouped[grouped["count"] >= MIN_MOVIELENS_RATINGS]
    return (PRIOR_WEIGHT * mu + grouped["sum"]) / (PRIOR_WEIGHT + grouped["count"])


def fit(external: np.ndarray, internal: np.ndarray, max_knots: int = 200) -> dict | None:
    """Knots of a monotone map from ``external`` (1–10) to ``internal`` (1–5), or None when
    there are too few pairs to trust."""
    if len(external) < MIN_PAIRS:
        return None
    model = IsotonicRegression(y_min=1.0, y_max=5.0, increasing=True, out_of_bounds="clip")
    model.fit(external, internal)
    x = np.linspace(1.0, 10.0, max_knots)
    y = model.predict(np.clip(x, external.min(), external.max()))
    return {"x": [round(float(v), 4) for v in x], "y": [round(float(v), 4) for v in y]}


def calibrate_from_imdb(session: Session, imdb_ratings: dict[str, tuple[float, int]],
                        movielens_by_imdb: dict[str, int]) -> int:
    """Fit and store a new calibration from MovieLens movies that IMDb also rates.
    Returns the number of pairs used, or 0 when there were too few (the old one stays)."""
    averages = movielens_averages(csv_ratings(get_paths().ratings_csv))
    pairs = [(imdb_ratings[tconst][0], float(averages[movie_id]))
             for tconst, movie_id in movielens_by_imdb.items()
             if tconst in imdb_ratings and movie_id in averages.index]
    if not pairs:
        return 0
    external, internal = (np.array(v) for v in zip(*pairs))
    knots = fit(external, internal)
    if knots is None:
        return 0
    session.add(RatingCalibration(source="imdb", n_pairs=len(pairs), knots=knots))
    return len(pairs)
