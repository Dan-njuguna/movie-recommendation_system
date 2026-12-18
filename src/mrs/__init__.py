"""Movie recommendation system: a matrix-factorization collaborative filtering model
trained on MovieLens ratings, served through a FastAPI app.

AUTHOR: Dan Njuguna
"""

from importlib.metadata import PackageNotFoundError, version

try:
    # Single source of truth: the version in pyproject.toml, read from the installed metadata.
    __version__ = version("movie-recommendation-system")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0+unknown"
