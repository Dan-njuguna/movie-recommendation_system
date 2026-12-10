"""Logging setup shared by the package."""

import logging
import sys

from movie_recommendation_system.config import get_paths

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    """Return a logger writing to stdout and, if ``log_file`` is given, to
    ``<logs dir>/<log_file>`` (the directory is created if missing)."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(_FORMAT)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file:
        logs_dir = get_paths().logs_dir
        logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(logs_dir / log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
