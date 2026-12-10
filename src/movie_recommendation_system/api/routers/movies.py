"""Public movie catalogue."""

from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, status

from movie_recommendation_system.api.deps import ModelStoreDep
from movie_recommendation_system.api.schemas import MovieOut, MoviePage, SimilarMovie
from movie_recommendation_system.catalog import get_catalog
from movie_recommendation_system.recommend.engine import similar_movies
from movie_recommendation_system.registry import Artifacts

router = APIRouter(tags=["Movies"])


def _avg_ratings(art: Artifacts | None) -> dict[int, float]:
    if art is None:
        return {}
    return {int(m): float(a) for m, a in zip(art.movie_ids, art.similarity.bayes_avg)}


@router.get("/movies", response_model=MoviePage, summary="Browse and search movies")
def list_movies(
    store: ModelStoreDep,
    search: Annotated[str | None, Query(max_length=100, description="Case-insensitive title search.")] = None,
    genre: Annotated[str | None, Query(max_length=40)] = None,
    sort: Literal["quality", "title", "year"] = "quality",
    page: Annotated[int, Query(ge=1)] = 1,
    size: Annotated[int, Query(ge=1, le=100)] = 24,
):
    catalog = get_catalog()
    movies = list(catalog.movies.values())
    if search:
        needle = search.strip().lower()
        movies = [m for m in movies if needle in m.title.lower()]
    if genre:
        movies = [m for m in movies if genre in m.genres]

    avg = _avg_ratings(store.current())
    if sort == "quality":
        movies.sort(key=lambda m: (avg.get(m.movie_id, 0.0), m.title), reverse=True)
    elif sort == "year":
        movies.sort(key=lambda m: (m.year or 0, m.title), reverse=True)
    else:
        movies.sort(key=lambda m: m.title.lower())

    start = (page - 1) * size
    items = [MovieOut.of(m, avg.get(m.movie_id)) for m in movies[start:start + size]]
    return MoviePage(items=items, page=page, size=size, total=len(movies))


@router.get("/genres", response_model=list[str], summary="All genres")
def list_genres():
    return get_catalog().genres


@router.get("/movies/{movie_id}", response_model=MovieOut, summary="One movie",
            responses={404: {"description": "Unknown movie"}})
def get_movie(movie_id: int, store: ModelStoreDep):
    movie = get_catalog().get(movie_id)
    if movie is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Movie {movie_id} not found.")
    return MovieOut.of(movie, _avg_ratings(store.current()).get(movie_id))


@router.get("/movies/{movie_id}/similar", response_model=list[SimilarMovie], summary="Movies like this one",
            responses={404: {"description": "Unknown movie"}})
def get_similar(movie_id: int, store: ModelStoreDep, k: Annotated[int, Query(ge=1, le=50)] = 10):
    catalog = get_catalog()
    if movie_id not in catalog:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Movie {movie_id} not found.")
    art = store.get()
    avg = _avg_ratings(art)
    return [
        SimilarMovie(movie=MovieOut.of(catalog.get(m), avg.get(m)), score=round(score, 6))
        for m, score in similar_movies(movie_id, k, artifacts=art)
        if m in catalog
    ]
