"""Shape engine output for the API."""

from sqlalchemy.orm import Session

from movie_recommendation_system.api.schemas import MovieOut, RecItemOut, RecommendationsOut
from movie_recommendation_system.catalog import get_catalog
from movie_recommendation_system.recommend.engine import recommend_for_user
from movie_recommendation_system.registry import Artifacts


def recommendations_out(session: Session, user_id: int, k: int, art: Artifacts) -> RecommendationsOut:
    recs = recommend_for_user(session, user_id, k, artifacts=art)
    catalog = get_catalog()
    items = []
    for item in recs.items:
        movie = catalog.get(item.movie_id)
        if movie is None:  # rated in the data but missing from movies.csv
            continue
        idx = art.movie_index.get(item.movie_id)
        avg = float(art.similarity.bayes_avg[idx]) if idx is not None else None
        items.append(RecItemOut(movie=MovieOut.of(movie, avg), score=item.score, source=item.source))
    return RecommendationsOut(user_id=user_id, model_version=recs.model_version, items=items)
