"""``POST /recommendations`` from version 0.2, kept for existing clients (now needs an API key)."""

from typing import Annotated

from fastapi import APIRouter, Depends

from movie_recommendation_system.api.deps import ModelStoreDep, SessionDep, service_key
from movie_recommendation_system.api.recommendations import recommendations_out
from movie_recommendation_system.api.schemas import LegacyRecommendationsOut, UserRequest
from movie_recommendation_system.db.tables import ApiKey

router = APIRouter(tags=["Recommendations"])


@router.post("/recommendations", response_model=LegacyRecommendationsOut, summary="Recommendations (legacy)")
def recommendations(
    request: UserRequest, _: Annotated[ApiKey, Depends(service_key)], session: SessionDep, store: ModelStoreDep
):
    """This function receives the user id and the number of recommendations required
    """
    recs = recommendations_out(session, request.user_id, request.num_recs, store.get())
    return LegacyRecommendationsOut(
        **recs.model_dump(),
        status="success",
        message=f"Movie recommendations made successfully for user {request.user_id}",
        recommendations=[item.movie.title for item in recs.items],
    )
