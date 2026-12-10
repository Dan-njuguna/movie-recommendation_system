"""Per-user routes, mounted twice: ``/me`` (user token) and ``/users/{user_id}`` (service API key)."""

from typing import Annotated, Callable

from fastapi import APIRouter, Depends, Query, Response, status

from movie_recommendation_system.api import feedback
from movie_recommendation_system.api.deps import ModelStoreDep, SessionDep
from movie_recommendation_system.api.recommendations import recommendations_out
from movie_recommendation_system.api.schemas import (
    EventsIn,
    EventsOut,
    FeedbackState,
    HistoryItem,
    ProfileOut,
    RatingIn,
    RatingOut,
    ReactionIn,
    ReactionOut,
    RecommendationsOut,
)
from movie_recommendation_system.db.tables import Rating, Reaction

MAX_FEEDBACK_IDS = 200


def build_router(subject: Callable[..., int], prefix: str, tag: str) -> APIRouter:
    router = APIRouter(prefix=prefix, tags=[tag])
    UserId = Annotated[int, Depends(subject)]

    @router.put("/ratings/{movie_id}", response_model=RatingOut, summary="Rate a movie (1–5)",
                responses={201: {"model": RatingOut, "description": "Created"}, 404: {"description": "Unknown movie"}})
    def put_rating(movie_id: int, body: RatingIn, user_id: UserId, session: SessionDep, response: Response):
        row, created = feedback.put_rating(session, user_id, movie_id, body.rating)
        response.status_code = status.HTTP_201_CREATED if created else status.HTTP_200_OK
        return RatingOut(movie_id=row.movie_id, rating=row.rating, created_at=row.created_at, updated_at=row.updated_at)

    @router.delete("/ratings/{movie_id}", status_code=204, summary="Remove a rating")
    def delete_rating(movie_id: int, user_id: UserId, session: SessionDep):
        feedback.delete_feedback(session, Rating, user_id, movie_id)

    @router.put("/reactions/{movie_id}", response_model=ReactionOut, summary="Like or dislike a movie",
                responses={201: {"model": ReactionOut, "description": "Created"}, 404: {"description": "Unknown movie"}})
    def put_reaction(movie_id: int, body: ReactionIn, user_id: UserId, session: SessionDep, response: Response):
        row, created = feedback.put_reaction(session, user_id, movie_id, body.reaction)
        response.status_code = status.HTTP_201_CREATED if created else status.HTTP_200_OK
        return ReactionOut(movie_id=row.movie_id, reaction=row.reaction, created_at=row.created_at,
                           updated_at=row.updated_at)

    @router.delete("/reactions/{movie_id}", status_code=204, summary="Remove a like/dislike")
    def delete_reaction(movie_id: int, user_id: UserId, session: SessionDep):
        feedback.delete_feedback(session, Reaction, user_id, movie_id)

    @router.post("/events", response_model=EventsOut, status_code=202, summary="Record watch events",
                 description="1–100 events. Events whose `event_id` was already recorded are skipped and "
                             "listed in `duplicates`.")
    def post_events(body: EventsIn, user_id: UserId, session: SessionDep):
        return feedback.add_events(session, user_id, body.events)

    @router.get("/history", response_model=list[HistoryItem], summary="Ratings, reactions and events, newest first")
    def get_history(user_id: UserId, session: SessionDep, limit: Annotated[int, Query(ge=1, le=500)] = 50):
        return feedback.history(session, user_id, limit)

    @router.get("/profile", response_model=ProfileOut, summary="Viewing profile derived from feedback")
    def get_profile(user_id: UserId, session: SessionDep):
        return feedback.profile(session, user_id)

    @router.get("/feedback", response_model=list[FeedbackState], summary="Your feedback on specific movies")
    def get_feedback(
        user_id: UserId, session: SessionDep,
        movie_ids: Annotated[list[int], Query(min_length=1, max_length=MAX_FEEDBACK_IDS)],
    ):
        return feedback.feedback_state(session, user_id, movie_ids)

    @router.get("/recommendations", response_model=RecommendationsOut, summary="Personal recommendations")
    def get_recommendations(
        user_id: UserId, session: SessionDep, store: ModelStoreDep, k: Annotated[int, Query(ge=1, le=100)] = 10
    ):
        return recommendations_out(session, user_id, k, store.get())

    return router
