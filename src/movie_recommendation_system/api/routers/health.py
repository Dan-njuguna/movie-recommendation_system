"""Liveness/readiness."""

from fastapi import APIRouter, Response, status
from sqlalchemy import text

from movie_recommendation_system import __version__
from movie_recommendation_system.api.deps import ModelStoreDep
from movie_recommendation_system.api.schemas import HealthOut
from movie_recommendation_system.db.engine import session_scope
from movie_recommendation_system.registry import NoActiveModel

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthOut, summary="Service health",
            responses={503: {"model": HealthOut, "description": "Database or model unavailable"}})
def health(response: Response, store: ModelStoreDep):
    try:
        with session_scope() as session:
            session.execute(text("SELECT 1"))
        model_version = store.get().version
    except NoActiveModel as e:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthOut(status="unavailable", version=__version__, model_version=None, detail=str(e))
    except Exception as e:  # database unreachable
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthOut(status="unavailable", version=__version__, model_version=None, detail=type(e).__name__)
    return HealthOut(status="ok", version=__version__, model_version=model_version)
