"""Model version management (admin API key)."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select

from movie_recommendation_system import registry
from movie_recommendation_system.api.deps import SessionDep, admin_key
from movie_recommendation_system.api.schemas import ModelVersionOut
from movie_recommendation_system.db.tables import ApiKey, ModelVersion

router = APIRouter(prefix="/admin", tags=["Admin"])
Admin = Annotated[ApiKey, Depends(admin_key)]


def _out(row: ModelVersion) -> ModelVersionOut:
    return ModelVersionOut.model_validate(row, from_attributes=True)


@router.get("/models", response_model=list[ModelVersionOut], summary="List model versions")
def list_models(_: Admin, session: SessionDep):
    rows = session.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc())).all()
    return [_out(r) for r in rows]


@router.post("/models/{version}/activate", response_model=ModelVersionOut, summary="Activate (roll back to) a version")
def activate_model(version: str, _: Admin, session: SessionDep):
    try:
        registry.activate(session, version)
    except ValueError as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from None
    session.flush()
    return _out(session.get(ModelVersion, version))
