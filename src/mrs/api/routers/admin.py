"""Model versions and catalogue sync status (admin API key)."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select

from mrs import registry
from mrs.api.deps import SessionDep, admin_key
from mrs.api.schemas import CatalogStatusOut, CatalogSyncOut, ModelVersionOut
from mrs.catalog import get_catalog
from mrs.db.tables import ApiKey, CatalogSync, ModelVersion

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


@router.get("/catalog", response_model=CatalogStatusOut, summary="Catalogue size and recent TMDB/IMDb syncs")
def catalog_status(_: Admin, session: SessionDep, limit: int = 20):
    catalog = get_catalog()
    rows = session.scalars(select(CatalogSync).order_by(CatalogSync.started_at.desc()).limit(min(max(limit, 1), 100)))
    return CatalogStatusOut(
        movielens_movies=len(catalog.movies) - len(catalog.external),
        synced_movies=len(catalog.external),
        recent_syncs=[CatalogSyncOut.model_validate(r) for r in rows],
    )
