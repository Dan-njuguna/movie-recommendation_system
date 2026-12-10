"""
The FastAPI application: JSON API, Stoplight Elements docs at /docs and the web UI at /.

AUTHOR: Dan Njuguna
DATE: 13-04-2025
"""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from movie_recommendation_system import __version__
from movie_recommendation_system.api.deps import me, user_by_service
from movie_recommendation_system.api.docs import stoplight_elements_html
from movie_recommendation_system.api.routers import admin, auth, health, legacy, movies, users
from movie_recommendation_system.config import Settings, get_settings
from movie_recommendation_system.registry import ModelStore, NoActiveModel

STATIC_DIR = Path(__file__).parent / "static"

TAGS = [
    {"name": "Auth", "description": "Create an account and get a bearer token."},
    {"name": "Me", "description": "The logged-in user's feedback, history and recommendations (bearer token)."},
    {"name": "Users", "description": "The same operations for any user id, for trusted backends (`X-API-Key`)."},
    {"name": "Movies", "description": "Public catalogue: browse, search and find similar movies."},
    {"name": "Recommendations", "description": "Legacy endpoint from 0.2 (`X-API-Key`)."},
    {"name": "Admin", "description": "Model versions (admin `X-API-Key`)."},
    {"name": "Health", "description": "Service status."},
]

def no_active_model(_request: Request, exc: NoActiveModel):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    docs_enabled = settings.docs_enabled

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = ModelStore(settings.model_reload_seconds)
        app.state.model_store = store
        await asyncio.to_thread(store.start)
        try:
            yield
        finally:
            await asyncio.to_thread(store.stop)

    app = FastAPI(
        title="MR API",
        description=(
            "Recommends movies from a matrix-factorization model that keeps learning: ratings, likes "
            "and watch behaviour personalise results immediately and feed periodic retraining."
        ),
        version=__version__,
        openapi_tags=TAGS,
        lifespan=lifespan,
        docs_url=None,
        openapi_url="/openapi.json" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
    )

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(users.build_router(me, "/me", "Me"))
    app.include_router(users.build_router(user_by_service, "/users/{user_id}", "Users"))
    app.include_router(movies.router)
    app.include_router(legacy.router)
    app.include_router(admin.router)
    app.add_exception_handler(NoActiveModel, no_active_model)

    if docs_enabled:
        @app.get("/docs", include_in_schema=False)
        def docs():
            return stoplight_elements_html("/openapi.json", f"{app.title} – reference")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(page.replace("<!-- API_DOCS_ENABLED -->", "true" if docs_enabled else "false"))

    return app


app = create_app()
