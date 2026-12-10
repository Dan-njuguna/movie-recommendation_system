FROM python:3.13-slim

# uv binary from the official image (pinned to the version that wrote uv.lock)
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

# Install dependencies first (cached layer): CPU-only torch comes from uv.lock,
# dev tools (ipykernel) are skipped.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY README.md docker-entrypoint.sh ./
COPY src ./src
COPY data ./data
COPY models ./models
# Install the package itself (non-editable, so the venv is self-contained)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable
RUN mkdir -p data logs models db

# MRS_HOME is where the package looks for data/, models/, db/ and logs/
ENV PATH="/app/.venv/bin:$PATH" \
    MRS_HOME=/app \
    MRS_ENV=prod \
    MRS_INIT_ON_START=1

# EXPOSE THE API PORT
EXPOSE 8000

# Runs `movie-recommender init` (Alembic migrations + an active model) before the command.
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["uvicorn", "mrs.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
