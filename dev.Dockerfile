FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY README.md docker-entrypoint.sh ./
COPY src ./src
COPY data ./data
COPY models ./models
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen
RUN mkdir -p data logs models db

ENV PATH="/app/.venv/bin:$PATH" \
    MRS_HOME=/app \
    MRS_ENV=dev \
    MRS_INIT_ON_START=1

EXPOSE 8000
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["movie-recommender", "serve", "--host", "0.0.0.0", "--port", "8000", "--reload", "--no-init"]
