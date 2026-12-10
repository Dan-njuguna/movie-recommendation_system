# MR

This documentation will not carry the heavy lifting for why I opted for Matrix Factorization formula, however, it is important to highlight that the recommender system I have created is `collaborative filtering` model. It gets the similarity in user trends and recommends the movies based on the trends. Further, it is important to note that the `IMDB Movie Dataset` is publicly available on Kaggle. Just check it out!

## What it does
- **Web app at `/`:** browse and search the MovieLens catalogue, get recommendations under **For you**, save a watchlist, and manage your account and activity. Movie details include IMDb and TMDB links, ratings, reactions, and watched controls.
- **Learns from feedback:**
  - A like or rating changes your next recommendations straight away, through similarity to what you liked.
  - After 3 signals, your personal model embedding is refitted on the fly.
  - Watch behaviour counts too: finishing a movie is treated as a 4, quitting before 20% as a 2.
- **Retrains itself:**
  - The `trainer` service retrains every 6 h once at least 100 new signals have arrived.
  - A new model can replace the current one when its error is at most 2% worse on ratings neither trained on. The first model and candidates with no shared holdout rows can be promoted without a comparison. An unverifiable active holdout blocks automatic promotion.
  - Each API worker checks for a new version every 30 s by default. It keeps serving the current model while the replacement loads, then switches without a restart.
- **Ranking:** a blend of the trained model, similarity to your likes, and a Bayesian average rating. Movies that many people rate 1 sink and movies that many people rate 5 rise. Movies you have already rated, reacted to or watched are never recommended.
- **API reference:** Stoplight Elements at `/docs`, plus `/redoc` and `/openapi.json`, when enabled for the environment.

Design and decisions: [docs/specs/0001-self-learning-recommendations.md](docs/specs/0001-self-learning-recommendations.md).

## Project layout
```text
src/movie_recommendation_system/
├── api/            # FastAPI app, routers, schemas, Stoplight docs page, static web UI
├── auth/           # passwords (argon2), JWT tokens, API keys, accounts
├── db/             # SQLAlchemy engine and tables, Alembic migrations
├── recommend/      # feedback signals, similarity/quality, per-user fold-in, hybrid engine
├── model/          # MatrixFactorization model
├── pipelines/      # training/retraining with the promotion gate, `init` bootstrap
├── data/           # dataset and feature-engineering helpers
├── catalog.py      # movies.csv + links.csv (titles, genres, IMDb/TMDB links)
├── registry.py     # model versions on disk, active-version pointer, hot reload
├── cli.py          # the `movie-recommender` command
└── config.py       # paths and MRS_* settings (.env supported)
data/               # MovieLens CSVs
models/versions/    # one folder per model version (baseline is committed)
db/                 # SQLite database and generated JWT secret (not committed)
tests/              # pytest suite on a tiny synthetic dataset
```

The package reads `data/`, `models/`, `db/` and `logs/` from the current directory. Run commands from the project root, or set `MRS_HOME`. Configuration is through `MRS_*` environment variables or a `.env` file; see [.env.example](.env.example). Every setting has a working default.

## Quick start
**NOTE:** You need [Docker](https://docs.docker.com/get-docker/) for option A, or [uv](https://docs.astral.sh/uv/getting-started/installation/) for option B. Dependencies are pinned in `uv.lock`, and PyTorch is the CPU-only build.

### Option A: Docker
```bash
git clone https://github.com/Dan-njuguna/movie-recommendation_system.git && cd movie-recommendation_system
cp .env.example .env          # optional
docker compose up -d --build
```
- **What starts:**
  1. `init` runs the Alembic migrations, registers the baseline model, and then exits.
  2. `api` serves the web app on port 7999.
  3. `trainer` retrains every 6 h.
- **Where data lives:** the `db`, `models` and `logs` volumes, so it survives `docker compose down` (add `-v` to wipe it).
- **Pages:**
  - Web app: <http://localhost:7999/>
- **Logs:** `docker compose logs -f api trainer`

Create an API key for a backend service or admin (printed once):
```bash
docker compose exec api movie-recommender api-key create --name my-backend          # act for any user
docker compose exec api movie-recommender api-key create --name ops --admin          # also manage models
```

A plain `docker run` works too: the image's entrypoint runs `movie-recommender init` first.

### Option B: local environment
```bash
uv run --locked movie-recommender serve      # install dependencies, initialize, and serve
```

`uv run` uses `.venv` without activating it. To activate it instead, run `source .venv/bin/activate` in bash/zsh or `source .venv/bin/activate.fish` in fish.

Open <http://localhost:8000/>. Add `--reload` in development. To prepare the database and model separately, run `uv run --locked movie-recommender init`, then start with `serve --no-init`. The `./setup.sh` script also installs and initializes without starting the server.

### Application environments

| `MRS_ENV` | API docs | `serve --reload` |
|---|---|---|
| `dev` (local default) | Enabled by default | Available |
| `staging` | Disabled by default. Set `MRS_ENABLE_DOCS=true` to enable. | Disabled |
| `prod` (Docker default) | Disabled, including `/openapi.json` | Disabled |

The web UI and JSON API are available in every environment. Set `MRS_ENV` in `.env` for Compose or pass it explicitly, for example `MRS_ENV=staging uv run --locked movie-recommender serve`. Restart the API after changing either setting. The default database is SQLite. PostgreSQL deployments need to supply the Psycopg 3 driver in their environment or image before setting a `postgresql+psycopg://` URL.

### Model loading

Each worker warms the active version during startup and reports the version it is serving at `/health`. If no model loads, `/health` returns 503 and the worker keeps checking in the background. Promotions and admin rollbacks are picked up on the next background check, controlled by `MRS_MODEL_RELOAD_SECONDS` (default 30 seconds), plus the time it takes to load the files. A failed refresh leaves the last good version in service. During a successful refresh, a worker briefly holds both versions in memory.

### Frontend development

MR’s React and TypeScript source is in `frontend/src/`. FastAPI serves the built bundle at `/`, so the regular startup command and Docker image require only the Python runtime. After editing the frontend source, rebuild the checked-in JavaScript bundle:

```bash
cd frontend
npm ci
npm run build
```

## Using the API
| Who | How | Routes |
|---|---|---|
| End users | `POST /auth/register`, then `POST /auth/token` (form fields `username`, `password`), then `Authorization: Bearer <token>` | `/me`, `/me/watchlist`, `/me/watch-history/{movie_id}`, `/me/ratings/{movie_id}`, `/me/reactions/{movie_id}`, `/me/events`, `/me/history`, `/me/profile`, `/me/feedback`, `/me/recommendations` |
| Backend services | `X-API-Key: <key>` | the same routes under `/users/{user_id}/...`, plus legacy `POST /recommendations` |
| Admins | admin `X-API-Key` | `/admin/models`, `/admin/models/{version}/activate` |
| Anyone | – | `/movies`, `/movies/{id}`, `/movies/{id}/similar`, `/genres`, `/health`, `/docs` when enabled |

- **Watch events:** each event needs a unique `event_id` from the client (a UUID); repeats are ignored. Example: `{"events": [{"event_id": "…uuid…", "movie_id": 1, "event": "progress", "position_seconds": 1800, "duration_seconds": 4860, "client": "web"}]}`.
- **Event types:** `start`, `progress`, `complete` and `abandon`.
- **Account:** `PATCH /me` updates display name and favorite genres. The recommender continues to learn from activity such as ratings, reactions, and watch events.
- **Watchlist:** `GET /me/watchlist` lists saved movies. Use `PUT` and `DELETE` on `/me/watchlist/{movie_id}` to add and remove a title.
- **Undo watched:** `DELETE /me/watch-history/{movie_id}` removes the signed-in user’s watch events for that title and invalidates the cached personal embedding. Ratings and reactions are preserved.

## Commands
```bash
uv run movie-recommender init                       # migrate the DB and make sure a model is active
uv run movie-recommender retrain                    # retrain if ≥ 100 new signals; promote if it passes the gate
uv run movie-recommender retrain --force            # retrain now (`train` is an alias)
uv run movie-recommender retrain --every 6h         # keep retraining on a schedule
uv run movie-recommender versions                   # list model versions
uv run movie-recommender activate <version>         # roll back / switch the active model
uv run movie-recommender predict 1 --top-k 5        # recommendations in the terminal
uv run movie-recommender api-key create|list|revoke
uv run movie-recommender db upgrade|downgrade|current
uv run movie-recommender db revision -m "add x"     # new migration after changing db/tables.py
uv run pytest                                       # tests
```

To add a package, run `uv add <package>`. To upgrade everything, run `uv lock --upgrade && uv sync`.

## Versioning
The version lives in one place, `version` in `pyproject.toml`, and follows [Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`). The package reads it at runtime (`movie_recommendation_system.__version__`, `movie-recommender --version`, and the API docs), so never edit it anywhere else. Bump it with uv, which also updates `uv.lock`:

```bash
uv version --bump patch   # bug fixes only:               0.3.0 -> 0.3.1
uv version --bump minor   # new, backward-compatible:     0.3.0 -> 0.4.0
uv version --bump major   # breaking changes:             0.3.0 -> 1.0.0
uv version                # show the current version
```

While the version is `0.x`, the API is not considered stable, and breaking changes bump the minor version. Move to `1.0.0` once the API and CLI are stable.
