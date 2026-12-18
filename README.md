# MR

This documentation will not carry the heavy lifting for why I opted for Matrix Factorization formula, however, it is important to highlight that the recommender system I have created is `collaborative filtering` model. It gets the similarity in user trends and recommends the movies based on the trends. Further, it is important to note that the `IMDB Movie Dataset` is publicly available on Kaggle. Just check it out!

## What it does
- **Web app at `/`:** browse and search the catalogue (MovieLens plus newly synced releases), get recommendations under **For you**, save a watchlist, and manage your account and activity. Movie details include IMDb and TMDB links, ratings, reactions, and watched controls.
- **Movie posters:** the browser resolves each title by its IMDb ID and loads the matching poster from IMDb’s image CDN. Titles without an available poster show a title card.
- **Trailers and media:** movie details link to the IMDb video gallery. Set `MRS_TMDB_READ_TOKEN` to a TMDB API Read Access Token to add TMDB artwork, synopsis, runtime, original language, keywords, and direct trailer links where available. MR exposes these through `GET /movies/{movie_id}/media` and caches successful lookups in API worker memory. Set the token server-side in `.env` and recreate the API service with `docker compose up -d` (use `-f docker-compose.dev.yml` for development).
- **Keeps the catalogue current:** the `catalog` service (`movie-recommender sync-movies --every 12h`) adds new releases from TMDB and, if you opt in, recent well-voted movies from IMDb's datasets. It matches movies by TMDB and IMDb ID, so nothing is added twice, and refreshes votes on each run.
  - New movies are recommendable straight away: about 20% of each list (`MRS_NEW_RELEASE_SHARE`) is reserved for movies the model has not learned yet, ranked by genre match with what you liked (or your favourite genres), their TMDB/IMDb rating and how recent they are. They show `source = "new"`.
  - Once people rate them, the next retrain learns them like any other movie.
  - Everything is shown on the app's 1–5 scale. IMDb/TMDB scores (1–10) are shrunk when they have few votes and mapped to 1–5 by a calibration that each IMDb sync learns from movies in both catalogues, so an IMDb 8.4 reads as about 3.9, as MovieLens raters would give it. External scores never feed training.
  - TMDB needs `MRS_TMDB_READ_TOKEN`. IMDb needs `MRS_IMDB_SYNC=true`; its data is licensed for personal and non-commercial use only, and each run streams about 200 MB.
  - Run once by hand with `movie-recommender sync-movies` (add `--source tmdb` or `--source imdb`). Admins can see recent runs at `GET /admin/catalog`.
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

Design and decisions: [docs/specs/0001-self-learning-recommendations.md](docs/specs/0001-self-learning-recommendations.md) and [docs/specs/0002-catalogue-sync.md](docs/specs/0002-catalogue-sync.md).

## Project layout
```text
src/mrs/
├── api/            # FastAPI app, routers, schemas, Stoplight docs page, static web UI
├── auth/           # passwords (argon2), JWT tokens, API keys, accounts
├── db/             # SQLAlchemy engine and tables, Alembic migrations
├── recommend/      # feedback signals, similarity/quality, per-user fold-in, hybrid engine
├── model/          # MatrixFactorization model
├── pipelines/      # training/retraining with the promotion gate, `init` bootstrap, DVC stages (experiment.py)
├── data/           # dataset and feature-engineering helpers
├── ingest/         # catalogue sync from TMDB (discover API) and IMDb (dataset dumps)
├── catalog.py      # movies.csv + links.csv + synced movies (titles, genres, IMDb/TMDB links)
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

Use the production image by default:

```bash
git clone https://github.com/Dan-njuguna/movie-recommendation_system.git && cd movie-recommendation_system
cp .env.example .env          # optional
docker compose up -d --build
```

For Docker development, run the development Compose file directly:

```bash
docker compose -f docker-compose.dev.yml up --build --watch
```

`ui.Dockerfile` builds React from source. In the production stack, [Caddyfile](Caddyfile) serves the UI and proxies API requests to `api:8000` on the Compose network. With local defaults, open <http://localhost/>. The development stack uses Nginx on <http://localhost:3000/>. The API uses `prod.Dockerfile` or `dev.Dockerfile`.

With `--watch`, Python changes reload the API and frontend changes rebuild the UI service. The development stack uses its own Compose project and data volumes. The two stacks have different default HTTP ports. Set `MRS_PORT` to override the port for either stack.

- **What starts:**
  1. `init` runs the Alembic migrations, registers the baseline model, and then exits.
  2. `api` serves the JSON API on the Compose network.
  3. `ui` serves the web app and forwards API requests on the host port selected by `MRS_PORT`.
  4. `trainer` retrains every 6 h.
  5. `catalog` syncs new movies every 12 h (does nothing until a source is configured).
- **Where data lives:** the `db`, `models` and `logs` volumes survive `docker compose down`. Use the same `-f` options when stopping the development stack.
- **Pages:**
  - Web app: <http://localhost/> in the default stack, or <http://localhost:3000/> in development
- **Logs:** `docker compose logs -f ui api trainer catalog`

Create an API key for a backend service or admin (printed once):
```bash
docker compose exec api movie-recommender api-key create --name my-backend          # act for any user
docker compose exec api movie-recommender api-key create --name ops --admin          # also manage models
```

A plain API image run initializes the API with its entrypoint. Use Compose to run the separately built UI and API together.

#### Public production HTTPS

Point your domain’s DNS record at the server and allow inbound TCP ports 80 and 443. Add the hostname to the server’s `.env`:

```dotenv
MRS_ENV=prod
MRS_SITE_ADDRESS=mr.example.com
```

Run `docker compose up -d --build --wait` on the production server. Caddy obtains and renews the certificate, redirects HTTP to HTTPS, and serves both the UI and API at the configured hostname. Keep the `caddy_data` volume across releases so Caddy retains its certificates. Omit `MRS_SITE_ADDRESS` for local HTTP testing. [Caddy HTTPS setup](https://caddyserver.com/docs/quick-starts/https)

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

Set `MRS_ENV=prod` or `MRS_ENV=staging` in `.env` when using the base Compose file. The shell can override that value, for example `MRS_ENV=staging docker compose up -d --build`. To enable docs in staging, add `MRS_ENABLE_DOCS=true` to `.env`. Apply environment changes with `docker compose up -d` so Compose can recreate the containers. The development Compose file explicitly sets `MRS_ENV=dev` and enables reload. For a non-Docker run, use `MRS_ENV=staging uv run --locked movie-recommender serve`.

The web UI and JSON API are available in every environment. The default database is SQLite. PostgreSQL deployments need to supply the Psycopg 3 driver in their environment or image before setting a `postgresql+psycopg://` URL.

### Model loading

Each worker warms the active version during startup and reports the version it is serving at `/health`. If no model loads, `/health` returns 503 and the worker keeps checking in the background. Promotions and admin rollbacks are picked up on the next background check, controlled by `MRS_MODEL_RELOAD_SECONDS` (default 30 seconds), plus the time it takes to load the files. A failed refresh leaves the last good version in service. During a successful refresh, a worker briefly holds both versions in memory.

### Frontend development

MR’s React and TypeScript source is in `frontend/src/`. The entry point mounts React in Strict Mode. Pages and components own their UI, shared hooks handle requests and session state, and `api.ts` handles HTTP. The build runs ESLint, including React Hooks rules, and then TypeScript. For a non-Docker run, rebuild the checked-in JavaScript bundle after editing the frontend:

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

## Model pipeline (DVC) and CI/CD

The offline pipeline in [dvc.yaml](dvc.yaml) trains and evaluates a model from the MovieLens CSVs with the hyperparameters in [params.yaml](params.yaml). It needs no database, and the same commit always gives the same numbers.

```bash
uv run dvc repro                     # train -> models/candidate/, evaluate -> metrics/
uv run dvc metrics diff main         # compare with main
uv run dvc params diff main
uv run dvc plots diff main           # HTML plots in dvc_plots/
```

- **`train`:** the same training code and deterministic hash split as `retrain`; writes `models/candidate/` (DVC-cached, not in git) and `metrics/train.json`.
- **`evaluate`:** RMSE/MAE on the held-out ratings; the **promotion gate** against the committed `models/versions/baseline` on ratings neither model trained on (pass when candidate RMSE ≤ baseline × 1.02); and ranking quality of the model term (precision, recall, NDCG at 1/5/10/20, catalogue coverage). Writes `metrics/eval.json` and `metrics/plots/`.
- Commit `dvc.lock` and `metrics/` with any change that affects the model, so the next comparison starts from the right numbers.

**GitHub Actions**

| Workflow | When | What |
|---|---|---|
| [CI](.github/workflows/ci.yml) | every push and PR | `pytest`; frontend lint, type check and build; both Docker images build; Compose files validate |
| [Model](.github/workflows/model.yml) | PRs and `main` pushes touching data, model code, params or the pipeline | `dvc repro` on this branch and on the base branch (same runner, because training is not bit-identical across machines), then a **CML comment** on the PR: gate vs the baseline, metric deltas vs the base branch, ranking at k, params diff. Uploads the candidate model and a ranking chart as artifacts; **fails if the gate fails** |
| [Release images](.github/workflows/release.yml) | `main` and `v*.*.*` tags | builds and pushes `ghcr.io/<owner>/<repo>-api` and `-ui` (tags: branch, version, short SHA) |

**Optional DVC remote.** The data is small enough to stay in git, so CI retrains from scratch and needs no remote. To keep trained models between runs (and skip retraining when nothing changed), add an S3-compatible bucket: set the repository variable `DVC_REMOTE_URL` (e.g. `s3://my-bucket/mrs`) and the secrets `DVC_AWS_ACCESS_KEY_ID` / `DVC_AWS_SECRET_ACCESS_KEY`. The Model workflow then pulls before `dvc repro` and pushes from `main`. Locally: `uv run dvc remote add -d storage s3://my-bucket/mrs` and `uv run dvc push`.

The offline candidate is for comparison; production still promotes models through `movie-recommender retrain` and its gate on live feedback.

**Commit messages** are a single [Conventional Commits](https://www.conventionalcommits.org/) line (`type(scope)?: summary`, at most 100 characters, no body or trailers). Enable the local hook with `git config core.hooksPath .githooks` (`setup.sh` does this); the CI `Commit messages` job checks every commit in a pull request.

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
The version lives in one place, `version` in `pyproject.toml`, and follows [Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`). The package reads it at runtime (`mrs.__version__`, `movie-recommender --version`, and the API docs), so never edit it anywhere else. Bump it with uv, which also updates `uv.lock`:

```bash
uv version --bump patch   # bug fixes only:               0.3.0 -> 0.3.1
uv version --bump minor   # new, backward-compatible:     0.3.0 -> 0.4.0
uv version --bump major   # breaking changes:             0.3.0 -> 1.0.0
uv version                # show the current version
```

While the version is `0.x`, the API is not considered stable, and breaking changes bump the minor version. Move to `1.0.0` once the API and CLI are stable.
