# 0001 — Self-learning recommendations, auth, web UI and Stoplight API docs

**Status:** Implemented (0.3.0)
**Date:** 2026-12-10

## Problem
The recommender is a static snapshot. One model was trained once on the MovieLens CSVs (610 users, 9,724 rated movies, about 100k ratings, 0.5–5 stars), and nothing the API sees ever changes it:
- There is nowhere to record what a user rated, liked or watched.
- Users not in the CSV get a 404.
- Recommendations include movies the user has already rated.
- There is no "more like this".
- Retraining is a manual job that overwrites `models/` in place. Nothing checks that the new model is better, and the running API never picks it up.
- The API has no authentication.
- The docs use Swagger UI, and Stoplight Elements is wanted.

## Decisions (from review)
1. **Rating scale is 1–5:** 1 = least liked, 5 = favourite. The API accepts 1.0–5.0 in 0.5 steps. Movies rated low by many people must be recommended less, and movies rated high by many people more. Implicit signals map onto the same scale: `like` → 5, `dislike` → 1, completed watch (progress ≥ 0.9) → 4, abandoned below 20% → 2. MovieLens 0.5 ratings stay as they are in the training data.
2. **Retraining has two loops:**
   - **Global model:** retrains when at least 100 new signals have arrived (checked every 6 h).
   - **Per user:** personalisation updates as often as possible, on the next request after any new signal from that user (see §4, user fold-in).
3. **Authentication:** two systems. Recommended design:
   - **User accounts with JWT bearer tokens:** OAuth2 password flow, argon2-hashed passwords. Users act only on their own data, through `/me/...`.
   - **API keys** in the `X-API-Key` header for trusted backends and admins. Keys are stored hashed. A service key can act for any user through `/users/{id}/...`; an admin key can also manage model versions.
4. **API docs:** Stoplight Elements.
5. **Migrations:** Alembic, run as a Docker initialisation step.
6. **Event deduplication:** every watch event carries a required client-generated `event_id`, and repeats are ignored.
7. **Movie links and web UI** (added during review): movies carry IMDb and TMDB links from `links.csv`. A simple built-in web UI lets a brand-new user sign up, browse and search movies, rate, like and mark movies watched, and watch their recommendations update.

## Goals / Non-goals
**Goals**
- Store ratings, likes and dislikes, and watch events per user, deduplicated.
- Expose each user's history and profile.
- Hybrid recommendations: model + similarity to liked movies + global quality.
  - Exclude movies the user has already seen.
  - Cold start for brand-new users.
  - Personalisation updates immediately.
- `GET /movies/{id}/similar`.
- Versioned automatic retraining with a promotion gate and hot reload.
- JWT users and API keys.
- Stoplight Elements at `/docs`.
- Alembic migrations run at container start.

**Non-goals**
- Refresh tokens, password reset, OAuth social login and rate limiting.
- Movies outside the MovieLens catalogue (superseded by [0002](0002-catalogue-sync.md)).
- Incremental fine-tuning of the whole model.
- A/B tests or bandits.
- `tags.csv`.
- Movie posters. TMDB images need an API key; a later `MRS_TMDB_API_KEY` setting can add them.
- A JavaScript build toolchain or SPA framework.

## Approach

### 1. Storage
- **Database:** SQLAlchemy 2.0. The URL is `MRS_DATABASE_URL`, defaulting to `sqlite:///<MRS_HOME>/db/mrs.sqlite3`, with WAL mode and a 5 s busy timeout.
- **Migrations:** Alembic, with its environment shipped inside the package (`mrs/db/migrations`) so it works from the installed wheel in Docker. It uses `render_as_batch` for SQLite.

**Tables (migration `0001_initial`)**

| Table | Key columns |
|---|---|
| `users` | `id` (assigned from 100001 up, so it never collides with MovieLens IDs 1–610), `username` (unique), `password_hash`, `is_active`, `created_at` |
| `api_keys` | `id`, `name`, `prefix` (unique, first 12 chars of the key), `key_hash` (SHA-256), `is_admin`, `created_at`, `last_used_at`, `revoked_at` |
| `ratings` | Primary key `(user_id, movie_id)`. `rating`, `created_at`, `updated_at` |
| `reactions` | Primary key `(user_id, movie_id)`. `reaction` (`like` \| `dislike`), `created_at`, `updated_at` |
| `watch_events` | `id`, `event_id` (unique), `user_id`, `movie_id`, `event` (`start` \| `progress` \| `complete` \| `abandon`), `position_seconds`, `duration_seconds`, `progress`, `client`, `context` (JSON, ≤ 4 KB), `occurred_at`, `created_at`. Indexed on `(user_id, created_at)`. |
| `recommendation_log` | `id`, `user_id`, `movie_id`, `rank`, `score`, `source`, `model_version`, `created_at` |
| `model_versions` | `version`, `status` (`active` \| `rejected` \| `retired` \| `pruned`), `created_at`, `data_cutoff`, `n_ratings`, `n_users`, `n_movies`, `rmse`, `gate_candidate_rmse`, `gate_active_rmse`, `gate_rows`, `params` (JSON) |
| `user_embeddings` | Primary key `(user_id, model_version)`. `vector` (float32 bytes), `n_signals`, `signals_until`, `updated_at` |

### 2. Training table
For each `(user, movie)` the training table holds one value. Later sources override earlier ones:
1. `ratings.csv`
2. Implicit signals mapped onto the 1–5 scale (Decision 1)
3. Explicit DB ratings

### 3. Similarity and quality (artifact `similarity.npz`, built per version)
- **Movie similarity:** `sim(a, b) = 0.8 · cf_cosine + 0.2 · genre_jaccard`.
  - `cf_cosine` compares movies' mean-centred rating vectors (scipy sparse, computed in 1,000-row chunks).
  - When either movie has fewer than 3 ratings, `cf_cosine` is 0, so the pair is matched on genres alone and ranks below pairs that are genuinely co-rated.
  - The top 50 neighbours per movie are kept.
- **Quality:** a Bayesian average rating per movie, `(C·μ + Σr) / (C + n)` with C = 20 and μ the global mean, scaled to [0, 1] by `(avg − 1) / 4`. A movie that many people rate 1 ends up near 0, and one that many people rate 5 ends up near 1. One or two ratings barely move a movie away from the global mean.

### 4. Recommendation engine
**Inputs for user `u`**
- **Seen:** rated (CSV or DB), reacted to, completed, or progress ≥ 0.9. Seen movies are excluded.
- **Liked set `L(u)`:** rating ≥ 4, a like, or completed. Most recent 50.
- **User embedding** (the model term), from the first of these that applies:
  - the user is in the trained model and has no signal since `data_cutoff` → the trained embedding;
  - otherwise, the user has at least 3 signals → **fold-in**: optimise only that user's embedding (movie embeddings and MLP frozen), starting from the trained embedding or the mean user embedding. Adam, 100 steps, MSE plus L2 pull toward the starting point (about 20 ms on CPU). The result is cached in `user_embeddings` and recomputed lazily when the user's latest signal is newer than `signals_until`, or the active version changed;
  - otherwise none.

**Scoring.** Each term is scaled to [0, 1] across candidates (`m` = model, `s` = mean neighbour similarity to `L(u)`, `q` = quality):

| Available terms | Score |
|---|---|
| model and similarity | `0.60m + 0.25s + 0.15q` |
| model only | `0.85m + 0.15q` |
| similarity only | `0.75s + 0.25q` |
| neither (cold start) | `q` (`source = "popular"`) |

- Each item's `source` is its largest weighted term: `model`, `similarity` or `popular`.
- Every served list is logged.

### 5. Versions, retraining, promotion, hot reload
**Layout:** `models/versions/<version>/{weights.pth, architecture.json, user_mapping.json, movie_mapping.json, similarity.npz, metrics.json, holdout.npy}`. Older versions may predate the holdout manifest.
- The current flat files move to `versions/baseline/`.
- `models/movie_title_map.json` is no longer needed; the catalogue is read from `data/movies.csv`.

**`movie-recommender init`** is the Docker initialisation step and is also run by `setup.sh`:
1. `alembic upgrade head`.
2. If no version is registered: register `versions/baseline` (building `similarity.npz` if missing) as active, or, if there is no baseline, train one with `retrain --force`.
3. Idempotent.

**`movie-recommender retrain [--force] [--every 6h] [--min-new-signals 100] [--epochs --batch-size --embedding-size]`**
1. Take an exclusive filesystem lock, released by the operating system when the process exits.
2. Skip if fewer than N new signals since the active version's `data_cutoff`, unless `--force`.
3. Build the training table; split 80/20 with seed 42.
4. Train in `versions/.tmp-<version>`, build similarity, then rename into place.
5. **Gate:** compute RMSE for the candidate and the active model on the new holdout rows that the active model can score. Promote if `candidate ≤ active × 1.02`, or if there is no active model or no overlap. If the active model's split is unknown, reject automatic promotion and retain the candidate for manual review.
6. Promotion is one transaction: the old version becomes `retired`, the new one `active`.
7. Prune to the newest 5 versions plus the active one; deleted versions become `pruned`.

`train` stays as an alias for `retrain --force`. `activate <version>` handles rollback.

**Hot reload:** each API worker warms the active version during FastAPI startup. One background thread per worker checks `model_versions` at the configured interval (`MRS_MODEL_RELOAD_SECONDS`, default 30), validates the replacement, and confirms the database still points to it before swapping the cached reference. Requests use one snapshot throughout scoring and response construction. A failed refresh keeps the last good model in service.

### 6. Authentication
- **Users:**
  - `POST /auth/register {username, password ≥ 8}` creates an account.
  - `POST /auth/token` (OAuth2 password form) returns an HS256 JWT valid for 60 min (`MRS_ACCESS_TOKEN_MINUTES`).
  - The secret comes from `MRS_JWT_SECRET`. If that is unset, a random secret is generated once and saved to `db/.jwt_secret` with file mode 600, so tokens survive restarts and no default secret ships.
- **API keys:**
  - `movie-recommender api-key create --name X [--admin]` prints `mrs_<random>` exactly once. `api-key list` and `api-key revoke <prefix>` manage them.
  - Keys are looked up by prefix and checked with a constant-time comparison of the SHA-256 hash.
- **Access by route:**
  - Public: `/health`, `/docs`, `/openapi.json`, `/redoc`, `/movies/*`.
  - User token: `/me/*`.
  - Service key: `/users/{id}/*` and legacy `POST /recommendations`.
  - Admin key: `/admin/*`.

### 7. API
**Paths and methods.** Each `/me/...` path also exists as `/users/{user_id}/...`, using the same handlers:

| Path | Methods |
|---|---|
| `/me` | GET |
| `/me/ratings/{movie_id}` | PUT `{rating}` (201 on create, 200 on update), DELETE |
| `/me/reactions/{movie_id}` | PUT `{reaction}`, DELETE |
| `/me/events` | POST `{events: [...]}` (1–100 events) → 202 `{accepted, duplicates: [event_id]}` |
| `/me/history?limit=50` | GET |
| `/me/profile` | GET |
| `/me/recommendations?k=10` | GET → `{user_id, model_version, items: [{movie_id, title, genres, score, source}]}` |
| `/movies/{id}` | GET |
| `/movies/{id}/similar?k=10` | GET |
| `/health` | GET (200, or 503 when there is no active model) |
| `/admin/models` | GET |
| `/admin/models/{version}/activate` | POST |
| `/recommendations` (legacy) | POST, same request; response keeps `recommendations` (titles) and adds `items` and `model_version` |

**Docs:** `/docs` serves Stoplight Elements (`@stoplight/elements` from unpkg, pinned version) pointed at `/openapi.json`. Swagger UI is turned off. Every route is tagged.

**Errors:**
- 401 for a missing or invalid credential.
- 403 for a non-admin key on `/admin`.
- 404 for an unknown movie.
- 409 for a duplicate username.
- 422 for validation failures.

### 8. Movie catalogue and web UI
**Catalogue:** `catalog.py` joins `movies.csv` with `links.csv`. Every movie in API responses has this shape:
- `movie_id`, `title`, `year` (parsed from the title), `genres[]`
- `imdb_url`: `https://www.imdb.com/title/tt<imdbId>/`
- `tmdb_url`: `https://www.themoviedb.org/movie/<tmdbId>`, or null when there is no TMDB ID

**Browsing endpoints (public):**
- `GET /movies?search=&genre=&sort=quality|title|year&page=&size=`, with `size` ≤ 100.
- `GET /genres`.

**Web UI at `/`:** plain HTML, vanilla JS and CSS shipped inside the package (`api/static/`), served by FastAPI, with no build step.
- **Sign up / log in.**
- **Browse:** search, genre filter and a paged grid. Each card shows title, year, genres, IMDb and TMDB links, a 1–5 star rating, like and dislike buttons, and a "watched" toggle.
- **For you:** recommendations with a `source` badge and a refresh button.
- **History.**

**How the UI works:**
- It talks only to the JSON API, using the user's JWT kept in `sessionStorage`.
- All text is rendered through `textContent`, so no HTML can be injected.
- "Watched" posts a `complete` event whose `event_id` comes from `crypto.randomUUID()`.
- `GET /me/feedback?movie_ids=...` returns the user's rating, reaction and watched state for the movies on screen, so the cards show it.

### 9. Docker
- **Entrypoint:** runs `movie-recommender init` when `MRS_INIT_ON_START=1` (the image default), so a plain `docker run` works.
- **Compose:**
  - A one-shot `init` service runs first.
  - `api` and `trainer` (`retrain --every 6h`) depend on it with `service_completed_successfully` and set `MRS_INIT_ON_START=0`, so the two never race on migrations.
  - `ui` builds the React frontend with `ui.Dockerfile`. Production uses Caddy for static hosting and same-origin API proxying. The development image uses Nginx. The service starts after `api` becomes healthy.
  - Named volumes `models:/app/models` and `db:/app/db`.
  - The API has a Python-based healthcheck.

## Alternatives considered
- **Postgres now:** more operations work for a single-node project. Switching requires the Psycopg 3 driver and a PostgreSQL database URL.
- **Training inside the API process:** it would starve requests, and every worker would retrain.
- **Fine-tuning the whole model per event:** expensive and unstable. Per-user fold-in gets per-person freshness at about 20 ms.
- **Model movie embeddings for similarity:** concat-plus-MLP embeddings are not trained to be cosine-meaningful.
- **Promoting every retrain:** one bad data batch would reach users.
- **Comparing RMSE across different holdouts:** not comparable as the data grows.
- **API keys only:** end users would have to share a backend key.
- **Sessions or cookies:** awkward for an API consumed by apps.
- **External identity providers (Auth0/Keycloak):** most secure, but far from "easiest". JWT + argon2 is the standard FastAPI approach.
- **`create_all` instead of Alembic:** rejected by decision 5.
- **Migrating in both api and trainer entrypoints:** races on the database, hence the one-shot `init` service.

## Changes
**Add:**
- `config.py` settings (pydantic-settings)
- `db/{engine,tables,repository}.py`, `db/migrations/**`
- `catalog.py`, `recommend/{engine,similarity,foldin}.py`, `registry.py`
- `auth/{passwords,tokens,api_keys,deps}.py`
- `api/routers/{auth,me,users,movies,admin,legacy,health}.py`, `api/docs.py`, `api/static/{index.html,app.js,style.css}`
- `docker-entrypoint.sh`, `tests/**`

**Modify:**
- `api/app.py`, `api/schemas.py`
- `pipelines/training.py`, which becomes `build_training_table` and `retrain`
- `model/matrix_factorization.py`: save and load take a directory
- `cli.py`
- `prod.Dockerfile`, `dev.Dockerfile`, `ui.Dockerfile`, `docker-compose.yml`, `docker-compose.dev.yml`, `.dockerignore`, `.gitignore`, `setup.sh`, `README.md`

**Delete:** `pipelines/prediction.py`, replaced by `recommend/engine.py`, which keeps a `recommend()` wrapper.

**Move:** `models/movie_model.pth`, `models/architecture/*` and `models/mappings/{user,movie}_mapping.json` → `models/versions/baseline/`. `models/mappings/movie_title_map.json` is deleted.

**Dependencies:** `sqlalchemy`, `alembic`, `pyjwt`, `pwdlib[argon2]`, `pydantic-settings`, `scipy`, `python-multipart`. Dev: `pytest`.

**Breaking:**
- `POST /recommendations` now needs an `X-API-Key`.
- New users get recommendations instead of a 404.
- The version becomes **0.3.0**.

## Acceptance criteria
- [ ] Registering, logging in and calling `GET /me` works. A wrong password gets 401, and a duplicate username gets 409.
- [ ] `/me/*` without a token returns 401. `/users/{id}/*` without a key, or with a revoked key, returns 401. `/admin/*` with a non-admin key returns 403.
- [ ] `PUT /me/ratings/1 {4.5}` returns 201; repeating with 3.0 returns 200 and leaves one row holding 3.0. Ratings of 0.5, 4.3 and 6 get 422, and an unknown movie gets 404.
- [ ] Posting the same `event_id` twice stores one row and reports it in `duplicates`, including duplicates within a single batch. A batch of 101 events is rejected. `progress` is derived from position and duration.
- [ ] History is ordered newest first. The profile's counts, top genres and completion rate are consistent with the history.
- [ ] Recommendations never contain a seen movie.
- [ ] A new account with no signals gets `source = "popular"` items, ordered by Bayesian quality. After one like, the next call has `similarity` items. After 3 or more signals, it has `model` items through fold-in, with no retrain.
- [ ] `/movies/1/similar` returns `k` movies other than movie 1, with scores in descending order.
- [ ] `retrain` with fewer than N new signals is a no-op. `retrain --force` creates a version row with gate metrics and marks it active or rejected. The API reports the new version on `/health` within the reload interval, without a restart.
- [ ] Only the newest 5 versions plus the active one stay on disk.
- [ ] `/docs` is Stoplight Elements, and `/openapi.json` lists every route with tags and the security schemes.
- [ ] `docker compose up` runs init, migrations included, then `api` and `trainer`. Data and models survive `down` followed by `up`.
- [ ] Movie responses include `imdb_url`, plus `tmdb_url` when known. `GET /movies?search=toy` returns Toy Story with its IMDb link. Genre filter and paging work.
- [ ] In a browser at `/`, a new user signs up, rates and likes a few movies, and marks one watched. **For you** then shows recommendations that exclude those movies. After a page reload, the cards still show the user's ratings.
- [ ] `uv run pytest` passes.

## Edge cases
- **Unknown movie in feedback:** 404, nothing stored.
- **Unknown `user_id` through a service key:** allowed. Reads return empty history or profile.
- **Duplicate events from a concurrent race:** the unique constraint wins, and the loser is reported as a duplicate.
- **Conflicting signals:** an explicit rating wins in training. A like counts as liked even alongside a low rating.
- **Liked movies with no neighbours:** the similarity term is 0. If it is 0 for every candidate, it is treated as absent.
- **`k` larger than the number of candidates:** return all candidates. **Whole catalogue seen:** return `[]`.
- **Retrain crashes:** the temporary directory is never registered and is removed on the next run.
- **Two retrains at once:** the second exits with a message because of the lock. A lock whose PID is dead is taken over.
- **No active model:** `/health` and recommendations return 503. Writes still work.
- **Fold-in diverges (NaN):** discard the result and fall back to the starting embedding.
- **Version switched mid-request:** the request uses the snapshot it started with.
- **JWT for a deactivated or deleted user:** 401.
- **`context` larger than 4 KB:** 422.
- **Future `occurred_at`:** ordering uses `created_at`.

## Test plan
Pytest. A fixture builds a temporary `MRS_HOME` with a tiny catalogue (about 30 movies, 12 users, about 200 ratings) and runs `init`, which trains a 1-epoch baseline.

**Unit**
- Training table precedence and implicit mapping.
- Bayesian quality ordering.
- Similarity: excludes self, sorted, genre-only fallback.
- Score cases.
- Fold-in changes predictions toward the user's ratings.
- Gate: promote, reject, no overlap.
- Prune.
- Password hashing.
- JWT round trip and expiry.
- API key creation, verification and revocation.

**API (`TestClient`)**
- Auth flows and 401/403/409.
- Movie list search, genre filter, paging and link fields.
- `/` serves the UI.
- Rating CRUD and validation.
- Event dedup, within and across batches.
- History and profile.
- Recommendations: exclusion, then cold start → similarity → model.
- Similar movies.
- Legacy endpoint with a key.
- Admin activate.
- Docs page and the OpenAPI security schemes.

**Integration**
- Retrain promotes, then hot reload, with a short reload interval. An unreadable replacement leaves the previous version available and is retried.

**Manual**
- `docker compose up`, an end-to-end curl session, `/docs` in a browser, and persistence across restarts.

## Rollout & rollback
- **Rollout:** one branch. Version 0.3.0. The first `init` on an existing deploy registers the baseline.
- **Bad model:** `movie-recommender activate <previous>`, or `POST /admin/models/<previous>/activate`. Each worker picks it up on its next background check, plus artifact load time.
- **Bad migration:** `alembic downgrade -1` through `movie-recommender db downgrade`.
- **Whole feature:** redeploy the 0.2.0 image and restore the flat model files from git. The DB is additive and ignored by 0.2.0.

## Implementation notes (where the build differs from the plan above)
- **Leak-free promotion gate.** Using a fresh random 80/20 split for every retrain meant most "holdout" rows were in the active model's training data, which made it look better than it was (0.92 vs 0.98 RMSE), so every candidate would have been rejected.
  - New versions split by a hash of `(user, movie)` and save the exact held-out pairs in `holdout.npy`. The gate intersects the two versions' holdouts. Older hash-based versions use their recorded split rule.
  - The baseline used sklearn's seed-42 split by row position. The gate reconstructs it only from the checksum-verified original ratings CSV and declines automatic promotion if that data has changed.
  - The gate measures matrix-factorization RMSE. The similarity index uses the full ratings table, so this is not an evaluation of the complete hybrid ranking.
  - Measured: a properly trained candidate was promoted (0.9525 vs 0.9687); a 1-epoch candidate was rejected (1.051 vs 0.955).
- **Similarity:** `cf_cosine` is 0 when either movie is sparse, instead of switching the pair to genre-only. The original rule let exact genre matches (score 1.0) outrank genuinely co-rated movies.
- **Alembic:** no `alembic.ini`. Migrations run programmatically from inside the package, and `movie-recommender db revision -m ...` replaces `alembic revision`.
- **Settings:** all `MRS_*` settings can also come from a `.env` file (`.env.example` documents them); real environment variables win. The login-timing dummy hash is generated from random bytes at startup rather than from a literal.
- **Extras not in the original plan:**
  - `DELETE` for ratings.
  - `movie-recommender versions`.
  - A `logs` volume.
  - `init` moves a 0.2.0-style flat model into `versions/baseline`, which covers old Docker volumes.
  - Stoplight Elements 9.0.30 is loaded with subresource-integrity hashes.

## Open questions
None blocking.
