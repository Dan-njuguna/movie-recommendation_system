# 0002 — Catalogue sync from TMDB and IMDb

**Status:** Implemented (0.4.0)
**Date:** 2026-12-10

## Problem
The catalogue is the MovieLens snapshot (`movies.csv` + `links.csv`). Nothing newer than the snapshot ever appears, and spec 0001 listed "movies outside the MovieLens catalogue" as a non-goal. The platform is meant to pick up new movies from IMDb and TMDB, show them, and recommend them.

A second problem follows from the first: the recommender can only score movies the model trained on. A brand-new movie has no ratings, no embedding and no collaborative-filtering neighbours, so even once it is in the catalogue the hybrid engine would never surface it.

## Decisions
1. **Sources.**
   - **TMDB** through its read API (`MRS_TMDB_READ_TOKEN`, already used for media): `GET /discover/movie` for releases in a look-back window, most popular first, plus one `GET /movie/{id}` per newly seen movie for its IMDb ID, runtime and full genre list.
   - **IMDb** has no public API. It publishes daily dataset dumps (`title.basics`, `title.ratings`) for **personal and non-commercial use only**. The IMDb source is therefore **opt-in** (`MRS_IMDB_SYNC=true` or `sync-movies --imdb`). It reads `title.ratings` first to keep titles with enough votes, then streams `title.basics` (≈200 MB compressed) once without storing it.
   - No scraping of either site.
2. **Storage:** a `catalog_movies` table (migration `0003`), not edits to the CSVs. IDs start at 1,000,001 so they never collide with MovieLens. `tmdb_id` and `imdb_id` are unique; a movie seen by both sources is one row whose `sources` lists both.
3. **Deduplication:** a movie already in MovieLens (by `links.csv` TMDB or IMDb ID) is skipped. A synced movie is matched by TMDB ID first, then IMDb ID. A source never overwrites a stored value with null, and never moves an external ID that another row holds.
4. **Genres** are mapped onto the MovieLens vocabulary (`Science Fiction`→`Sci-Fi`, `Family`→`Children`, `Music`→`Musical`, `History`/`Biography`/`Sport`→`Drama`, `News`→`Documentary`; `TV Movie` etc. dropped), because genre overlap is the only similarity signal a new movie has.
5. **Recommending movies the model has not learned yet:** reserve slots rather than force them onto the model's score scale.
   - `ceil(k × MRS_NEW_RELEASE_SHARE)` places (default 20%) are spread evenly through the list, `source = "new"`.
   - Pool: synced movies not in the active model, not seen by the user, already released.
   - Score: `0.4·affinity + 0.3·q_ext + 0.2·votes + 0.1·recency`, or `0.45·q_ext + 0.35·votes + 0.2·recency` with no affinity.
     - *affinity:* mean genre Jaccard to the user's liked movies, or to their favourite genres if they have liked nothing; scaled so the best is 1.
     - *q_ext:* vote-weighted TMDB/IMDb average, shrunk toward 6/10 with a prior of 10,000 votes, scaled to [0, 1].
     - *votes:* `log(1 + votes)` relative to the most-voted movie in the pool.
     - *recency:* halves every 120 days after release.
   - If the trained list runs short, new movies fill the rest, and vice versa.
   - Once a synced movie is rated, the existing retrain loop puts it in the training table and the next version learns an embedding for it; from then on it competes like any other movie.
6. **Freshness in the API:** each process reloads the catalogue when `(count, max(updated_at))` of `catalog_movies` changes, checked at most every `MRS_CATALOG_RELOAD_SECONDS` (default 60). The sync command refreshes its own process immediately.
7. **Scheduling:** a `catalog` Compose service runs `movie-recommender sync-movies --every 12h`, like `trainer`. A file lock (`db/.catalog-sync.lock`) stops overlapping runs. Each run and source is logged in `catalog_syncs`; one failing source does not stop the other.

## Implementation notes
- **Measured on the real IMDb dump** (2024–2026, ≥1,000 votes): 3,950 movies added in 3.5 min; recommendations with that pool take 40–150 ms. The first weighting (500-vote prior, no vote term) filled the new-movie slots with 2026 titles rated 9.8–10.0 on 1–5k votes (likely brigaded) ahead of *Dune: Part Two* (8.4, 813k votes). The 10,000-vote prior and the vote-count term fix that.

## API changes (additive)
- `MovieOut` gains `source` (`movielens` | `tmdb` | `imdb`), `release_date`, `poster_url`, `overview`, `external_rating` (1–10), `external_votes`.
- `GET /movies` gains `source=movielens|synced` and `sort=added`. `sort=quality` ranks unlearned synced movies by their shrunk external rating; `sort=year` breaks ties by release date.
- `GET /movies/{id}/similar` for a movie outside the model compares genres against model movies and synced movies.
- Recommendation items may have `source = "new"`.
- `GET /admin/catalog` (admin key): catalogue counts and recent sync runs.
- CLI: `movie-recommender sync-movies [--source all|tmdb|imdb] [--every 12h] [--days N] [--max-pages N] [--imdb]`.

## Settings
`MRS_TMDB_LOOKBACK_DAYS` (120), `MRS_TMDB_MAX_PAGES` (5), `MRS_TMDB_MIN_VOTES` (20), `MRS_IMDB_SYNC` (false), `MRS_IMDB_LOOKBACK_YEARS` (2), `MRS_IMDB_MIN_VOTES` (1000), `MRS_IMDB_DATASETS_URL`, `MRS_CATALOG_RELOAD_SECONDS` (60), `MRS_NEW_RELEASE_SHARE` (0.2).

## Alternatives considered
- **Append to `movies.csv`/`links.csv`:** the CSVs ship in the image and are the training baseline's checksum source; mutating them breaks the leak-free gate and does not survive image upgrades.
- **Put new movies on the model's score scale** (e.g. borrow embeddings of genre neighbours): invented embeddings would rank on noise; reserved slots are explainable and tunable.
- **Retrain whenever movies are added:** a movie with no ratings gets no useful embedding, so retraining buys nothing until people rate it, which the signal-count trigger already covers.
- **Scrape IMDb pages:** against IMDb's terms; the datasets are the supported route.

## Edge cases
- **TMDB window gap:** if the last successful TMDB run is older than the look-back window, the window stretches back to it (minus 7 days), capped at 3 years.
- **Details lookup fails** for one movie: skipped and counted as failed; it is retried on the next run. If every lookup fails, the run is marked failed.
- **Bad or missing token / network down:** the run is recorded as `failed` with the error; the catalogue is unchanged.
- **Unreleased movies:** never in the discover window; recommendation pools also require `release_date ≤ today` (or year ≤ this year when only the year is known).
- **No sources configured:** the `catalog` service reports both as disabled and does nothing.

## Rollback
`movie-recommender db downgrade 0002` drops both tables; the API then serves the MovieLens catalogue only. Ratings of synced movies stay in `ratings` but are ignored by the catalogue check.

## Not done
- Synced movies' posters come from TMDB; IMDb-only rows rely on the web UI's existing IMDb poster lookup.
- No removal of movies (TMDB rarely deletes; IMDb rows can merge later).
