import { useEffect, useId, useRef, useState } from "react";
import { api, errorMessage, ratingLabel, type Feedback, type Movie, type MovieMedia } from "../api";
import { useApi } from "../hooks/useApi";
import { authHref, type Page } from "../hooks/useRoute";
import { Artwork, MovieGrid, movieName } from "./Movies";
import { Result } from "./Result";

const emptyFeedback: Feedback = { rating: null, reaction: null, watched: false };
const languageNames = new Intl.DisplayNames(["en"], { type: "language", fallback: "none" });

export function MovieDetails({ id, page, token, saved, revision, onChange, close }: {
  id: number; page: Page; token: string | null; saved: boolean; revision: number; onChange: () => void; close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const heading = useId();
  const movie = useApi<Movie>(`/movies/${id}`);
  const { data: media } = useApi<MovieMedia>(`/movies/${id}/media`);
  const similar = useApi<{ movie: Movie }[]>(`/movies/${id}/similar?k=6`);
  const feedback = useApi<Feedback[]>(token ? `/me/feedback?movie_ids=${id}` : null, token, revision);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [undo, setUndo] = useState(false);
  const current = feedback.data?.[0] ?? emptyFeedback;
  const keywords = media?.keywords ?? [];

  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);

  async function change(path: string, method: string, body?: unknown) {
    setBusy(true);
    setError("");
    try {
      await api(path, token, { method, body: body === undefined ? undefined : JSON.stringify(body) });
      onChange();
      setUndo(false);
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  return <dialog ref={dialog} aria-labelledby={heading} onCancel={event => { event.preventDefault(); close(); }}>
    <header className="dialog-head"><h2 id={heading}>{movie.data ? movieName(movie.data) : "Movie details"}</h2>
      <button type="button" onClick={close} aria-label="Close movie details">Close</button></header>
    <Result {...movie}>{movie.data && <>
      <div className="detail-overview">
        <Artwork movie={movie.data} className="detail-art" eager posterUrl={media?.poster_url} />
        <div>
          <p className="muted">{[movie.data.year, media?.runtime_minutes ? `${media.runtime_minutes} min` : null,
            ...movie.data.genres].filter(Boolean).join(" · ")}
            {ratingLabel(movie.data) && ` · ${ratingLabel(movie.data)}`}</p>
          {media?.original_language && <p className="muted">
            Original language: {languageNames.of(media.original_language) ?? media.original_language.toUpperCase()}
          </p>}
          {(media?.overview ?? movie.data.overview) && <p>{media?.overview ?? movie.data.overview}</p>}
          {keywords.length > 0 && <ul className="movie-keywords" aria-label="Keywords">
            {keywords.map(keyword => <li key={keyword.id}>{keyword.name}</li>)}
          </ul>}
          <div className="button-row">
            {media?.trailer_url && <a className="button primary" href={media.trailer_url}
              target="_blank" rel="noreferrer" title={media.trailer_name ?? undefined}>Watch trailer ↗</a>}
            {media?.imdb_videos_url && <a href={media.imdb_videos_url} target="_blank" rel="noreferrer">Trailers &amp; videos on IMDb ↗</a>}
            {movie.data.imdb_url && <a href={movie.data.imdb_url} target="_blank" rel="noreferrer">IMDb ↗</a>}
            {movie.data.tmdb_url && <a href={movie.data.tmdb_url} target="_blank" rel="noreferrer">TMDB ↗</a>}
          </div>
          {token ? <Result {...feedback}>
            <div className="button-row feedback" aria-busy={busy}>
              <select aria-label="Your rating" disabled={busy} value={current.rating ?? ""}
                onChange={event => void change(`/me/ratings/${id}`, event.target.value ? "PUT" : "DELETE",
                  event.target.value ? { rating: Number(event.target.value) } : undefined)}>
                <option value="">{current.rating === null ? "Rate this movie" : "Remove rating"}</option>
                {Array.from({ length: 9 }, (_, index) => 1 + index / 2).map(rating => <option key={rating} value={rating}>{rating} / 5</option>)}
              </select>
              {(["like", "dislike"] as const).map(reaction => <button key={reaction} disabled={busy} aria-pressed={current.reaction === reaction}
                onClick={() => void change(`/me/reactions/${id}`, current.reaction === reaction ? "DELETE" : "PUT",
                  current.reaction === reaction ? undefined : { reaction })}>{reaction === "like" ? "Like" : "Dislike"}</button>)}
              <button disabled={busy} aria-pressed={saved} onClick={() => void change(`/me/watchlist/${id}`, saved ? "DELETE" : "PUT")}>
                {saved ? "Remove from watchlist" : "Add to watchlist"}
              </button>
              <button disabled={busy} onClick={() => current.watched ? setUndo(true) : void change("/me/events", "POST", {
                events: [{ event_id: globalThis.crypto?.randomUUID?.() ?? `web-${Date.now()}-${Math.random().toString(36).slice(2)}`, movie_id: id, event: "complete", client: "web" }],
              })}>{current.watched ? "Undo watched" : "Mark watched"}</button>
            </div>
            {undo && <div className="panel confirmation"><p>Remove this movie’s watch history? Your rating and reaction will stay.</p>
              <div className="button-row"><button className="primary" disabled={busy} onClick={() => void change(`/me/watch-history/${id}`, "DELETE")}>Remove watch history</button>
                <button disabled={busy} onClick={() => setUndo(false)}>Cancel</button></div></div>}
            {error && <p className="error" role="alert">{error}</p>}
          </Result> : <p><a href={authHref("login", `${page}/${id}`)}>Sign in</a> to rate movies or save them to your watchlist.</p>}
        </div>
      </div>
      {media?.source === "tmdb" && <aside className="media-credits" aria-label="Credits">
        <a href="https://www.themoviedb.org" target="_blank" rel="noreferrer">
          <img width="36" height="36" alt="TMDB" src="https://www.themoviedb.org/assets/2/v4/logos/v2/blue_square_2-d537fb228cf3ded904ef09b136fe3fec72548ebc1fea3fbbd1ad9e36364db38b.svg" />
        </a>
        <p>This product uses the TMDB API but is not endorsed or certified by TMDB.</p>
      </aside>}
      <h3>More like this</h3>
      <Result {...similar}>{similar.data?.length ? <MovieGrid movies={similar.data.map(item => item.movie)} page={page} /> : <p>No similar titles found.</p>}</Result>
    </>}</Result>
  </dialog>;
}
