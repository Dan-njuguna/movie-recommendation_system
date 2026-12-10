import { useEffect, useId, useRef, useState, type FormEvent, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { api, apiDate, ApiError, errorMessage, type Account, type Feedback, type Movie } from "./api";

const art: Record<number, string> = { 1: "toy", 150: "moon", 480: "jungle" };
const movieName = (movie: Movie) => movie.title.replace(/\s+\(\d{4}\)$/, "");
const emptyFeedback: Feedback = { rating: null, reaction: null, watched: false };
type Page = "browse" | "foryou" | "watchlist" | "account" | "history" | "security" | "login" | "register";
type MoviePage = { items: Movie[]; total: number; page: number; size: number };
type Recommendation = { movie: Movie; source: "model" | "similarity" | "popular" };
type Activity = { kind: "rating" | "reaction" | "event"; movie: Movie | null; movie_id: number; value: number | string; at: string };
const pages: Page[] = ["browse", "foryou", "watchlist", "account", "history", "security", "login", "register"];

function readRoute() {
  const [segment, item] = location.hash.slice(1).split("/");
  const page = pages.find(candidate => candidate === segment) ?? "browse";
  return { page, movieId: /^\d+$/.test(item ?? "") ? Number(item) : null };
}

function useApi<T>(path: string | null, token: string | null = null, revision = 0) {
  const [state, setState] = useState<{ path: string; token: string | null; data?: T; error?: Error }>();
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    api<T>(path, token, { signal: controller.signal }).then(
      data => { if (!controller.signal.aborted) setState({ path, token, data }); },
      error => { if (!controller.signal.aborted) setState({ path, token, error }); },
    );
    return () => controller.abort();
  }, [path, token, revision]);
  const current = state?.path === path && state.token === token ? state : undefined;
  return { data: current?.data, error: current?.error, loading: Boolean(path && !current) };
}

function Result({ loading, error, children }: { loading: boolean; error?: Error; children: ReactNode }) {
  if (loading) return <p role="status">Loading…</p>;
  if (error) return <p className="error" role="alert">{error.message}</p>;
  return children;
}

function Artwork({ movie, className = "" }: { movie: Movie; className?: string }) {
  const image = art[movie.movie_id];
  return <div className={`artwork ${className} tone-${movie.movie_id % 5}`} aria-hidden="true">
    {image ? <img src={`/static/${image}.webp`} alt="" /> : <span>{movieName(movie)}</span>}
  </div>;
}

function MovieGrid({ movies, page, source }: { movies: Movie[]; page: Page; source?: Map<number, string> }) {
  return <div className="movie-grid">{movies.map(movie => <a className="movie-card" href={`#${page}/${movie.movie_id}`} key={movie.movie_id}>
    <Artwork movie={movie} />
    <div className="movie-copy">
      <h3>{movieName(movie)}</h3>
      <p>{[movie.year, movie.genres[0], movie.avg_rating == null ? null : `★ ${movie.avg_rating.toFixed(1)}`].filter(Boolean).join(" · ")}</p>
      {source?.has(movie.movie_id) && <p>{source.get(movie.movie_id)}</p>}
    </div>
  </a>)}</div>;
}

function Hero({ movie, page, reason }: { movie: Movie; page: Page; reason?: string }) {
  return <section className="hero" aria-label="Featured movie">
    <Artwork movie={movie} className="hero-art" />
    <div className="hero-copy">
      <p>{[reason, movie.year, movie.genres.slice(0, 2).join(" · ")].filter(Boolean).join(" · ")}</p>
      <h1>{movieName(movie)}</h1>
      <a className="button primary" href={`#${page}/${movie.movie_id}`}>Movie details</a>
    </div>
  </section>;
}

function AuthForm({ register, onLogin }: { register: boolean; onLogin: (token: string) => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const username = String(form.get("username"));
    const password = String(form.get("password"));
    setBusy(true);
    setError("");
    try {
      if (register) await api("/auth/register", null, { method: "POST", body: JSON.stringify({ username, password }) });
      const result = await api<{ access_token: string }>("/auth/token", null, {
        method: "POST", body: new URLSearchParams({ username, password }),
      });
      onLogin(result.access_token);
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setBusy(false);
    }
  }
  return <section className="panel auth-panel">
    <h1>{register ? "Create account" : "Sign in to MR"}</h1>
    <form onSubmit={submit}>
      <label>Username<input name="username" required autoComplete="username" minLength={register ? 3 : undefined} maxLength={32} /></label>
      <label>Password<input name="password" required type="password" minLength={register ? 8 : undefined}
        maxLength={128} autoComplete={register ? "new-password" : "current-password"} /></label>
      {error && <p className="error" role="alert">{error}</p>}
      <button className="primary" disabled={busy}>{busy ? "Please wait…" : register ? "Create account" : "Sign in"}</button>
    </form>
    <a href={register ? "#login" : "#register"}>{register ? "Already have an account? Sign in" : "Create an account"}</a>
  </section>;
}

function ProfileForm({ account, genres, token, onSaved }: {
  account: Account; genres: string[]; token: string; onSaved: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true);
    setMessage("");
    setError("");
    try {
      await api("/me", token, { method: "PATCH", body: JSON.stringify({
        display_name: String(form.get("display_name")).trim() || null,
        favorite_genres: form.getAll("favorite_genres"),
      }) });
      setMessage("Profile saved.");
      onSaved();
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setBusy(false);
    }
  }
  return <section className="panel">
    <h2>Profile</h2>
    <p className="muted">@{account.username} · Member since {apiDate(account.created_at).toLocaleDateString(undefined, { month: "long", year: "numeric" })}</p>
    <form onSubmit={submit}>
      <label>Display name<input name="display_name" defaultValue={account.display_name ?? ""} maxLength={40} autoComplete="nickname" /></label>
      <fieldset><legend>Favorite genres</legend>
        <div className="genre-options">{genres.map(genre => <label key={genre}>
          <input name="favorite_genres" value={genre} type="checkbox" defaultChecked={account.favorite_genres.includes(genre)} />{genre}
        </label>)}</div>
      </fieldset>
      <button className="primary" disabled={busy}>{busy ? "Saving…" : "Save profile"}</button>
      {message && <p role="status">{message}</p>}
      {error && <p className="error" role="alert">{error}</p>}
    </form>
  </section>;
}

function MovieDetails({ id, page, token, saved, revision, onChange, close }: {
  id: number; page: Page; token: string | null; saved: boolean; revision: number; onChange: () => void; close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const heading = useId();
  const movie = useApi<Movie>(`/movies/${id}`);
  const similar = useApi<{ movie: Movie }[]>(`/movies/${id}/similar?k=6`);
  const feedback = useApi<Feedback[]>(token ? `/me/feedback?movie_ids=${id}` : null, token, revision);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [undo, setUndo] = useState(false);
  const current = feedback.data?.[0] ?? emptyFeedback;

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
      <Artwork movie={movie.data} className="detail-art" />
      <p className="muted">{[movie.data.year, ...movie.data.genres].filter(Boolean).join(" · ")}
        {movie.data.avg_rating !== null && ` · ★ ${movie.data.avg_rating.toFixed(1)}`}</p>
      <div className="button-row">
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
      </Result> : <p><a href="#login">Sign in</a> to rate movies or save them to your watchlist.</p>}
      <h3>More like this</h3>
      <Result {...similar}>{similar.data?.length ? <MovieGrid movies={similar.data.map(item => item.movie)} page={page} /> : <p>No similar titles found.</p>}</Result>
    </>}</Result>
  </dialog>;
}

const reason = { model: "Based on your ratings", similarity: "Similar to what you liked", popular: "Popular pick" };

function App() {
  const [route, setRoute] = useState(readRoute);
  const [token, setToken] = useState(() => sessionStorage.getItem("token"));
  const [revision, setRevision] = useState(0);
  const [query, setQuery] = useState("");
  const [search, setSearch] = useState("");
  const [genre, setGenre] = useState("");
  const [sort, setSort] = useState("quality");
  const [number, setNumber] = useState(1);
  const account = useApi<Account>(token ? "/me" : null, token, revision);
  const genres = useApi<string[]>("/genres");
  const watchlist = useApi<Movie[]>(token ? "/me/watchlist" : null, token, revision);
  const { page, movieId } = route;
  const params = new URLSearchParams({ search, genre, sort, size: "18", page: String(number) });
  const catalogue = useApi<MoviePage>(page === "browse" ? `/movies?${params}` : null);
  const featured = useApi<Movie>(page === "browse" && !search && !genre && number === 1 ? "/movies/480" : null);
  const recommendations = useApi<{ items: Recommendation[] }>(token && page === "foryou" ? "/me/recommendations?k=18" : null, token, revision);
  const history = useApi<Activity[]>(token && page === "history" ? "/me/history" : null, token, revision);
  const docs = document.getElementById("root")?.dataset.docs === "true";
  const changed = () => setRevision(value => value + 1);

  useEffect(() => {
    const handler = () => setRoute(readRoute());
    addEventListener("hashchange", handler);
    return () => removeEventListener("hashchange", handler);
  }, []);
  useEffect(() => {
    if (account.error instanceof ApiError && account.error.status === 401) {
      sessionStorage.removeItem("token");
      setToken(null);
    }
  }, [account.error]);
  useEffect(() => {
    const timer = setTimeout(() => {
      setSearch(query.trim());
      setNumber(1);
    }, 250);
    return () => clearTimeout(timer);
  }, [query]);

  function login(value: string) {
    sessionStorage.setItem("token", value);
    setToken(value);
    location.hash = "foryou";
  }
  function logout() {
    sessionStorage.removeItem("token");
    setToken(null);
    location.hash = "browse";
  }

  const accountPage = page === "account" || page === "history" || page === "security";
  const gated = page === "watchlist" || page === "foryou" || accountPage;
  const picks = recommendations.data?.items ?? [];
  return <>
    <header className="site-header">
      <a className="brand" href="#browse" aria-label="MR home"><span>MR</span></a>
      <nav aria-label="Main navigation">
        <a href="#browse" aria-current={page === "browse" ? "page" : undefined}>Browse</a>
        <a href="#foryou" aria-current={page === "foryou" ? "page" : undefined}>For you</a>
        <a href="#watchlist" aria-current={page === "watchlist" ? "page" : undefined}>Watchlist</a>
      </nav>
      <div className="header-side">
        {docs && <a href="/docs">API docs</a>}
        <a href={token ? "#account" : "#login"} aria-current={accountPage ? "page" : undefined}>
          {token ? account.data?.display_name || account.data?.username || "Account" : "Sign in"}
        </a>
      </div>
    </header>
    {page === "browse" && featured.data && <Hero movie={featured.data} page={page} />}
    {page === "foryou" && picks[0] && <Hero movie={picks[0].movie} page={page} reason={reason[picks[0].source]} />}
    <main>
      {(page === "login" || page === "register") && <AuthForm key={page} register={page === "register"} onLogin={login} />}
      {gated && !token && <section className="panel auth-panel"><h1>{page === "watchlist" ? "Your watchlist" : page === "foryou" ? "For you" : "Your account"}</h1>
        <p>Sign in to save movies, track what you’ve watched, and get recommendations.</p><a className="button primary" href="#login">Sign in</a></section>}
      {page === "browse" && <section>
        <h1>Browse movies</h1>
        <div className="filters">
          <input type="search" aria-label="Search titles" placeholder="Search titles" value={query} onChange={event => setQuery(event.target.value)} />
          <select aria-label="Genre" value={genre} onChange={event => { setGenre(event.target.value); setNumber(1); }}>
            <option value="">All genres</option>{genres.data?.map(item => <option key={item}>{item}</option>)}
          </select>
          <select aria-label="Sort movies" value={sort} onChange={event => { setSort(event.target.value); setNumber(1); }}>
            <option value="quality">Best rated</option><option value="year">Newest first</option><option value="title">Title A–Z</option>
          </select>
        </div>
        <Result {...catalogue}>{catalogue.data?.items.length ? <>
          <MovieGrid movies={catalogue.data.items} page={page} />
          <div className="pager"><button disabled={number === 1} onClick={() => setNumber(number - 1)}>Previous</button>
            <span>Page {number} of {Math.ceil(catalogue.data.total / catalogue.data.size)}</span>
            <button disabled={number * catalogue.data.size >= catalogue.data.total} onClick={() => setNumber(number + 1)}>Next</button></div>
        </> : <p>No movies match these filters.</p>}</Result>
      </section>}
      {token && page === "foryou" && <section><h1>For you</h1>
        <Result {...recommendations}>{picks.length ? <MovieGrid movies={picks.slice(1).map(item => item.movie)} page={page}
          source={new Map(picks.map(item => [item.movie.movie_id, reason[item.source]]))} />
          : <p>There are no recommendations to show yet. <a href="#browse">Browse movies</a> to find something new.</p>}</Result></section>}
      {token && page === "watchlist" && <section><h1>Your watchlist</h1>
        <Result {...watchlist}>{watchlist.data?.length ? <MovieGrid movies={watchlist.data} page={page} />
          : <p>Your watchlist is empty. <a href="#browse">Browse movies</a> to save a title for later.</p>}</Result></section>}
      {token && accountPage && <section><h1>Your account</h1>
        <div className="account-layout">
          <nav className="account-nav" aria-label="Account navigation">
            <a href="#account" aria-current={page === "account" ? "page" : undefined}>Profile</a>
            <a href="#history" aria-current={page === "history" ? "page" : undefined}>Activity</a>
            <a href="#security" aria-current={page === "security" ? "page" : undefined}>Security</a>
          </nav>
          {page === "account" && <Result loading={account.loading || genres.loading} error={account.error || genres.error}>
            {account.data && genres.data && <ProfileForm key={account.data.id} account={account.data} genres={genres.data} token={token} onSaved={changed} />}
          </Result>}
          {page === "security" && <section className="panel"><h2>Security</h2><p>Signed in as @{account.data?.username ?? "…"}</p><button onClick={logout}>Sign out</button></section>}
          {page === "history" && <section className="panel"><h2>Activity</h2><Result {...history}>
            {history.data?.length ? <ul className="activity">{history.data.map((entry, index) => <li key={`${entry.kind}-${entry.movie_id}-${entry.at}-${index}`}>
              {entry.movie ? <a href={`#history/${entry.movie_id}`}>{movieName(entry.movie)}</a> : <span>Movie {entry.movie_id}</span>}
              <span>{entry.kind === "rating" ? `Rated ${entry.value}/5` : entry.value === "complete" ? "Watched"
                : entry.kind === "reaction" ? (entry.value === "like" ? "Liked" : "Disliked") : `Watch: ${entry.value}`}</span>
              <time dateTime={apiDate(entry.at).toISOString()}>{apiDate(entry.at).toLocaleDateString()}</time>
            </li>)}</ul> : <p>No recent activity.</p>}
          </Result></section>}
        </div>
      </section>}
    </main>
    {movieId !== null && <MovieDetails key={movieId} id={movieId} page={page} token={token} revision={revision} onChange={changed}
      saved={watchlist.data?.some(movie => movie.movie_id === movieId) ?? false} close={() => { location.hash = page; }} />}
  </>;
}

createRoot(document.getElementById("root")!).render(<App />);
