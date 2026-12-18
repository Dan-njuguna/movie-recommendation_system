import { useState } from "react";
import type { Movie } from "./api";
import { MovieDetails } from "./components/MovieDetails";
import { MovieGrid } from "./components/Movies";
import { Result } from "./components/Result";
import { SiteHeader } from "./components/SiteHeader";
import { useApi } from "./hooks/useApi";
import { authHref, isAccountPage, useRoute } from "./hooks/useRoute";
import { useSession } from "./hooks/useSession";
import { AccountPage } from "./pages/AccountPage";
import { AuthForm } from "./pages/AuthForm";
import { BrowsePage } from "./pages/BrowsePage";
import { RecommendationsPage } from "./pages/RecommendationsPage";

export function App() {
  const { page, movieId, returnTo } = useRoute();
  const [revision, setRevision] = useState(0);
  const { token, account, writeToken } = useSession(revision);
  const config = useApi<{ docs_enabled: boolean }>("/app-config");
  const genres = useApi<string[]>("/genres");
  const watchlist = useApi<Movie[]>(token ? "/me/watchlist" : null, token, revision);

  function changed() {
    setRevision(value => value + 1);
  }

  function login(value: string) {
    writeToken(value);
    location.hash = returnTo ?? "foryou";
  }

  function logout() {
    writeToken(null);
    location.hash = "browse";
  }

  const accountPage = isAccountPage(page);
  const requiresSignIn = !token && (page === "watchlist" || page === "foryou" || accountPage);
  const accountLabel = token ? account.data?.display_name || account.data?.username || "Account" : null;

  return <>
    <SiteHeader page={page} accountLabel={accountLabel} docsEnabled={config.data?.docs_enabled ?? false} />
    {!token && page === "browse" && <section className="guest-choice" aria-labelledby="guest-choice-title">
      <div>
        <h2 id="guest-choice-title">Make MR yours</h2>
        <p>Browse the catalogue as a guest, or sign in for personalized picks, a watchlist, and ratings.</p>
      </div>
      <div className="button-row">
        <a className="button primary" href="#login">Sign in</a>
        <a className="button" href="#register">Create an account</a>
        <button onClick={() => document.getElementById("browse-heading")?.focus()}>Browse as a guest</button>
      </div>
    </section>}
    <BrowsePage active={page === "browse"} genres={genres.data ?? []} />
    {(page === "login" || page === "register") && <main>
      <AuthForm key={page} register={page === "register"} returnTo={returnTo} onLogin={login} />
    </main>}
    {requiresSignIn && <main>
      <section className="panel auth-panel">
        <h1>{page === "watchlist" ? "Your watchlist" : page === "foryou" ? "For you" : "Your account"}</h1>
        <p>Sign in to save movies, track what you’ve watched, and get recommendations.</p>
        <div className="button-row">
          <a className="button primary" href={authHref("login", page)}>Sign in</a>
          <a className="button" href={authHref("register", page)}>Create an account</a>
          <a href="#browse">Browse as a guest</a>
        </div>
      </section>
    </main>}
    {token && page === "foryou" && <RecommendationsPage token={token} revision={revision} />}
    {token && page === "watchlist" && <main>
      <h1>Your watchlist</h1>
      <Result {...watchlist}>
        {watchlist.data?.length ? <MovieGrid movies={watchlist.data} page={page} />
          : <p>Your watchlist is empty. <a href="#browse">Browse movies</a> to save a title for later.</p>}
      </Result>
    </main>}
    {token && accountPage && <AccountPage page={page} token={token} account={account} genres={genres}
      revision={revision} onChange={changed} onLogout={logout} />}
    {movieId !== null && <MovieDetails key={movieId} id={movieId} page={page} token={token} revision={revision}
      onChange={changed} saved={watchlist.data?.some(movie => movie.movie_id === movieId) ?? false}
      close={() => { location.hash = page; }} />}
  </>;
}
