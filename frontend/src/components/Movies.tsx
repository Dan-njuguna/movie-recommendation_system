import { useState } from "react";
import { isNewMovie, ratingLabel, type Movie } from "../api";
import { useMoviePoster } from "../hooks/useMoviePoster";
import type { Page } from "../hooks/useRoute";

export const movieName = (movie: Movie) => movie.title.replace(/\s+\(\d{4}\)$/, "");

export function Artwork({ movie, className = "", eager = false, posterUrl }: {
  movie: Movie;
  className?: string;
  eager?: boolean;
  posterUrl?: string | null;
}) {
  const [failedImage, setFailedImage] = useState<string | null>(null);
  const poster = posterUrl ?? movie.poster_url;
  const preferred = poster !== failedImage ? poster : null;
  const { ref, url: imdbPoster } = useMoviePoster(preferred ? null : movie.imdb_url, eager);
  const url = preferred ?? imdbPoster;
  return <div ref={ref} className={`artwork ${className} tone-${movie.movie_id % 5}`} aria-hidden="true">
    {url && failedImage !== url
      ? <img src={url} alt="" decoding="async" loading={eager ? "eager" : "lazy"}
          referrerPolicy="no-referrer" onError={() => setFailedImage(url)} />
      : <span>{movieName(movie)}</span>}
  </div>;
}

export function MovieGrid({ movies, page, source }: { movies: Movie[]; page: Page; source?: Map<number, string> }) {
  return <div className="movie-grid">{movies.map(movie => <a className="movie-card" href={`#${page}/${movie.movie_id}`} key={movie.movie_id}>
    <Artwork movie={movie} />
    <div className="movie-copy">
      <h3>{movieName(movie)}{isNewMovie(movie) && <span className="badge">New</span>}</h3>
      <p>{[movie.year, movie.genres[0], ratingLabel(movie)].filter(Boolean).join(" · ")}</p>
      {source?.has(movie.movie_id) && <p>{source.get(movie.movie_id)}</p>}
    </div>
  </a>)}</div>;
}

export function Hero({ movie, page, reason }: { movie: Movie; page: Page; reason?: string }) {
  return <section className="hero" aria-label="Featured movie">
    <Artwork movie={movie} className="hero-art" eager />
    <div className="hero-copy">
      <p>{[reason, movie.year, movie.genres.slice(0, 2).join(" · ")].filter(Boolean).join(" · ")}</p>
      <h1>{movieName(movie)}</h1>
      <a className="button primary" href={`#${page}/${movie.movie_id}`}>Movie details</a>
    </div>
  </section>;
}
