import { useEffect, useState } from "react";
import type { Movie } from "../api";
import { Hero, MovieGrid } from "../components/Movies";
import { Result } from "../components/Result";
import { useApi } from "../hooks/useApi";

type MoviePage = { items: Movie[]; total: number; size: number };

export function BrowsePage({ active, genres }: { active: boolean; genres: string[] }) {
  const [query, setQuery] = useState("");
  const [search, setSearch] = useState("");
  const [genre, setGenre] = useState("");
  const [sort, setSort] = useState("quality");
  const [page, setPage] = useState(1);
  const params = new URLSearchParams({ search, genre, sort, size: "18", page: String(page) });
  const catalogue = useApi<MoviePage>(active ? `/movies?${params}` : null);
  const featured = useApi<Movie>(active && !search && !genre && page === 1 ? "/movies/480" : null);

  useEffect(() => {
    const timeout = window.setTimeout(() => {
      setSearch(query.trim());
      setPage(1);
    }, 250);
    return () => window.clearTimeout(timeout);
  }, [query]);

  if (!active) return null;

  const results = catalogue.data;
  return <>
    {featured.data && <Hero movie={featured.data} page="browse" />}
    <main>
      <h1 id="browse-heading" tabIndex={-1}>Browse movies</h1>
      <div className="filters">
        <input type="search" aria-label="Search titles" placeholder="Search titles"
          value={query} onChange={event => setQuery(event.target.value)} />
        <select aria-label="Genre" value={genre} onChange={event => { setGenre(event.target.value); setPage(1); }}>
          <option value="">All genres</option>
          {genres.map(item => <option key={item}>{item}</option>)}
        </select>
        <select aria-label="Sort movies" value={sort} onChange={event => { setSort(event.target.value); setPage(1); }}>
          <option value="quality">Best rated</option>
          <option value="year">Newest first</option>
          <option value="added">Recently added</option>
          <option value="title">Title A–Z</option>
        </select>
      </div>
      <Result {...catalogue}>
        {results?.items.length ? <>
          <MovieGrid movies={results.items} page="browse" />
          <div className="pager">
            <button disabled={page === 1} onClick={() => setPage(value => value - 1)}>Previous</button>
            <span>Page {page} of {Math.ceil(results.total / results.size)}</span>
            <button disabled={page * results.size >= results.total} onClick={() => setPage(value => value + 1)}>Next</button>
          </div>
        </> : <p>No movies match these filters.</p>}
      </Result>
    </main>
  </>;
}
