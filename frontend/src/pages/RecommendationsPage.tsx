import type { Movie } from "../api";
import { Hero, MovieGrid } from "../components/Movies";
import { Result } from "../components/Result";
import { useApi } from "../hooks/useApi";

const reasons = {
  model: "Based on your ratings",
  similarity: "Similar to what you liked",
  popular: "Popular pick",
  new: "New on MR",
};
type Recommendation = { movie: Movie; source: keyof typeof reasons };

export function RecommendationsPage({ token, revision }: { token: string; revision: number }) {
  const recommendations = useApi<{ items: Recommendation[] }>("/me/recommendations?k=18", token, revision);
  const [featured, ...more] = recommendations.data?.items ?? [];

  return <>
    {featured && <Hero movie={featured.movie} page="foryou" reason={reasons[featured.source]} />}
    <main>
      <h1>For you</h1>
      <Result {...recommendations}>
        {featured ? <MovieGrid movies={more.map(item => item.movie)} page="foryou"
          source={new Map(more.map(item => [item.movie.movie_id, reasons[item.source]]))} />
          : <p>There are no recommendations to show yet. <a href="#browse">Browse movies</a> to find something new.</p>}
      </Result>
    </main>
  </>;
}
