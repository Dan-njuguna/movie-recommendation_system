export type Movie = {
  movie_id: number;
  title: string;
  year: number | null;
  genres: string[];
  avg_rating: number | null;
  rating_source: "model" | "external" | null;
  imdb_url: string | null;
  tmdb_url: string | null;
  source: "movielens" | "tmdb" | "imdb";
  release_date: string | null;
  poster_url: string | null;
  overview: string | null;
  external_rating: number | null;
  external_votes: number | null;
};

export const isNewMovie = (movie: Movie) => movie.source !== "movielens";

/** Always on the app's 1–5 scale. Ratings converted from TMDB/IMDb (1–10) name their source. */
export function ratingLabel(movie: Movie): string | null {
  if (movie.avg_rating === null) return null;
  const stars = `★ ${movie.avg_rating.toFixed(1)}`;
  return movie.rating_source === "external" ? `${stars} (${movie.source === "tmdb" ? "TMDB" : "IMDb"})` : stars;
}

export type MovieMedia = {
  imdb_videos_url: string | null;
  source: "tmdb" | null;
  poster_url: string | null;
  overview: string | null;
  runtime_minutes: number | null;
  original_language: string | null;
  keywords: { id: number; name: string }[];
  trailer_url: string | null;
  trailer_name: string | null;
};

export type Account = {
  id: number;
  username: string;
  display_name: string | null;
  favorite_genres: string[];
  created_at: string;
};

export type Feedback = {
  rating: number | null;
  reaction: "like" | "dislike" | null;
  watched: boolean;
};

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong.";
}

export async function api<T>(path: string, token?: string | null, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  if (typeof options.body === "string") headers.set("Content-Type", "application/json");
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = body?.detail;
    const message = typeof detail === "string" ? detail
      : Array.isArray(detail) ? detail.map(item => item.msg).join(" ")
        : `Request failed (${response.status}).`;
    throw new ApiError(response.status, message);
  }
  return response.status === 204 ? undefined as T : response.json();
}

export function apiDate(value: string): Date {
  return new Date(/(?:Z|[+-]\d\d:\d\d)$/i.test(value) ? value : value + "Z");
}
