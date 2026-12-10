"""Map TMDB and IMDb genres onto the MovieLens genre vocabulary.

Genre overlap drives similarity for movies the model has not trained on yet, so every source
has to speak the same vocabulary. Genres with no MovieLens counterpart are dropped.
"""

# MovieLens: Action Adventure Animation Children Comedy Crime Documentary Drama Fantasy
# Film-Noir Horror IMAX Musical Mystery Romance Sci-Fi Thriller War Western
_ALIASES = {
    "Family": "Children",
    "Science Fiction": "Sci-Fi",
    "Music": "Musical",
    "History": "Drama",
    "Biography": "Drama",
    "Sport": "Drama",
    "News": "Documentary",
}
_KNOWN = {
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary", "Drama",
    "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
    "War", "Western",
}

# TMDB's movie genre ids (GET /genre/movie/list); stable for years.
TMDB_GENRES = {
    28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy", 80: "Crime", 99: "Documentary",
    18: "Drama", 10751: "Family", 14: "Fantasy", 36: "History", 27: "Horror", 10402: "Music",
    9648: "Mystery", 10749: "Romance", 878: "Science Fiction", 10770: "TV Movie", 53: "Thriller",
    10752: "War", 37: "Western",
}


def to_movielens(names) -> list[str]:
    """Translate genre names, keeping order and dropping unknowns and duplicates."""
    out: list[str] = []
    for name in names:
        if not isinstance(name, str):
            continue
        genre = _ALIASES.get(name.strip(), name.strip())
        if genre in _KNOWN and genre not in out:
            out.append(genre)
    return out


def tmdb_genres(payload: dict) -> list[str]:
    """Genres of a TMDB movie from either ``genres`` (details) or ``genre_ids`` (lists)."""
    if isinstance(payload.get("genres"), list):
        return to_movielens(g.get("name") for g in payload["genres"] if isinstance(g, dict))
    ids = payload.get("genre_ids")
    if isinstance(ids, list):
        return to_movielens(TMDB_GENRES.get(i) for i in ids)
    return []
