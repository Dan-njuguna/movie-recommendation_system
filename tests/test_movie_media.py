import io
import json

from mrs import movie_media


def test_media_uses_local_imdb_gallery_without_tmdb(client, monkeypatch):
    monkeypatch.setenv("MRS_TMDB_READ_TOKEN", "")
    response = client.get("/movies/1/media")
    assert response.status_code == 200
    assert response.json()["imdb_videos_url"] == "https://www.imdb.com/title/tt0000001/videogallery/"
    assert response.json()["trailer_url"] is None
    assert response.json()["original_language"] is None
    assert response.json()["keywords"] == []
    assert client.get("/movies/99999/media").status_code == 404


def test_media_normalizes_and_caches_tmdb_response(client, monkeypatch):
    monkeypatch.setenv("MRS_TMDB_READ_TOKEN", "test-metadata-token")
    movie_media._movie_details.cache_clear()
    requests = []

    def fake_response(request, timeout):
        requests.append(request)
        assert timeout == 4
        return io.BytesIO(json.dumps({
            "id": 1001, "poster_path": "/poster.jpg", "backdrop_path": "https://example.org/invalid.jpg",
            "overview": "Example synopsis.", "runtime": 90, "original_language": "ja",
            "keywords": {"keywords": [{"id": 17, "name": " friendship "}, {"id": 17, "name": "friendship"},
                                       {"id": 21, "name": ""}, {"id": 34, "name": "time travel"}]},
            "videos": {"results": [
                {"type": "Teaser", "site": "YouTube", "key": "abcdefghijk", "official": True},
                {"type": "Trailer", "site": "YouTube", "key": "00000000001", "official": False},
                {"type": "Trailer", "site": "YouTube", "key": "12345678901", "official": True, "name": "Official trailer"},
            ]},
        }).encode())

    monkeypatch.setattr(movie_media, "urlopen", fake_response)
    for _ in range(2):
        result = client.get("/movies/1/media").json()
        assert result["source"] == "tmdb"
        assert result["poster_url"] == "https://image.tmdb.org/t/p/w500/poster.jpg"
        assert result["backdrop_url"] is None
        assert result["trailer_url"] == "https://www.youtube.com/watch?v=12345678901"
        assert result["runtime_minutes"] == 90
        assert result["original_language"] == "ja"
        assert result["keywords"] == [{"id": 17, "name": "friendship"}, {"id": 34, "name": "time travel"}]
    assert len(requests) == 1
    assert requests[0].get_header("Authorization") == "Bearer test-metadata-token"
    assert requests[0].full_url.endswith("?append_to_response=videos,keywords")
    movie_media._movie_details.cache_clear()


def test_media_keeps_imdb_link_when_tmdb_is_unavailable(client, monkeypatch):
    monkeypatch.setenv("MRS_TMDB_READ_TOKEN", "test-unavailable-token")

    def unavailable(request, timeout):
        raise TimeoutError()

    monkeypatch.setattr(movie_media, "urlopen", unavailable)
    response = client.get("/movies/1/media")
    assert response.status_code == 200
    assert response.json()["imdb_videos_url"].endswith("/videogallery/")
    assert response.json()["source"] is None
