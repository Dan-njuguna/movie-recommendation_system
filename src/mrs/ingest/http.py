"""Small HTTP helpers on the standard library (no extra dependency)."""

import json
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from mrs import __version__

USER_AGENT = f"movie-recommender-catalog-sync/{__version__}"
RETRY_STATUSES = {429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    pass


def get_json(url: str, params: dict | None = None, token: str | None = None, *,
             timeout: float = 15, retries: int = 3, sleep=time.sleep) -> dict:
    """GET a JSON object, retrying rate limits and server errors with backoff."""
    if params:
        url = f"{url}?{urlencode({k: v for k, v in params.items() if v is not None})}"
    for attempt in range(retries + 1):
        request = Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
        if token:
            # Never forwarded on a redirect to another host.
            request.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
        except HTTPError as error:
            if error.code in RETRY_STATUSES and attempt < retries:
                retry_after = error.headers.get("Retry-After") if error.headers else None
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 2.0 ** attempt
                sleep(min(delay, 30.0))
                continue
            raise FetchError(f"{error.code} from {url.split('?')[0]}") from error
        except (OSError, ValueError) as error:
            if attempt < retries:
                sleep(2.0 ** attempt)
                continue
            raise FetchError(f"{type(error).__name__} from {url.split('?')[0]}") from error
        if not isinstance(payload, dict):
            raise FetchError(f"Unexpected response from {url.split('?')[0]}")
        return payload
    raise FetchError(f"Gave up on {url.split('?')[0]}")  # pragma: no cover


def open_stream(url: str, *, timeout: float = 60):
    """Open a (large) download for streaming."""
    return urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=timeout)
