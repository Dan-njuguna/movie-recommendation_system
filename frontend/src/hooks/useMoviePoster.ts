import { useEffect, useRef, useState } from "react";

type ImdbSuggestion = { id: string; i?: { imageUrl?: string } };
const posters = new Map<string, Promise<string | null>>();

async function fetchPoster(id: string): Promise<string | null> {
  const response = await fetch(`https://v3.sg.media-imdb.com/suggestion/x/${id}.json`, {
    credentials: "omit",
    referrerPolicy: "no-referrer",
    signal: AbortSignal.timeout(8000),
  });
  if (!response.ok) throw new Error(`IMDb returned ${response.status}`);

  const payload: { d?: ImdbSuggestion[] } = await response.json();
  const poster = payload.d?.find(item => item.id === id)?.i?.imageUrl;
  if (!poster) return null;

  const url = new URL(poster);
  if (url.origin !== "https://m.media-amazon.com" || !url.pathname.startsWith("/images/M/")) return null;

  // IMDb's image CDN can serve a width-limited copy of the same source poster.
  url.pathname = url.pathname.replace(/\._V1_.*\.jpg$/i, "._V1_UX500_.jpg");
  return url.href;
}

function loadPoster(id: string) {
  const cached = posters.get(id);
  if (cached) return cached;

  const request = fetchPoster(id).catch(() => {
    if (posters.get(id) === request) posters.delete(id);
    return null;
  });
  if (posters.size >= 500) {
    const oldest = posters.keys().next().value;
    if (oldest) posters.delete(oldest);
  }
  posters.set(id, request);
  return request;
}

export function useMoviePoster(imdbUrl: string | null, eager: boolean) {
  const ref = useRef<HTMLDivElement>(null);
  const id = imdbUrl?.match(/^https:\/\/www\.imdb\.com\/title\/(tt\d+)\/?$/)?.[1];
  const [poster, setPoster] = useState<{ id: string; url: string | null }>();

  useEffect(() => {
    if (!id) return;
    let active = true;
    let observer: IntersectionObserver | undefined;
    function lookup(titleId: string) {
      void loadPoster(titleId).then(url => {
        if (active) setPoster({ id: titleId, url });
      });
    }
    if (eager || !ref.current || !("IntersectionObserver" in window)) {
      lookup(id);
    } else {
      observer = new IntersectionObserver(entries => {
        if (entries.some(entry => entry.isIntersecting)) {
          observer?.disconnect();
          lookup(id);
        }
      }, { rootMargin: "250px" });
      observer.observe(ref.current);
    }
    return () => {
      active = false;
      observer?.disconnect();
    };
  }, [eager, id]);

  return { ref, url: poster?.id === id ? poster?.url : null };
}
