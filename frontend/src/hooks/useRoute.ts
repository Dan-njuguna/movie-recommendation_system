import { useSyncExternalStore } from "react";

const pages = ["browse", "foryou", "watchlist", "account", "history", "security", "login", "register"] as const;
export type Page = typeof pages[number];

function subscribe(onChange: () => void) {
  window.addEventListener("hashchange", onChange);
  return () => window.removeEventListener("hashchange", onChange);
}

export function useRoute() {
  const hash = useSyncExternalStore(subscribe, () => window.location.hash);
  const [path, query] = hash.slice(1).split("?", 2);
  const [segment, item] = path.split("/");
  const page = pages.find(candidate => candidate === segment) ?? "browse";
  const id = Number(item);
  const movieId = /^\d+$/.test(item ?? "") && Number.isSafeInteger(id) ? id : null;
  const next = new URLSearchParams(query).get("next");
  const returnTo = next && /^(browse|foryou|watchlist|account|history|security)(\/\d+)?$/.test(next)
    ? next : undefined;
  return { page, movieId, returnTo };
}

export function authHref(page: "login" | "register", returnTo?: string) {
  return returnTo ? `#${page}?${new URLSearchParams({ next: returnTo })}` : `#${page}`;
}

export function isAccountPage(page: Page) {
  return page === "account" || page === "history" || page === "security";
}
