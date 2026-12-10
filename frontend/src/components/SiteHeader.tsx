import { isAccountPage, type Page } from "../hooks/useRoute";

export function SiteHeader({ page, accountLabel, docsEnabled }: {
  page: Page;
  accountLabel: string | null;
  docsEnabled: boolean;
}) {
  return <header className="site-header">
    <a className="brand" href="#browse" aria-label="MR home"><span>MR</span></a>
    <nav aria-label="Main navigation">
      <a href="#browse" aria-current={page === "browse" ? "page" : undefined}>Browse</a>
      <a href="#foryou" aria-current={page === "foryou" ? "page" : undefined}>For you</a>
      <a href="#watchlist" aria-current={page === "watchlist" ? "page" : undefined}>Watchlist</a>
    </nav>
    <div className="header-side">
      {docsEnabled && <a href="/docs">API docs</a>}
        <a className={accountLabel ? undefined : "header-sign-in"} href={accountLabel ? "#account" : "#login"}
          aria-current={isAccountPage(page) ? "page" : undefined}>
        {accountLabel ?? "Sign in"}
      </a>
    </div>
  </header>;
}
