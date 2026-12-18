import { apiDate, type Account, type Movie } from "../api";
import { movieName } from "../components/Movies";
import { Result } from "../components/Result";
import { useApi } from "../hooks/useApi";
import type { Page } from "../hooks/useRoute";
import { ProfileForm } from "./ProfileForm";

type Activity = {
  kind: "rating" | "reaction" | "event";
  movie: Movie | null;
  movie_id: number;
  value: number | string;
  at: string;
};

function activityLabel(entry: Activity) {
  if (entry.kind === "rating") return `Rated ${entry.value}/5`;
  if (entry.kind === "reaction") return entry.value === "like" ? "Liked" : "Disliked";
  return entry.value === "complete" ? "Watched" : `Watch: ${entry.value}`;
}

function ActivityPanel({ token, revision }: { token: string; revision: number }) {
  const history = useApi<Activity[]>("/me/history", token, revision);
  return <section className="panel">
    <h2>Activity</h2>
    <Result {...history}>
      {history.data?.length ? <ul className="activity">
        {history.data.map((entry, index) => {
          const date = apiDate(entry.at);
          return <li key={`${entry.kind}-${entry.movie_id}-${entry.at}-${index}`}>
            {entry.movie ? <a href={`#history/${entry.movie_id}`}>{movieName(entry.movie)}</a> : <span>Movie {entry.movie_id}</span>}
            <span>{activityLabel(entry)}</span>
            <time dateTime={date.toISOString()}>{date.toLocaleDateString()}</time>
          </li>;
        })}
      </ul> : <p>No recent activity.</p>}
    </Result>
  </section>;
}

type AccountPageProps = {
  page: Page;
  token: string;
  account: ReturnType<typeof useApi<Account>>;
  genres: ReturnType<typeof useApi<string[]>>;
  revision: number;
  onChange: () => void;
  onLogout: () => void;
};

export function AccountPage({ page, token, account, genres, revision, onChange, onLogout }: AccountPageProps) {
  return <main>
    <h1>Your account</h1>
    <div className="account-layout">
      <nav className="account-nav" aria-label="Account navigation">
        <a href="#account" aria-current={page === "account" ? "page" : undefined}>Profile</a>
        <a href="#history" aria-current={page === "history" ? "page" : undefined}>Activity</a>
        <a href="#security" aria-current={page === "security" ? "page" : undefined}>Security</a>
      </nav>
      {page === "account" && <Result loading={account.loading || genres.loading} error={account.error || genres.error}>
        {account.data && genres.data && <ProfileForm key={account.data.id} account={account.data}
          genres={genres.data} token={token} onSaved={onChange} />}
      </Result>}
      {page === "security" && <section className="panel">
        <h2>Security</h2>
        <p>Signed in as @{account.data?.username ?? "…"}</p>
        <button onClick={onLogout}>Sign out</button>
      </section>}
      {page === "history" && <ActivityPanel token={token} revision={revision} />}
    </div>
  </main>;
}
