import { useState, type FormEvent } from "react";
import { api, apiDate, errorMessage, type Account } from "../api";

export function ProfileForm({ account, genres, token, onSaved }: {
  account: Account; genres: string[]; token: string; onSaved: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true);
    setMessage("");
    setError("");
    try {
      await api("/me", token, { method: "PATCH", body: JSON.stringify({
        display_name: String(form.get("display_name")).trim() || null,
        favorite_genres: form.getAll("favorite_genres"),
      }) });
      setMessage("Profile saved.");
      onSaved();
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setBusy(false);
    }
  }
  return <section className="panel">
    <h2>Profile</h2>
    <p className="muted">@{account.username} · Member since {apiDate(account.created_at).toLocaleDateString(undefined, { month: "long", year: "numeric" })}</p>
    <form onSubmit={submit}>
      <label>Display name<input name="display_name" defaultValue={account.display_name ?? ""} maxLength={40} autoComplete="nickname" /></label>
      <fieldset><legend>Favorite genres</legend>
        <div className="genre-options">{genres.map(genre => <label key={genre}>
          <input name="favorite_genres" value={genre} type="checkbox" defaultChecked={account.favorite_genres.includes(genre)} />{genre}
        </label>)}</div>
      </fieldset>
      <button className="primary" disabled={busy}>{busy ? "Saving…" : "Save profile"}</button>
      {message && <p role="status">{message}</p>}
      {error && <p className="error" role="alert">{error}</p>}
    </form>
  </section>;
}
