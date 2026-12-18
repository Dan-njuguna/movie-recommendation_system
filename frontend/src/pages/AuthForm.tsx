import { useState, type FormEvent } from "react";
import { api, errorMessage } from "../api";
import { authHref } from "../hooks/useRoute";

export function AuthForm({ register, returnTo, onLogin }: {
  register: boolean;
  returnTo?: string;
  onLogin: (token: string) => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const username = String(form.get("username"));
    const password = String(form.get("password"));
    setBusy(true);
    setError("");
    try {
      if (register) await api("/auth/register", null, { method: "POST", body: JSON.stringify({ username, password }) });
      const result = await api<{ access_token: string }>("/auth/token", null, {
        method: "POST", body: new URLSearchParams({ username, password }),
      });
      onLogin(result.access_token);
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setBusy(false);
    }
  }
  return <section className="panel auth-panel">
    <h1>{register ? "Create account" : "Sign in to MR"}</h1>
    <form onSubmit={submit}>
      <label>Username<input name="username" required autoComplete="username" minLength={register ? 3 : undefined} maxLength={32} /></label>
      <label>Password<input name="password" required type="password" minLength={register ? 8 : undefined}
        maxLength={128} autoComplete={register ? "new-password" : "current-password"} /></label>
      {error && <p className="error" role="alert">{error}</p>}
      <button className="primary" disabled={busy}>{busy ? "Please wait…" : register ? "Create account" : "Sign in"}</button>
    </form>
    <div className="button-row">
      <a href={authHref(register ? "login" : "register", returnTo)}>
        {register ? "Already have an account? Sign in" : "Create an account"}
      </a>
      <a href="#browse">Browse as a guest</a>
    </div>
  </section>;
}
