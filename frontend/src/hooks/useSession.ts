import { useEffect, useSyncExternalStore } from "react";
import { ApiError, type Account } from "../api";
import { useApi } from "./useApi";

const sessionChange = "mr-session-change";

function subscribe(onChange: () => void) {
  window.addEventListener(sessionChange, onChange);
  return () => window.removeEventListener(sessionChange, onChange);
}

function writeToken(token: string | null) {
  if (token === null) sessionStorage.removeItem("token");
  else sessionStorage.setItem("token", token);
  window.dispatchEvent(new Event(sessionChange));
}

export function useSession(revision: number) {
  const token = useSyncExternalStore(subscribe, () => sessionStorage.getItem("token"));
  const account = useApi<Account>(token ? "/me" : null, token, revision);
  const expired = account.error instanceof ApiError && account.error.status === 401;

  useEffect(() => {
    if (expired) writeToken(null);
  }, [expired]);

  return { token: expired ? null : token, account, writeToken };
}
