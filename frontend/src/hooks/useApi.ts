import { useEffect, useState } from "react";
import { api } from "../api";

export function useApi<T>(path: string | null, token: string | null = null, revision = 0) {
  const [state, setState] = useState<{ path: string; token: string | null; data?: T; error?: Error }>();
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    api<T>(path, token, { signal: controller.signal }).then(
      data => { if (!controller.signal.aborted) setState({ path, token, data }); },
      error => { if (!controller.signal.aborted) setState({ path, token, error }); },
    );
    return () => controller.abort();
  }, [path, token, revision]);
  const current = state?.path === path && state.token === token ? state : undefined;
  return { data: current?.data, error: current?.error, loading: Boolean(path && !current) };
}
