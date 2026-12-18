import type { ReactNode } from "react";

export function Result({ loading, error, children }: { loading: boolean; error?: Error; children: ReactNode }) {
  if (loading) return <p role="status">Loading…</p>;
  if (error) return <p className="error" role="alert">{error.message}</p>;
  return children;
}
