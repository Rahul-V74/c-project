import { useEffect, useState } from "react";

import { getStats } from "../api/api";
import { Badge, Card, SectionTitle } from "./ui";

export function StatsPanel() {
  const [stats, setStats] = useState({ number_of_vectors: 0, vector_dimension: 0 });
  const [native, setNative] = useState<Record<string, string | number>>({});
  const [status, setStatus] = useState("loading");
  const [error, setError] = useState("");

  useEffect(() => {
    async function refreshStats() {
      setStatus("loading");
      getStats()
        .then((res) => {
          setStats(res);
          setNative(res.native ?? {});
          setError("");
          setStatus("done");
        })
        .catch((err) => {
          setError((err as Error).message);
          setStatus("error");
        });
    }

    refreshStats();
    window.addEventListener("vectordb:loaded", refreshStats);
    return () => window.removeEventListener("vectordb:loaded", refreshStats);
  }, []);

  return (
    <Card className="p-6 animate-rise">
      <div className="flex items-start justify-between gap-4">
        <SectionTitle
          title="Database Stats"
          subtitle="Live snapshot of the index state."
        />
        <Badge className="text-slate-700">
          <span className={`h-2 w-2 rounded-full ${status === "done" ? "bg-emerald-500" : "bg-slate-300"}`} />
          {status === "done" ? "Online" : "Checking"}
        </Badge>
      </div>

      {status === "loading" ? (
        <div className="mt-6 space-y-3 text-sm text-slate-500">
          <div className="h-10 animate-pulse rounded-2xl border border-slate-200/70 bg-white/70" />
          <div className="h-10 animate-pulse rounded-2xl border border-slate-200/70 bg-white/70" />
        </div>
      ) : null}

      {error ? (
        <div className="mt-6 rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-600">
          {error}
        </div>
      ) : null}

      {!error && status !== "loading" ? (
        <div className="mt-6 grid gap-4">
          <div className="rounded-2xl border border-slate-200/70 bg-white/80 p-4">
            <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">Vectors Indexed</p>
            <p className="mt-2 text-2xl font-semibold text-slate-900">
              {stats.number_of_vectors.toLocaleString()}
            </p>
          </div>
          <div className="rounded-2xl border border-slate-200/70 bg-white/80 p-4">
            <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">Embedding Dimension</p>
            <p className="mt-2 text-2xl font-semibold text-slate-900">{stats.vector_dimension}</p>
          </div>
          {Object.keys(native).length > 0 ? (
            <div className="rounded-2xl border border-slate-200/70 bg-white/80 p-4">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                Native Index Settings
              </p>
              <div className="mt-3 grid gap-2 text-sm text-slate-600 sm:grid-cols-2">
                {"metric" in native ? (
                  <div>
                    <span className="text-slate-400">Metric</span>
                    <div className="font-semibold text-slate-800">{native.metric}</div>
                  </div>
                ) : null}
                {"m" in native ? (
                  <div>
                    <span className="text-slate-400">M</span>
                    <div className="font-semibold text-slate-800">{native.m}</div>
                  </div>
                ) : null}
                {"ef_construction" in native ? (
                  <div>
                    <span className="text-slate-400">efConstruction</span>
                    <div className="font-semibold text-slate-800">{native.ef_construction}</div>
                  </div>
                ) : null}
                {"ef_search" in native ? (
                  <div>
                    <span className="text-slate-400">efSearch</span>
                    <div className="font-semibold text-slate-800">{native.ef_search}</div>
                  </div>
                ) : null}
                {"max_level" in native ? (
                  <div>
                    <span className="text-slate-400">Max Level</span>
                    <div className="font-semibold text-slate-800">{native.max_level}</div>
                  </div>
                ) : null}
              </div>
            </div>
          ) : null}
        </div>
      ) : null}
    </Card>
  );
}
