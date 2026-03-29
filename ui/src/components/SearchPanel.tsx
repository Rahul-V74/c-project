import { useEffect, useMemo, useState } from "react";

import { SearchResult, getStats, search } from "../api/api";
import { Badge, Button, Card, Input, SectionTitle } from "./ui";

const statusTone = {
  idle: "text-slate-500",
  loading: "text-blue-600",
  done: "text-emerald-600",
  error: "text-rose-600",
};

export function SearchPanel() {
  const [query, setQuery] = useState("");
  const [k, setK] = useState(5);
  const [efSearch, setEfSearch] = useState<number | "">("");
  const [results, setResults] = useState<SearchResult[]>([]);
  const [status, setStatus] = useState("idle");
  const [message, setMessage] = useState("");
  const [canSearch, setCanSearch] = useState(false);

  async function refreshAvailability() {
    try {
      const stats = await getStats();
      const ready = stats.number_of_vectors > 0;
      setCanSearch(ready);
      setMessage(ready ? "" : "Load the dataset or an index before searching.");
    } catch (err) {
      setCanSearch(false);
      setMessage((err as Error).message);
    }
  }

  useEffect(() => {
    void refreshAvailability();
    window.addEventListener("vectordb:loaded", refreshAvailability);
    return () => window.removeEventListener("vectordb:loaded", refreshAvailability);
  }, []);

  async function handleSearch() {
    if (!canSearch) {
      setStatus("error");
      setMessage("Load the dataset or an index before searching.");
      return;
    }
    setStatus("loading");
    setMessage("Running semantic search...");
    try {
      const res = await search(query, k, efSearch === "" ? undefined : Number(efSearch));
      setResults(res);
      setStatus("done");
      setMessage(res.length === 0 ? "No results returned." : `Found ${res.length} results.`);
    } catch (err) {
      setResults([]);
      setStatus("error");
      setMessage((err as Error).message);
    }
  }

  const topBadge = useMemo(() => {
    if (!canSearch) return "Offline";
    if (status === "loading") return "Searching";
    if (status === "done") return "Ready";
    if (status === "error") return "Error";
    return "Idle";
  }, [canSearch, status]);

  return (
    <Card className="p-6 animate-rise">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <SectionTitle
          title="Semantic Search"
          subtitle="Query the vector index and explore the closest matches."
        />
        <Badge className="text-slate-700">
          <span className={`h-2 w-2 rounded-full ${canSearch ? "bg-emerald-500" : "bg-slate-300"}`} />
          {topBadge}
        </Badge>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-[320px_1fr]">
        <div className="space-y-4">
          <div className="rounded-2xl border border-slate-200/70 bg-white/80 p-4 shadow-sm">
            <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">Query</label>
            <Input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Deep learning tutorial for beginners"
              className="mt-2"
            />
          </div>

          <div className="rounded-2xl border border-slate-200/70 bg-white/80 p-4 shadow-sm">
            <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">Top K</label>
            <Input
              type="number"
              min={1}
              value={k}
              onChange={(e) => setK(Number(e.target.value))}
              className="mt-2"
            />
          </div>

          <div className="rounded-2xl border border-slate-200/70 bg-white/80 p-4 shadow-sm">
            <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              efSearch Override
            </label>
            <Input
              type="number"
              min={10}
              step={10}
              value={efSearch}
              onChange={(e) => setEfSearch(e.target.value === "" ? "" : Number(e.target.value))}
              placeholder="Use index default"
              className="mt-2"
            />
          </div>

          <div className="flex flex-wrap gap-3">
            <Button
              onClick={handleSearch}
              disabled={status === "loading" || query.length === 0 || !canSearch}
              className="flex-1"
            >
              {status === "loading" ? "Searching..." : "Run Search"}
            </Button>
            <Button
              variant="secondary"
              onClick={() => {
                setStatus("idle");
                void refreshAvailability();
              }}
              disabled={status === "loading"}
            >
              Refresh
            </Button>
          </div>

          <div className="rounded-2xl border border-slate-200/70 bg-white/70 px-4 py-3 text-sm">
            <p className={statusTone[status as keyof typeof statusTone]}>
              {message || "Enter a query to start searching the vector space."}
            </p>
            {!canSearch ? (
              <p className="mt-2 text-xs text-slate-400">
                Search is disabled until vectors are loaded.
              </p>
            ) : null}
          </div>
        </div>

        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="font-display text-base font-semibold text-slate-900">Results</h3>
            <span className="text-sm text-slate-500">
              {results.length > 0 ? `${results.length} matches` : "No matches yet"}
            </span>
          </div>

          {status === "loading" ? (
            <div className="space-y-3">
              {[0, 1, 2].map((item) => (
                <div
                  key={item}
                  className="h-24 animate-pulse rounded-2xl border border-slate-200/70 bg-white/70"
                />
              ))}
            </div>
          ) : null}

          {status !== "loading" && results.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-slate-200 bg-white/70 p-8 text-center text-sm text-slate-500">
              No results yet. Run a search to see nearest neighbors.
            </div>
          ) : null}

          {results.length > 0 ? (
            <div className="space-y-3">
              {results.map((row, index) => (
                <div
                  key={row.id}
                  className="group rounded-2xl border border-slate-200/70 bg-white/85 p-4 shadow-sm transition duration-200 ease-out hover:-translate-y-0.5 hover:shadow-lg"
                >
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex items-center gap-3">
                      <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-blue-50 text-sm font-semibold text-blue-600">
                        #{index + 1}
                      </div>
                      <div>
                        <p className="text-xs uppercase tracking-wide text-slate-400">Vector ID</p>
                        <p className="text-sm font-semibold text-slate-800">{row.id}</p>
                      </div>
                    </div>
                    <Badge className="text-blue-700">
                      Distance
                      <span className="ml-1 rounded-full bg-blue-50 px-2 py-0.5 text-xs font-semibold text-blue-700">
                        {row.distance.toFixed(4)}
                      </span>
                    </Badge>
                  </div>
                  <p className="mt-3 text-sm leading-relaxed text-slate-600">{row.text}</p>
                </div>
              ))}
            </div>
          ) : null}
        </div>
      </div>
    </Card>
  );
}
