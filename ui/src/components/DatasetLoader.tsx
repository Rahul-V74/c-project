import { useMemo, useState } from "react";

import { loadDataset } from "../api/api";
import { Badge, Button, Card, SectionTitle } from "./ui";

export function DatasetLoader() {
  const [status, setStatus] = useState("idle");
  const [message, setMessage] = useState("");
  const [dataset, setDataset] = useState("ag_news");
  const [limit, setLimit] = useState(1000);
  const [metric, setMetric] = useState("l2");
  const [M, setM] = useState(16);
  const [efConstruction, setEfConstruction] = useState(200);
  const [efSearch, setEfSearch] = useState(50);

  async function handleLoad() {
    setStatus("loading");
    setMessage(
      `Loading ${dataset.toUpperCase()}, generating embeddings, and building the index. This can take a while.`,
    );
    try {
      const res = await loadDataset(dataset, limit, {
        metric,
        M,
        ef_construction: efConstruction,
        ef_search: efSearch,
      });
      setStatus("done");
      setMessage(`Loaded ${res.samples} samples from ${res.dataset}`);
      window.dispatchEvent(new Event("vectordb:loaded"));
    } catch (err) {
      setStatus("error");
      setMessage((err as Error).message);
    }
  }

  const statusLabel = useMemo(() => {
    switch (status) {
      case "loading":
        return "Indexing";
      case "done":
        return "Ready";
      case "error":
        return "Error";
      default:
        return "Idle";
    }
  }, [status]);

  const statusColor =
    status === "done"
      ? "bg-emerald-500"
      : status === "loading"
        ? "bg-blue-500 animate-pulse"
        : status === "error"
          ? "bg-rose-500"
          : "bg-slate-300";

  return (
    <Card className="p-6 animate-rise">
      <div className="flex items-start justify-between gap-4">
        <SectionTitle
          title="Dataset Loader"
          subtitle="Generate embeddings and build the vector index with one click."
        />
        <Badge>
          <span className={`h-2 w-2 rounded-full ${statusColor}`} />
          {statusLabel}
        </Badge>
      </div>

      <div className="mt-6 grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-200/70 bg-white/80 p-4 shadow-sm">
          <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">Dataset</label>
          <select
            value={dataset}
            onChange={(event) => setDataset(event.target.value)}
            className="mt-2 w-full rounded-xl border border-slate-200 bg-white/90 px-3 py-2 text-sm text-slate-700 shadow-sm focus:border-blue-400 focus:outline-none focus:ring-2 focus:ring-blue-100"
            disabled={status === "loading"}
          >
            <option value="ag_news">AG News</option>
            <option value="imdb">IMDB</option>
          </select>
        </div>
        <div className="rounded-2xl border border-slate-200/70 bg-white/80 p-4 shadow-sm">
          <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">Limit</label>
          <input
            type="number"
            min={100}
            step={100}
            value={limit}
            onChange={(event) => setLimit(Number(event.target.value))}
            className="mt-2 w-full rounded-xl border border-slate-200 bg-white/90 px-3 py-2 text-sm text-slate-700 shadow-sm focus:border-blue-400 focus:outline-none focus:ring-2 focus:ring-blue-100"
            disabled={status === "loading"}
          />
        </div>
        <div className="rounded-2xl border border-slate-200/70 bg-white/80 p-4 shadow-sm">
          <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">Metric</label>
          <select
            value={metric}
            onChange={(event) => setMetric(event.target.value)}
            className="mt-2 w-full rounded-xl border border-slate-200 bg-white/90 px-3 py-2 text-sm text-slate-700 shadow-sm focus:border-blue-400 focus:outline-none focus:ring-2 focus:ring-blue-100"
            disabled={status === "loading"}
          >
            <option value="l2">L2 (Euclidean)</option>
            <option value="cosine">Cosine</option>
          </select>
        </div>
        <div className="rounded-2xl border border-slate-200/70 bg-white/80 p-4 shadow-sm">
          <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">M</label>
          <input
            type="number"
            min={4}
            max={64}
            step={1}
            value={M}
            onChange={(event) => setM(Number(event.target.value))}
            className="mt-2 w-full rounded-xl border border-slate-200 bg-white/90 px-3 py-2 text-sm text-slate-700 shadow-sm focus:border-blue-400 focus:outline-none focus:ring-2 focus:ring-blue-100"
            disabled={status === "loading"}
          />
        </div>
        <div className="rounded-2xl border border-slate-200/70 bg-white/80 p-4 shadow-sm">
          <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            efConstruction
          </label>
          <input
            type="number"
            min={50}
            step={10}
            value={efConstruction}
            onChange={(event) => setEfConstruction(Number(event.target.value))}
            className="mt-2 w-full rounded-xl border border-slate-200 bg-white/90 px-3 py-2 text-sm text-slate-700 shadow-sm focus:border-blue-400 focus:outline-none focus:ring-2 focus:ring-blue-100"
            disabled={status === "loading"}
          />
        </div>
        <div className="rounded-2xl border border-slate-200/70 bg-white/80 p-4 shadow-sm">
          <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">efSearch</label>
          <input
            type="number"
            min={10}
            step={10}
            value={efSearch}
            onChange={(event) => setEfSearch(Number(event.target.value))}
            className="mt-2 w-full rounded-xl border border-slate-200 bg-white/90 px-3 py-2 text-sm text-slate-700 shadow-sm focus:border-blue-400 focus:outline-none focus:ring-2 focus:ring-blue-100"
            disabled={status === "loading"}
          />
        </div>
      </div>

      <div className="mt-6 flex flex-wrap items-center gap-3">
        <Button onClick={handleLoad} disabled={status === "loading"}>
          {status === "loading" ? "Building Index..." : "Load Dataset"}
        </Button>
        <Button
          variant="secondary"
          onClick={() => {
            setStatus("idle");
            setMessage("");
          }}
          disabled={status === "loading"}
        >
          Reset Status
        </Button>
      </div>

      <div className="mt-5 rounded-2xl border border-slate-200/70 bg-white/70 px-4 py-3 text-sm text-slate-600">
        {message || "Dataset not loaded yet. Start by building the index for search."}
      </div>
    </Card>
  );
}
