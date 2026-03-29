import { DatasetLoader } from "./components/DatasetLoader";
import { SearchPanel } from "./components/SearchPanel";
import { StatsPanel } from "./components/StatsPanel";
import { Badge, Button } from "./components/ui";

export default function App() {
  return (
    <div className="hero-glow min-h-screen">
      <div className="mx-auto flex max-w-6xl flex-col gap-6 px-6 py-10 lg:px-10">
        <header className="rounded-3xl border border-slate-200/70 bg-white/80 p-8 shadow-card">
          <div className="flex flex-wrap items-center justify-between gap-6">
            <div className="space-y-3">
              <Badge className="text-blue-700">
                <span className="h-2 w-2 rounded-full bg-blue-500" />
                Micro VectorDB
              </Badge>
              <h1 className="font-display text-3xl font-semibold text-slate-900 sm:text-4xl">
                Vector Search Dashboard
              </h1>
              <p className="max-w-2xl text-sm text-slate-600 sm:text-base">
                Monitor your dataset, build the index, and run semantic searches with a clean,
                production-ready interface.
              </p>
            </div>
            <div className="flex flex-col gap-3 text-sm text-slate-600">
              <div className="flex items-center gap-3">
                <Button variant="secondary" className="w-full" onClick={() => window.location.reload()}>
                  Refresh UI
                </Button>
              </div>
            </div>
          </div>
        </header>

        <section className="grid gap-6 lg:grid-cols-[1.2fr_0.8fr]">
          <DatasetLoader />
          <StatsPanel />
        </section>

        <SearchPanel />
      </div>
    </div>
  );
}
