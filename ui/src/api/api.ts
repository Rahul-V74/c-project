export type SearchResult = {
  id: number;
  distance: number;
  text: string;
};

const env = import.meta.env as Record<string, string | undefined>;
const configuredApiBase = env.VITE_API_BASE?.trim();

export const API_BASE = (configuredApiBase || "http://localhost:8000").replace(/\/$/, "");
export const API_BASE_SOURCE = configuredApiBase ? "VITE_API_BASE" : "default";

type ApiErrorBody = {
  detail?: string;
  message?: string;
};

async function parseError(response: Response): Promise<string> {
  let detail = "";

  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    const body = (await response.json()) as ApiErrorBody;
    detail = body.detail || body.message || "";
  } else {
    detail = (await response.text()).trim();
  }

  return detail || `${response.status} ${response.statusText}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`;
  console.debug(`[api] ${init?.method || "GET"} ${url}`);

  let response: Response;
  try {
    response = await fetch(url, init);
  } catch (error) {
    throw new Error(
      `Unable to reach backend at ${API_BASE}. Start the FastAPI server on port 8000 or set VITE_API_BASE.`,
    );
  }

  if (!response.ok) {
    const detail = await parseError(response);
    throw new Error(`Request to ${url} failed: ${detail}`);
  }

  return (await response.json()) as T;
}

export async function loadDataset(
  dataset: string,
  limit: number,
  options?: {
    metric?: string;
    M?: number;
    ef_construction?: number;
    ef_search?: number;
  },
): Promise<{ status: string; dataset: string; samples: number }> {
  return requestJson("/dataset/load", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dataset,
      limit,
      metric: options?.metric,
      M: options?.M,
      ef_construction: options?.ef_construction,
      ef_search: options?.ef_search,
    }),
  });
}

export async function search(
  query: string,
  k: number,
  efSearch?: number,
): Promise<SearchResult[]> {
  const data = await requestJson<{ results: SearchResult[] }>("/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      k,
      ef_search: efSearch ?? null,
    }),
  });
  return data.results;
}

export type NativeStats = {
  vectors?: number;
  dimension?: number;
  max_level?: number;
  ef_search?: number;
  m?: number;
  m0?: number;
  ef_construction?: number;
  metric?: string;
  index?: string;
};

export async function getStats(): Promise<{
  number_of_vectors: number;
  vector_dimension: number;
  native?: NativeStats;
}> {
  return requestJson("/stats");
}
