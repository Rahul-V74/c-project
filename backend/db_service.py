import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger("microvectordb.db_service")
ENGINE_BINARY = Path(__file__).resolve().parent.parent / "cpp_engine" / "bin" / "main"


@dataclass
class DBState:
    index_path: Optional[str] = None
    texts: List[str] = None
    embeddings: Optional[np.ndarray] = None
    dimension: int = 0
    metric: str = "l2"
    hnsw_params: Optional[dict] = None

    def __post_init__(self) -> None:
        if self.texts is None:
            self.texts = []


class VectorDBService:
    def __init__(self) -> None:
        self._state = DBState()
        self._loading = False

    @property
    def loading(self) -> bool:
        return self._loading

    def reset(self) -> None:
        logger.info("[ENGINE] Resetting vector DB state")
        self._state = DBState()

    def _ensure_engine_available(self) -> None:
        """
        Validates that the C++ engine binary exists and is executable.
        Raises RuntimeError immediately — NO Python fallback is attempted.
        """
        if not ENGINE_BINARY.exists():
            raise RuntimeError(
                f"[ENGINE] FATAL: C++ engine binary not found at {ENGINE_BINARY}. "
                "Build the C++ engine first (see cpp_engine/README)."
            )
        if not ENGINE_BINARY.is_file():
            raise RuntimeError(
                f"[ENGINE] FATAL: C++ engine path is not a file: {ENGINE_BINARY}"
            )
        if not os.access(ENGINE_BINARY, os.X_OK):
            raise RuntimeError(
                f"[ENGINE] FATAL: C++ engine binary is not executable: {ENGINE_BINARY}. "
                "Run: chmod +x cpp_engine/bin/main"
            )

    def _run_engine(self, args: List[str]) -> str:
        """
        Runs the C++ engine subprocess.
        Always uses the native C++ binary — Python fallback is NOT available.
        """
        self._ensure_engine_available()
        cmd = [str(ENGINE_BINARY), *args]

        # ── This is the canonical log line confirming C++ is in use ──────────
        logger.info("[ENGINE] Running native C++ engine: %s", " ".join(cmd))

        try:
            completed = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr.strip() if exc.stderr else ""
            stdout = exc.stdout.strip() if exc.stdout else ""
            detail = stderr or stdout or str(exc)
            logger.error("[ENGINE] C++ engine process failed (exit %s): %s", exc.returncode, detail)
            raise RuntimeError(f"[ENGINE] C++ engine failed (exit {exc.returncode}): {detail}") from exc
        except FileNotFoundError as exc:
            logger.error("[ENGINE] Binary not found when executing: %s", exc)
            raise RuntimeError(f"[ENGINE] Cannot execute C++ binary: {exc}") from exc

        logger.debug("[ENGINE] C++ engine stdout: %s", completed.stdout[:200])
        return completed.stdout.strip()

    def _write_vectors_file(self, vectors: np.ndarray) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            np.savetxt(handle, vectors.astype("float32", copy=False), fmt="%.9g")
            return handle.name

    def _write_query_file(self, query_vector: List[float]) -> str:
        arr = np.asarray(query_vector, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError("Query vector must be 1D")
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            np.savetxt(handle, arr.reshape(1, -1), fmt="%.9g")
            return handle.name

    def _write_groundtruth_file(self, groundtruth: List[List[int]]) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            for row in groundtruth:
                handle.write(" ".join(str(item) for item in row))
                handle.write("\n")
            return handle.name

    def _build_native_index(
        self,
        embeddings: np.ndarray,
        metric: str,
        M: int,
        ef_construction: int,
        ef_search: int,
    ) -> str:
        """Builds the HNSW index using the C++ engine. Raises on failure — no fallback."""
        logger.info("[ENGINE] Building native C++ HNSW index for %d vectors (dim=%d)",
                    embeddings.shape[0], embeddings.shape[1])
        dataset_path = self._write_vectors_file(embeddings)
        index_handle = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
        index_path = index_handle.name
        index_handle.close()
        try:
            self._run_engine(
                [
                    "build",
                    dataset_path,
                    index_path,
                    "--metric",
                    metric,
                    "--M",
                    str(M),
                    "--ef-construction",
                    str(ef_construction),
                    "--ef-search",
                    str(ef_search),
                ]
            )
        finally:
            if os.path.exists(dataset_path):
                os.unlink(dataset_path)
        logger.info("[ENGINE] Native C++ index built successfully → %s", index_path)
        return index_path

    def _search_native_index(
        self,
        index_path: str,
        query_vector: List[float],
        k: int,
        ef_search: Optional[int] = None,
    ) -> List[int]:
        """Searches the C++ HNSW index. Raises on failure — no fallback."""
        logger.info("[ENGINE] Searching native C++ index (k=%d) at %s", k, index_path)
        query_path = self._write_query_file(query_vector)
        try:
            args = ["search-one", query_path, str(k), index_path]
            if ef_search is not None:
                args.extend(["--ef-search", str(ef_search)])
            output = self._run_engine(args)
        finally:
            if os.path.exists(query_path):
                os.unlink(query_path)

        if not output:
            logger.warning("[ENGINE] C++ engine returned empty results")
            return []

        ids = [int(part) for part in output.split()]
        logger.info("[ENGINE] C++ engine returned %d result IDs: %s", len(ids), ids[:5])
        return ids

    def _parse_key_value_output(self, output: str) -> dict:
        parsed: dict = {}
        for line in output.splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            normalized = key.strip().lower().replace(" ", "_")
            if normalized == "efsearch":
                normalized = "ef_search"
            elif normalized == "efconstruction":
                normalized = "ef_construction"
            elif normalized == "max_level":
                normalized = "max_level"
            parsed[normalized] = value.strip()

        for key in (
            "vectors",
            "dimension",
            "max_level",
            "ef_search",
            "m",
            "m0",
            "ef_construction",
            "queries",
        ):
            if key in parsed:
                try:
                    parsed[key] = int(float(parsed[key]))
                except ValueError:
                    pass
        if "qps" in parsed:
            try:
                parsed["qps"] = float(parsed["qps"])
            except ValueError:
                pass
        if "avg_latency_(ms)" in parsed:
            try:
                parsed["avg_latency_ms"] = float(parsed.pop("avg_latency_(ms)"))
            except ValueError:
                pass
        if "recall@k" in parsed:
            try:
                parsed["recall_at_k"] = float(parsed.pop("recall@k"))
            except ValueError:
                pass
        return parsed

    def _native_stats(self) -> dict:
        if self._state.index_path is None:
            return {}
        output = self._run_engine(["stats", self._state.index_path])
        return self._parse_key_value_output(output)

    def benchmark_search(
        self,
        query_vectors: np.ndarray,
        k: int,
        groundtruth: Optional[List[List[int]]] = None,
        ef_search: Optional[int] = None,
    ) -> dict:
        if self._state.index_path is None:
            raise RuntimeError("VectorDB is not initialized")
        if query_vectors.ndim != 2:
            raise ValueError("Query vectors must be 2D")
        if k <= 0:
            raise ValueError("k must be positive")

        query_path = self._write_vectors_file(query_vectors)
        groundtruth_path = ""
        if groundtruth is not None:
            if len(groundtruth) != query_vectors.shape[0]:
                raise ValueError("Groundtruth size must match number of queries")
            groundtruth_path = self._write_groundtruth_file(groundtruth)

        try:
            args = ["search", query_path, str(k), self._state.index_path]
            if groundtruth_path:
                args.append(groundtruth_path)
            if ef_search is not None:
                args.extend(["--ef-search", str(ef_search)])
            output = self._run_engine(args)
        finally:
            if os.path.exists(query_path):
                os.unlink(query_path)
            if groundtruth_path and os.path.exists(groundtruth_path):
                os.unlink(groundtruth_path)

        return {
            "raw_output": output,
            "metrics": self._parse_key_value_output(output),
        }

    def build_from_embeddings(
        self,
        texts: List[str],
        embeddings: np.ndarray,
        metric: str = "l2",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
    ) -> None:
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be 2D")
        if len(texts) != embeddings.shape[0]:
            raise ValueError("Texts and embeddings size mismatch")

        dim = embeddings.shape[1]
        logger.info("[ENGINE] Building vector DB: %d texts, dimension=%d (metric=%s)",
                    len(texts), dim, metric)

        # Always use C++ engine — raises RuntimeError on any failure
        index_path = self._build_native_index(embeddings, metric, M, ef_construction, ef_search)

        self._state = DBState(
            index_path=index_path,
            texts=texts,
            embeddings=embeddings.astype("float32", copy=False),
            dimension=dim,
            metric=metric,
            hnsw_params={
                "M": M,
                "ef_construction": ef_construction,
                "ef_search": ef_search,
            },
        )
        logger.info("[ENGINE] Vector DB ready: %d vectors indexed via C++ engine", len(texts))

    def search(self, query_vector: List[float], k: int, ef_search: Optional[int] = None) -> List[dict]:
        if self._state.index_path is None:
            raise RuntimeError("VectorDB is not initialized")
        if k <= 0:
            return []
        if self._state.dimension and len(query_vector) != self._state.dimension:
            raise ValueError(
                f"Query vector dimension {len(query_vector)} "
                f"does not match index dimension {self._state.dimension}"
            )

        logger.info("[ENGINE] Search request: k=%d over %d indexed texts", k, len(self._state.texts))

        # Always use C++ engine — raises RuntimeError on any failure
        ids = self._search_native_index(self._state.index_path, query_vector, k, ef_search=ef_search)
        logger.info("[ENGINE] C++ search complete — retrieved %d result IDs", len(ids))

        results = []
        q = np.asarray(query_vector, dtype=np.float32)
        metric = (self._state.metric or "l2").lower()

        for idx in ids:
            if idx < 0 or idx >= len(self._state.texts):
                logger.warning("[ENGINE] Skipping out-of-range ID %d (total texts: %d)",
                               idx, len(self._state.texts))
                continue
            vec = self._state.embeddings[idx]
            if metric == "cosine":
                denom = float(np.linalg.norm(q) * np.linalg.norm(vec))
                if denom == 0.0:
                    dist = 1.0
                else:
                    dist = float(1.0 - (np.dot(q, vec) / denom))
            else:
                dist = float(np.linalg.norm(q - vec))
            results.append(
                {
                    "id": int(idx),
                    "distance": dist,
                    "text": self._state.texts[idx],
                }
            )

        distances = [row["distance"] for row in results]
        logger.info("[ENGINE] Top distances: %s", distances[:3])
        logger.info("[ENGINE] Top IDs: %s", ids[:3])
        return results

    def stats(self) -> dict:
        payload = {
            "number_of_vectors": len(self._state.texts),
            "vector_dimension": self._state.dimension,
        }
        native = self._native_stats()
        if native:
            payload["native"] = native
        return payload

    def save(self, path: str) -> None:
        if self._state.index_path is None:
            raise RuntimeError("VectorDB is not initialized")

        logger.info("[ENGINE] Persisting vector DB to %s", path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        shutil.copyfile(self._state.index_path, path)

        meta_path = path + ".meta.json"
        embed_path = path + ".embeddings.npy"

        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "texts": self._state.texts,
                    "dimension": self._state.dimension,
                    "metric": self._state.metric,
                    "hnsw_params": self._state.hnsw_params or {},
                },
                handle,
            )

        np.save(embed_path, self._state.embeddings)
        self._state.index_path = path

    def load(self, path: str) -> None:
        logger.info("[ENGINE] Restoring vector DB from %s", path)
        meta_path = path + ".meta.json"
        embed_path = path + ".embeddings.npy"

        if not os.path.exists(path):
            raise RuntimeError(f"Index file not found: {path}")

        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)

        texts = meta["texts"]
        dimension = int(meta["dimension"])
        metric = meta.get("metric", "l2")
        hnsw_params = meta.get("hnsw_params", {})
        embeddings = np.load(embed_path).astype("float32", copy=False)

        self._state = DBState(
            index_path=path,
            texts=texts,
            embeddings=embeddings,
            dimension=dimension,
            metric=metric,
            hnsw_params=hnsw_params,
        )
        logger.info("[ENGINE] Vector DB restored: %d vectors, dimension=%d", len(texts), dimension)


vector_db_service = VectorDBService()
