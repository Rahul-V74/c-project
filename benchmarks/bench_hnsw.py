import argparse
import time
from pathlib import Path
from typing import Tuple

import numpy as np

import microvectordb
from microvectordb.dataset_loader import load_fvecs, load_ivecs


def compute_recall_at_k(results: np.ndarray, truth: np.ndarray, k: int) -> float:
    if results.size == 0 or truth.size == 0:
        return 0.0
    hits = 0
    for i in range(results.shape[0]):
        gt = set(truth[i, :k])
        hits += sum(1 for idx in results[i, :k] if idx in gt)
    return hits / (results.shape[0] * k)


def load_sift_dataset(dataset_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    base = load_fvecs(str(dataset_dir / "sift_base.fvecs"))
    queries = load_fvecs(str(dataset_dir / "sift_query.fvecs"))
    groundtruth = load_ivecs(str(dataset_dir / "sift_groundtruth.ivecs"))
    return base, queries, groundtruth


def main() -> None:
    parser = argparse.ArgumentParser(description="HNSW benchmark on SIFT-like datasets.")
    parser.add_argument("--dataset-dir", required=True, help="Directory with SIFT fvecs/ivecs files")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    base, queries, groundtruth = load_sift_dataset(Path(args.dataset_dir))
    dim = base.shape[1]

    db = microvectordb.VectorDB(dim=dim)

    t0 = time.time()
    for vec in base:
        db.insert(vec.astype("float32").tolist())
    build_time = time.time() - t0

    t1 = time.time()
    results = []
    for vec in queries:
        neighbors = db.search(vec.astype("float32").tolist(), k=args.k)
        results.append(neighbors)
    total_time = time.time() - t1

    results = np.asarray(results, dtype=np.int32)
    recall = compute_recall_at_k(results, groundtruth, args.k)

    avg_latency_ms = (total_time / queries.shape[0]) * 1000.0
    qps = queries.shape[0] / total_time

    print("\nBenchmark Results")
    print("| Metric | Value |")
    print("| --- | --- |")
    print(f"| Vectors | {base.shape[0]} |")
    print(f"| Dimension | {dim} |")
    print(f"| Build time (s) | {build_time:.3f} |")
    print(f"| Avg latency (ms) | {avg_latency_ms:.3f} |")
    print(f"| QPS | {qps:.2f} |")
    print(f"| Recall@{args.k} | {recall:.4f} |")


if __name__ == "__main__":
    main()
