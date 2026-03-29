import argparse
import time
from pathlib import Path
from typing import Tuple

import numpy as np

try:
    import faiss
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Faiss is not installed. Install it with `pip install faiss-cpu` and rerun the benchmark."
    ) from exc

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
    base = load_fvecs(str(dataset_dir / "sift_base.fvecs")).astype(np.float32, copy=False)
    queries = load_fvecs(str(dataset_dir / "sift_query.fvecs")).astype(np.float32, copy=False)
    groundtruth = load_ivecs(str(dataset_dir / "sift_groundtruth.ivecs"))
    return base, queries, groundtruth


def build_index(
    base: np.ndarray,
    index_type: str,
    nlist: int,
    nprobe: int,
) -> tuple[faiss.Index, float]:
    dim = base.shape[1]

    if index_type == "flat":
        index = faiss.IndexFlatL2(dim)
        train_time = 0.0
    elif index_type == "ivf_flat":
        quantizer = faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_L2)
        t0 = time.time()
        index.train(base)
        train_time = time.time() - t0
        index.nprobe = nprobe
    else:
        raise ValueError(f"Unsupported index type: {index_type}")

    return index, train_time


def main() -> None:
    parser = argparse.ArgumentParser(description="Faiss benchmark on SIFT-like datasets.")
    parser.add_argument("--dataset-dir", required=True, help="Directory with SIFT fvecs/ivecs files")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--index-type", choices=["flat", "ivf_flat"], default="flat")
    parser.add_argument("--nlist", type=int, default=1024, help="IVF cluster count")
    parser.add_argument("--nprobe", type=int, default=16, help="IVF probes at query time")
    args = parser.parse_args()

    base, queries, groundtruth = load_sift_dataset(Path(args.dataset_dir))
    dim = base.shape[1]

    index, train_time = build_index(base, args.index_type, args.nlist, args.nprobe)

    t0 = time.time()
    index.add(base)
    build_time = time.time() - t0

    t1 = time.time()
    _, indices = index.search(queries, args.k)
    total_time = time.time() - t1

    recall = compute_recall_at_k(indices, groundtruth, args.k)
    avg_latency_ms = (total_time / queries.shape[0]) * 1000.0
    qps = queries.shape[0] / total_time

    print("\nFaiss Benchmark Results")
    print("| Metric | Value |")
    print("| --- | --- |")
    print(f"| Index type | {args.index_type} |")
    print(f"| Vectors | {base.shape[0]} |")
    print(f"| Dimension | {dim} |")
    if args.index_type == "ivf_flat":
        print(f"| nlist | {args.nlist} |")
        print(f"| nprobe | {args.nprobe} |")
        print(f"| Train time (s) | {train_time:.3f} |")
    print(f"| Build time (s) | {build_time:.3f} |")
    print(f"| Avg latency (ms) | {avg_latency_ms:.3f} |")
    print(f"| QPS | {qps:.2f} |")
    print(f"| Recall@{args.k} | {recall:.4f} |")


if __name__ == "__main__":
    main()
