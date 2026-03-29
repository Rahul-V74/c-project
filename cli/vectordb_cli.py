import argparse
import os
from pathlib import Path
from typing import List

import numpy as np

import microvectordb
from microvectordb.dataset_loader import (
    load_csv_vectors,
    load_fvecs,
    load_hdf5_vectors,
    load_npy_vectors,
)


def _load_vectors(path: str) -> np.ndarray:
    path_obj = Path(path)
    suffix = path_obj.suffix.lower()
    if suffix == ".csv":
        return load_csv_vectors(path)
    if suffix == ".npy":
        return load_npy_vectors(path)
    if suffix in {".h5", ".hdf5"}:
        return load_hdf5_vectors(path)
    if suffix == ".fvecs":
        return load_fvecs(path)
    raise ValueError(f"Unsupported dataset format: {suffix}")


def _parse_query_vector(query: str) -> List[float]:
    if os.path.exists(query):
        data = _load_vectors(query)
        if data.shape[0] == 0:
            raise ValueError("Query file is empty")
        return data[0].astype("float32").tolist()
    parts = [x.strip() for x in query.split(",") if x.strip()]
    if not parts:
        raise ValueError("Invalid query vector")
    return [float(x) for x in parts]


def cmd_build(args: argparse.Namespace) -> None:
    vectors = _load_vectors(args.dataset)
    if vectors.shape[0] == 0:
        raise ValueError("Dataset is empty")

    db = microvectordb.VectorDB(dim=vectors.shape[1])
    for vec in vectors:
        db.insert(vec.astype("float32").tolist())

    db.save(args.index)
    print(f"Built index with {vectors.shape[0]} vectors and saved to {args.index}")


def cmd_search(args: argparse.Namespace) -> None:
    db = microvectordb.VectorDB(dim=1)
    db.load(args.index)

    query = _parse_query_vector(args.query_vector)
    results = db.search(query, k=args.k)
    print("Neighbors:", results)


def cmd_stats(args: argparse.Namespace) -> None:
    db = microvectordb.VectorDB(dim=1)
    db.load(args.index)
    print(f"Index: {args.index}")
    print(f"Vectors: {db.size()}")
    print(f"Dimension: {db.dimension()}")
    print(f"Max level: {db.max_level()}")
    print(f"efSearch: {db.ef_search()}")


def cmd_save(args: argparse.Namespace) -> None:
    db = microvectordb.VectorDB(dim=1)
    db.load(args.index)
    db.save(args.output)
    print(f"Saved index to {args.output}")


def cmd_load(args: argparse.Namespace) -> None:
    db = microvectordb.VectorDB(dim=1)
    db.load(args.index)
    print(f"Loaded index: {args.index}")
    print(f"Vectors: {db.size()}")
    print(f"Dimension: {db.dimension()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="VectorDB CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build an index from a dataset")
    build_parser.add_argument("dataset", help="Dataset file path")
    build_parser.add_argument("--index", default="index.bin", help="Output index path")
    build_parser.set_defaults(func=cmd_build)

    search_parser = subparsers.add_parser("search", help="Search nearest neighbors")
    search_parser.add_argument("query_vector", help="Comma-separated vector or file path")
    search_parser.add_argument("--index", default="index.bin", help="Index path")
    search_parser.add_argument("-k", type=int, default=10, help="Top-k neighbors")
    search_parser.set_defaults(func=cmd_search)

    stats_parser = subparsers.add_parser("stats", help="Show index stats")
    stats_parser.add_argument("--index", default="index.bin", help="Index path")
    stats_parser.set_defaults(func=cmd_stats)

    save_parser = subparsers.add_parser("save", help="Save index to a new path")
    save_parser.add_argument("output", help="Output index path")
    save_parser.add_argument("--index", default="index.bin", help="Input index path")
    save_parser.set_defaults(func=cmd_save)

    load_parser = subparsers.add_parser("load", help="Load index and print stats")
    load_parser.add_argument("index", help="Index path")
    load_parser.set_defaults(func=cmd_load)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
