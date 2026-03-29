import argparse
from pathlib import Path

import numpy as np

from microvectordb.dataset_loader import load_csv_vectors, load_npy_vectors


def pca_2d(vectors: np.ndarray) -> np.ndarray:
    vectors = vectors - vectors.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(vectors, full_matrices=False)
    return np.dot(vectors, vt[:2].T)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize vectors with PCA.")
    parser.add_argument("path", help="CSV or NPY file")
    args = parser.parse_args()

    path = Path(args.path)
    if path.suffix == ".csv":
        vectors = load_csv_vectors(str(path))
    elif path.suffix == ".npy":
        vectors = load_npy_vectors(str(path))
    else:
        raise ValueError("Unsupported file format for visualization")

    if vectors.shape[0] == 0:
        raise ValueError("No vectors loaded")

    coords = pca_2d(vectors)

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install matplotlib for visualization: pip install matplotlib") from exc

    plt.figure(figsize=(6, 5))
    plt.scatter(coords[:, 0], coords[:, 1], s=8, alpha=0.7)
    plt.title("Vector Projection (PCA)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
