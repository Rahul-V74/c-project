import csv
from pathlib import Path
from typing import Optional

import numpy as np


def load_csv_vectors(path: str, expected_dim: Optional[int] = None) -> np.ndarray:
    """
    Load vectors from a CSV file into a float32 numpy array.

    Each row corresponds to one vector. Non-numeric columns are not supported.
    """
    path = Path(path)
    vectors = []
    with path.open("r", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            vec = [float(x) for x in row]
            if expected_dim is not None and len(vec) != expected_dim:
                raise ValueError("CSV vector dimension mismatch")
            vectors.append(vec)

    if not vectors:
        return np.zeros((0, 0), dtype=np.float32)

    array = np.asarray(vectors, dtype=np.float32)
    if expected_dim is not None and array.shape[1] != expected_dim:
        raise ValueError("CSV vector dimension mismatch")
    return array


def load_npy_vectors(path: str, expected_dim: Optional[int] = None) -> np.ndarray:
    """
    Load vectors from a .npy file.
    """
    array = np.load(path).astype(np.float32, copy=False)
    if array.ndim != 2:
        raise ValueError("NPY file must contain a 2D array")
    if expected_dim is not None and array.shape[1] != expected_dim:
        raise ValueError("NPY vector dimension mismatch")
    return array


def load_hdf5_vectors(path: str, dataset: str = "vectors", expected_dim: Optional[int] = None) -> np.ndarray:
    """
    Load vectors from an HDF5 file.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("h5py is required for HDF5 dataset loading") from exc

    with h5py.File(path, "r") as handle:
        data = handle[dataset][:]

    array = np.asarray(data, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("HDF5 dataset must contain a 2D array")
    if expected_dim is not None and array.shape[1] != expected_dim:
        raise ValueError("HDF5 vector dimension mismatch")
    return array


def load_fvecs(path: str) -> np.ndarray:
    """
    Load FAISS-style .fvecs files (SIFT, GIST, etc.).
    Each vector is stored as: int32 dim followed by dim float32 values.
    """
    data = np.fromfile(path, dtype=np.int32)
    if data.size == 0:
        return np.zeros((0, 0), dtype=np.float32)

    dim = data[0]
    if dim <= 0:
        raise ValueError("Invalid fvecs dimension")

    data = data.reshape(-1, dim + 1)
    vectors = data[:, 1:].view(np.float32)
    return vectors


def load_ivecs(path: str) -> np.ndarray:
    """
    Load FAISS-style .ivecs files (ground truth neighbors).
    Each vector is stored as: int32 dim followed by dim int32 values.
    """
    data = np.fromfile(path, dtype=np.int32)
    if data.size == 0:
        return np.zeros((0, 0), dtype=np.int32)

    dim = data[0]
    if dim <= 0:
        raise ValueError("Invalid ivecs dimension")

    data = data.reshape(-1, dim + 1)
    vectors = data[:, 1:]
    return vectors
