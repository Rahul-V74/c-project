"""
Python SDK entrypoint for the Micro VectorDB.

This package expects a pybind11 extension module to be available as
`microvectordb._microvectordb` (or another build system equivalent).
"""

from importlib import import_module

from .dataset_loader import (
    load_csv_vectors,
    load_fvecs,
    load_hdf5_vectors,
    load_ivecs,
    load_npy_vectors,
)


def _load_extension():
    try:
        return import_module("microvectordb._microvectordb")
    except Exception as exc:
        raise ImportError(
            "microvectordb extension module not found. "
            "Build the pybind11 bindings before using VectorDB."
        ) from exc


_ext = _load_extension()

VectorDB = _ext.VectorDB

__all__ = [
    "VectorDB",
    "load_csv_vectors",
    "load_fvecs",
    "load_hdf5_vectors",
    "load_ivecs",
    "load_npy_vectors",
]
