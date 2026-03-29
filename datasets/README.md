# Datasets

This project uses common ANN benchmarks such as SIFT1M. The SIFT dataset is
distributed as FAISS-style `.fvecs` and `.ivecs` files.

Expected files for the benchmark script:

- `sift_base.fvecs`
- `sift_query.fvecs`
- `sift_groundtruth.ivecs`

You can download these from public ANN benchmark repositories and place them
in this directory (or any directory passed to `benchmarks/bench_hnsw.py`).
