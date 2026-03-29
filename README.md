# Micro VectorDB

Micro VectorDB is a lightweight, local vector database built on a C++ HNSW
engine with Python bindings. It provides fast approximate nearest neighbor
search, persistence, and a small but practical SDK/CLI for real-world usage.

**Key features**
- HNSW-based ANN search with persistence
- Python SDK with dataset loaders
- Benchmarks and real-world demos
- CLI for building, searching, and inspecting indices

**Project structure**
- `cpp_engine/` — C++ HNSW core (index build/search/save/load)
- `python_bindings/` — pybind11 extension + Python SDK utilities
- `backend/` — FastAPI service for dataset loading + search
- `ui/` — React + TypeScript UI
- `examples/` — usage examples and demos
- `benchmarks/` — benchmarking scripts (SIFT-like datasets)
- `datasets/` — dataset notes and helpers
- `cli/` — command-line tool
- `docs/` — architecture and design notes

**Architecture diagram**
```
        +-----------------------------+
        |         Python SDK          |
        |  microvectordb.VectorDB     |
        +--------------+--------------+
                       |
                       v
        +--------------+--------------+
        |     pybind11 bindings       |
        +--------------+--------------+
                       |
                       v
        +--------------+--------------+
        |     C++ HNSW Engine         |
        | insert/search/save/load     |
        +--------------+--------------+
                       |
                       v
        +--------------+--------------+
        |     Local Persistence       |
        |   binary index format       |
        +-----------------------------+
```

## Installation (dev)
1. Build the C++ engine and pybind11 bindings (existing build system).
2. Create a virtual environment and install Python dependencies:
   - `numpy`
   - `h5py` (optional for HDF5 datasets)
   - `sentence-transformers` (for semantic search demo)
   - `matplotlib` (for visualization)

## Quick Start (Python)
```python
import microvectordb

db = microvectordb.VectorDB(dim=128)
db.insert([0.1] * 128)
neighbors = db.search([0.2] * 128, k=5)
db.save("index.bin")
```

## Backend + UI Demo
1. Install backend dependencies:
```bash
pip install -r backend/requirements.txt
```
2. Start the backend on port `8000` from either location:
```bash
uvicorn backend.main:app --reload
```
Or, from the `backend/` directory:
```bash
uvicorn main:app --reload --port 8000
```
3. Start the React UI:
```bash
cd ui
npm install
npm run dev
```
4. Open `http://localhost:5173`. The UI calls the backend on `http://localhost:8000` by default.
5. Optional: set `VITE_API_BASE` if your backend runs elsewhere:
```bash
cp ui/.env.example ui/.env
```
6. Click **Load Sample Dataset**, wait for embeddings to finish, then run a search query.

If the backend is not running, the UI now shows the exact backend URL it tried to reach.

**Example API response**
```json
{
  "results": [
    {"id": 42, "distance": 0.12, "text": "..."},
    {"id": 13, "distance": 0.15, "text": "..."}
  ]
}
```

## CLI Quick Start
```bash
python cli/vectordb_cli.py build datasets/sample.npy --index index.bin
python cli/vectordb_cli.py search "0.1,0.2,0.3" --index index.bin -k 5
python cli/vectordb_cli.py stats --index index.bin
```

## Benchmarks
Use SIFT1M-style datasets:
```bash
python benchmarks/bench_hnsw.py --dataset-dir datasets/sift1m --k 10
```

Compare against Faiss on the same dataset:
```bash
pip install faiss-cpu
python benchmarks/bench_faiss.py --dataset-dir datasets/sift1m --k 10 --index-type flat
python benchmarks/bench_faiss.py --dataset-dir datasets/sift1m --k 10 --index-type ivf_flat --nlist 1024 --nprobe 16
```

Example output:
```
| Metric | Value |
| --- | --- |
| Vectors | 1000000 |
| Dimension | 128 |
| Build time (s) | 145.231 |
| Avg latency (ms) | 1.245 |
| QPS | 803.21 |
| Recall@10 | 0.94 |
```

## How HNSW Works (High-Level)
HNSW builds a multi-layer navigable small-world graph. Insertions start at a
top layer and greedily descend to layer 0, connecting new nodes to a diverse
set of neighbors. Queries follow the same greedy descent and then perform
efSearch on layer 0 to collect candidate neighbors for final ranking.

For more details, see `docs/architecture.md`.
