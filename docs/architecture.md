# Architecture Notes

## Components
- **C++ Engine (`cpp_engine/`)**: HNSW graph implementation and persistence.
- **Bindings (`python_bindings/`)**: pybind11 exposes `VectorDB` to Python.
- **SDK Utilities**: dataset loader, benchmark helpers, visualization.
- **CLI (`cli/`)**: ergonomic access for index build/search/stats.

## Data Flow
1. **Insert**
   - Python SDK calls `VectorDB.insert`
   - pybind11 forwards to C++ HNSW insertion
   - Node vectors + edges stored in memory

2. **Search**
   - Query vector descends from top layer (greedy)
   - Layer 0 search with efSearch collects candidates
   - Final top-k returned to Python

3. **Persistence**
   - Binary format serializes vectors + neighbor lists
   - Load rebuilds in-memory graph efficiently

## Persistence Format Summary
- Header: magic + version
- Global params: dimensions, HNSW params, entry point, max level, metric
- Nodes: `[id][vector][levels][neighbors...]`

This format supports fast sequential I/O and easy integrity checks.
