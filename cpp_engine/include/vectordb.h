#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "distance.h"
#include "graph.h"

// Lightweight embedded vector database built on HNSW.
class VectorDB
{
public:
    // Create an empty DB with known dimensionality and HNSW parameters.
    VectorDB(std::size_t dimension,
             int M = 16,
             int ef_construction = 200,
             int ef_search = 50,
             distance::Metric metric = distance::Metric::L2);

    // Insert a single vector.
    void insert(const std::vector<float> &vec);

    // Search for k nearest neighbors.
    std::vector<int> search(const std::vector<float> &query, int k) const;

    // Persist / restore the index.
    void save(const std::string &path) const;
    void load(const std::string &path);

    // Stats for CLI/monitoring.
    std::size_t size() const;
    std::size_t dimension() const;
    int max_level() const;
    int ef_search() const;
    void set_ef_search(int ef_search);
    int M() const;
    int M0() const;
    int ef_construction() const;
    distance::Metric metric() const;

private:
    std::unique_ptr<NSWGraph> graph_;
};
