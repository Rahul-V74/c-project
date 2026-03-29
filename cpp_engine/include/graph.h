#pragma once

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "distance.h"
#include "node.h"

// Hierarchical NSW index (HNSW) for approximate K-NN search.
// Public interface stays minimal: construct, insert, search.
class NSWGraph
{
public:
    // Simple constructor with reasonable defaults from the paper.
    explicit NSWGraph(std::size_t dimension,
                      distance::Metric metric = distance::Metric::L2);

    // Advanced constructor to tweak HNSW parameters.
    NSWGraph(std::size_t dimension,
             int M,
             int ef_construction,
             int ef_search,
             distance::Metric metric = distance::Metric::L2);

    // Add one point (must match the configured dimension).
    void insert(const std::vector<float> &point);

    // Return indices of the k nearest neighbors of query.
    std::vector<int> search(const std::vector<float> &query, std::size_t k) const;

    // Persist / restore index in a compact binary format.
    void save_index(const std::string &file_path) const;
    void load_index(const std::string &file_path);

    // Lightweight stats for CLI.
    std::size_t size() const { return nodes_.size(); }
    std::size_t dimension() const { return dim_; }
    int max_level() const { return max_level_; }
    int entry_point() const { return entry_point_; }
    int M() const { return M_; }
    int M0() const { return M0_; }
    int ef_construction() const { return ef_construction_; }
    int ef_search() const { return ef_search_; }
    distance::Metric metric() const { return metric_; }

    void set_ef_search(int ef_search);

private:
    std::size_t dim_{0};

    // HNSW parameters
    int M_{16};               // max neighbors per layer (except layer 0)
    int M0_{32};              // max neighbors at layer 0
    int ef_construction_{200};
    int ef_search_{50};
    float mL_{0.0f};          // level distribution factor, ~1 / log(M)
    distance::Metric metric_{distance::Metric::L2};

    // Graph storage
    std::vector<HnswNode> nodes_;
    int entry_point_{-1};
    int max_level_{-1};

    // Random generator (used for level sampling, etc.)
    mutable std::mt19937 rng_;

    // Internal helpers
    int sample_level() const;

    // Ensure that node has neighbor storage up to (and including) a given level.
    void ensure_level_exists(int node_id, int level);

    std::vector<int> search_layer(const std::vector<float> &query,
                                  int enter_point,
                                  int ef,
                                  int level) const;

    // Simple "top-M by distance" selection (Algorithm 3 style).
    std::vector<int> select_neighbors_simple(const std::vector<int> &candidates,
                                             const std::vector<float> &query,
                                             int M) const;

    // Diversity-based neighbor selection heuristic (Algorithm 4 style).
    std::vector<int> select_neighbors_heuristic(const std::vector<int> &candidates,
                                                const std::vector<float> &query,
                                                int M) const;

    // Shrink a node's neighbor list at a given level using the heuristic.
    void prune_neighbors(int node_id, int level, int max_M);
};
