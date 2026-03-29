#include "../include/graph.h"
#include "../include/distance.h"
#include "../include/storage.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace
{
    struct HeapItem
    {
        float dist;
        int id;
    };

    struct MinHeapCmp
    {
        bool operator()(const HeapItem &a, const HeapItem &b) const
        {
            return a.dist > b.dist; // min-heap by distance
        }
    };

    struct MaxHeapCmp
    {
        bool operator()(const HeapItem &a, const HeapItem &b) const
        {
            return a.dist < b.dist; // max-heap by distance
        }
    };
}

NSWGraph::NSWGraph(std::size_t dimension, distance::Metric metric)
    : NSWGraph(dimension, 16, 200, 50, metric)
{
}

NSWGraph::NSWGraph(std::size_t dimension,
                   int M,
                   int ef_construction,
                   int ef_search,
                   distance::Metric metric)
    : dim_(dimension),
      M_(M),
      M0_(2 * M),
      ef_construction_(ef_construction),
      ef_search_(ef_search),
      metric_(metric),
      rng_(std::random_device{}())
{
    if (dim_ == 0)
    {
        throw std::invalid_argument("NSWGraph dimension must be positive");
    }
    if (M_ <= 0)
    {
        throw std::invalid_argument("NSWGraph: M must be positive");
    }
    if (ef_construction_ <= 0 || ef_search_ <= 0)
    {
        throw std::invalid_argument("NSWGraph: ef parameters must be positive");
    }

    // Recommended in the paper: mL ≈ 1 / log(M)
    mL_ = 1.0f / std::log(static_cast<float>(M_));
}

void NSWGraph::set_ef_search(int ef_search)
{
    if (ef_search <= 0)
    {
        throw std::invalid_argument("NSWGraph: ef_search must be positive");
    }
    ef_search_ = ef_search;
}

int NSWGraph::sample_level() const
{
    // Sample level using exponential distribution:
    // l = floor(-ln(u) * mL), u ~ U(0,1).
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float u = dist(rng_);
    int level = static_cast<int>(-std::log(u) * mL_);
    return level < 0 ? 0 : level;
}

void NSWGraph::ensure_level_exists(int node_id, int level)
{
    auto &by_level = nodes_[node_id].neighbors_by_level;
    if (static_cast<int>(by_level.size()) <= level)
    {
        by_level.resize(static_cast<std::size_t>(level + 1));
    }
}

void NSWGraph::insert(const std::vector<float> &point)
{
    if (point.size() != dim_)
    {
        throw std::invalid_argument("Inserted point has incorrect dimension");
    }

    const int new_id = static_cast<int>(nodes_.size());
    const int node_level = sample_level();

    HnswNode node;
    node.id = new_id;
    node.vec = point;
    node.neighbors_by_level.resize(static_cast<std::size_t>(node_level + 1));

    if (nodes_.empty())
    {
        nodes_.push_back(std::move(node));
        entry_point_ = new_id;
        max_level_ = node_level;
        return;
    }

    int current_ep = entry_point_;
    int current_max_level = max_level_;

    // Phase 1: from top layer down to node_level + 1 with greedy search (ef = 1).
    // This corresponds to the "zoom-out" / coarse search over upper layers.
    for (int level = current_max_level; level > node_level; --level)
    {
        auto ep_list = search_layer(point, current_ep, 1, level);
        if (!ep_list.empty())
        {
            current_ep = ep_list.front();
        }
    }

    // Insert node now so we can connect to it in all relevant layers.
    nodes_.push_back(std::move(node));

    // Phase 2: from min(current_max_level, node_level) down to 0.
    // At each layer we:
    //  - run a search with efConstruction to collect candidate neighbors,
    //  - select up to M/M0 neighbors using the diversity-based heuristic,
    //  - connect the new node and prune neighbors if their lists overflow.
    const int max_common_level = std::min(current_max_level, node_level);

    for (int level = max_common_level; level >= 0; --level)
    {
        auto candidates = search_layer(point, current_ep, ef_construction_, level);

        const int max_M = (level == 0) ? M0_ : M_;
        auto neighbors = select_neighbors_heuristic(candidates, point, max_M);

        // Add bidirectional connections on this layer.
        for (int nb_id : neighbors)
        {
            ensure_level_exists(nb_id, level);
            ensure_level_exists(new_id, level);

            auto &nb_list = nodes_[nb_id].neighbors_by_level[static_cast<std::size_t>(level)];
            nb_list.push_back(new_id);
            prune_neighbors(nb_id, level, max_M);

            nodes_[new_id].neighbors_by_level[static_cast<std::size_t>(level)].push_back(nb_id);
        }

        // Update entry point for next layer search:
        // choose the closest neighbor to the inserted point among the selected ones.
        if (!neighbors.empty())
        {
            // pick closest neighbor as new entry point
            int best = neighbors.front();
            float best_dist = distance::compute(nodes_[best].vec, point, metric_);
            for (int id : neighbors)
            {
                float d = distance::compute(nodes_[id].vec, point, metric_);
                if (d < best_dist)
                {
                    best_dist = d;
                    best = id;
                }
            }
            current_ep = best;
        }
    }

    if (node_level > current_max_level)
    {
        entry_point_ = new_id;
        max_level_ = node_level;
    }
}

std::vector<int> NSWGraph::search_layer(const std::vector<float> &query,
                                        int enter_point,
                                        int ef,
                                        int level) const
{
    std::priority_queue<HeapItem, std::vector<HeapItem>, MinHeapCmp> candidates;
    std::priority_queue<HeapItem, std::vector<HeapItem>, MaxHeapCmp> bests;

    std::unordered_set<int> visited;
    visited.insert(enter_point);

    float dist_ep = distance::compute(query, nodes_[enter_point].vec, metric_);
    candidates.push({dist_ep, enter_point});
    bests.push({dist_ep, enter_point});

    while (!candidates.empty())
    {
        HeapItem current = candidates.top();
        candidates.pop();

        HeapItem worst_best = bests.top();

        // Early termination: no candidate can improve the current ef-best set.
        if (current.dist > worst_best.dist && static_cast<int>(bests.size()) >= ef)
        {
            break;
        }

        const auto &neigh =
            nodes_[current.id].neighbors_by_level[static_cast<std::size_t>(level)];

        for (int nb_id : neigh)
        {
            if (visited.insert(nb_id).second)
            {
                float d = distance::compute(query, nodes_[nb_id].vec, metric_);

                // Accept this neighbor into the candidate/best sets
                // if it improves the current ef-best frontier.
                if (static_cast<int>(bests.size()) < ef || d < bests.top().dist)
                {
                    candidates.push({d, nb_id});
                    bests.push({d, nb_id});

                    if (static_cast<int>(bests.size()) > ef)
                    {
                        bests.pop();
                    }
                }
            }
        }
    }

    std::vector<int> result;
    result.reserve(bests.size());
    while (!bests.empty())
    {
        result.push_back(bests.top().id);
        bests.pop();
    }

    return result;
}

// Simple "top-M by distance to query" selection (Algorithm 3).
std::vector<int> NSWGraph::select_neighbors_simple(const std::vector<int> &candidates,
                                                   const std::vector<float> &query,
                                                   int M) const
{
    if (candidates.empty())
    {
        return {};
    }

    std::vector<std::pair<float, int>> dist_ids;
    dist_ids.reserve(candidates.size());

    for (int id : candidates)
    {
        float d = distance::compute(query, nodes_[id].vec, metric_);
        dist_ids.emplace_back(d, id);
    }

    if (static_cast<int>(dist_ids.size()) > M)
    {
        std::nth_element(
            dist_ids.begin(),
            dist_ids.begin() + static_cast<std::ptrdiff_t>(M),
            dist_ids.end(),
            [](const auto &a, const auto &b)
            {
                return a.first < b.first;
            });
        dist_ids.resize(static_cast<std::size_t>(M));
    }

    std::vector<int> result;
    result.reserve(dist_ids.size());
    for (const auto &p : dist_ids)
    {
        result.push_back(p.second);
    }

    return result;
}

// Heuristic neighbor selection (Algorithm 4 simplified):
// candidates are considered in order of increasing distance to the query.
// A candidate is accepted only if it is closer to the query than to any
// already selected neighbor, which promotes angular / directional diversity.
std::vector<int> NSWGraph::select_neighbors_heuristic(const std::vector<int> &candidates,
                                                      const std::vector<float> &query,
                                                      int M) const
{
    if (candidates.empty())
    {
        return {};
    }

    // Precompute distances to the query and sort.
    std::vector<std::pair<float, int>> ordered;
    ordered.reserve(candidates.size());
    for (int id : candidates)
    {
        float d = distance::compute(query, nodes_[id].vec, metric_);
        ordered.emplace_back(d, id);
    }

    std::sort(ordered.begin(), ordered.end(),
              [](const auto &a, const auto &b)
              {
                  return a.first < b.first;
              });

    std::vector<int> result;
    result.reserve(std::min<int>(M, static_cast<int>(ordered.size())));

    for (const auto &cand : ordered)
    {
        const int cand_id = cand.second;
        const float dist_q_cand = cand.first;

        bool good = true;
        for (int r_id : result)
        {
            float dist_cand_r = distance::compute(nodes_[cand_id].vec, nodes_[r_id].vec, metric_);
            if (dist_cand_r < dist_q_cand)
            {
                // Candidate is "behind" an already selected neighbor and thus redundant.
                good = false;
                break;
            }
        }

        if (good)
        {
            result.push_back(cand_id);
            if (static_cast<int>(result.size()) >= M)
            {
                break;
            }
        }
    }

    // Fallback: if heuristic filtered too aggressively, fill with nearest neighbors.
    if (result.empty())
    {
        return select_neighbors_simple(candidates, query, M);
    }

    return result;
}

void NSWGraph::prune_neighbors(int node_id, int level, int max_M)
{
    auto &by_level = nodes_[node_id].neighbors_by_level;
    if (static_cast<int>(by_level.size()) <= level)
    {
        return;
    }

    auto &neigh = by_level[static_cast<std::size_t>(level)];
    if (static_cast<int>(neigh.size()) <= max_M)
    {
        return;
    }

    // Apply heuristic pruning using the node's own vector as the "query".
    std::vector<int> candidates = neigh;
    neigh = select_neighbors_heuristic(candidates, nodes_[node_id].vec, max_M);
}

std::vector<int> NSWGraph::search(const std::vector<float> &query, std::size_t k) const
{
    if (query.size() != dim_)
    {
        throw std::invalid_argument("Query point has incorrect dimension");
    }
    if (nodes_.empty() || k == 0)
    {
        return {};
    }

    int current_ep = entry_point_;

    // Phase 1: from top layer down to layer 1 with greedy search (ef = 1)
    for (int level = max_level_; level > 0; --level)
    {
        auto ep_list = search_layer(query, current_ep, 1, level);
        if (!ep_list.empty())
        {
            current_ep = ep_list.front();
        }
    }

    // Phase 2: search on layer 0 with ef_search_
    auto candidates = search_layer(query, current_ep, ef_search_, 0);

    // Take k nearest from candidates
    std::vector<std::pair<float, int>> dist_ids;
    dist_ids.reserve(candidates.size());
    for (int id : candidates)
    {
        float d = distance::compute(query, nodes_[id].vec, metric_);
        dist_ids.emplace_back(d, id);
    }

    if (k < dist_ids.size())
    {
        std::nth_element(
            dist_ids.begin(),
            dist_ids.begin() + static_cast<std::ptrdiff_t>(k),
            dist_ids.end(),
            [](const auto &a, const auto &b)
            {
                return a.first < b.first;
            });
        dist_ids.resize(k);
    }

    std::vector<int> result;
    result.reserve(dist_ids.size());
    for (const auto &p : dist_ids)
    {
        result.push_back(p.second);
    }
    return result;
}

void NSWGraph::save_index(const std::string &file_path) const
{
    std::ofstream out(file_path, std::ios::binary);
    if (!out)
    {
        throw std::runtime_error("save_index: failed to open file for writing");
    }

    // File header for compatibility checks.
    const char magic[8] = {'H', 'N', 'S', 'W', 'D', 'B', '1', '\0'};
    out.write(magic, sizeof(magic));

    std::uint32_t version = 1;
    storage::write_pod(out, version);

    std::uint64_t dim = static_cast<std::uint64_t>(dim_);
    std::uint64_t node_count = static_cast<std::uint64_t>(nodes_.size());

    storage::write_pod(out, dim);
    storage::write_pod(out, M_);
    storage::write_pod(out, M0_);
    storage::write_pod(out, ef_construction_);
    storage::write_pod(out, ef_search_);
    storage::write_pod(out, entry_point_);
    storage::write_pod(out, max_level_);

    std::uint32_t metric = static_cast<std::uint32_t>(metric_);
    storage::write_pod(out, metric);

    storage::write_pod(out, node_count);

    // Persistence layout:
    // - Header (magic + version)
    // - Global params (dim, M/M0, ef params, entry point, max level, metric)
    // - Nodes in id order:
    //     [node_id][vector<float>][level_count][neighbors_per_level...]
    // Each neighbor list is stored as a length-prefixed int array.
    //
    // This format keeps vectors and graph connectivity tightly packed,
    // enabling fast mmap-style reads in the future if desired.
    for (const auto &node : nodes_)
    {
        storage::write_pod(out, node.id);
        storage::write_float_vector(out, node.vec);

        std::uint32_t levels = static_cast<std::uint32_t>(node.neighbors_by_level.size());
        storage::write_pod(out, levels);
        for (const auto &neigh : node.neighbors_by_level)
        {
            storage::write_int_vector(out, neigh);
        }
    }
}

void NSWGraph::load_index(const std::string &file_path)
{
    std::ifstream in(file_path, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("load_index: failed to open file for reading");
    }

    char magic[8]{};
    in.read(magic, sizeof(magic));
    const char expected[8] = {'H', 'N', 'S', 'W', 'D', 'B', '1', '\0'};
    if (std::memcmp(magic, expected, sizeof(magic)) != 0)
    {
        throw std::runtime_error("load_index: invalid file header");
    }

    std::uint32_t version = 0;
    storage::read_pod(in, version);
    if (version != 1)
    {
        throw std::runtime_error("load_index: unsupported version");
    }

    std::uint64_t dim = 0;
    std::uint64_t node_count = 0;

    storage::read_pod(in, dim);
    storage::read_pod(in, M_);
    storage::read_pod(in, M0_);
    storage::read_pod(in, ef_construction_);
    storage::read_pod(in, ef_search_);
    storage::read_pod(in, entry_point_);
    storage::read_pod(in, max_level_);

    std::uint32_t metric = 0;
    storage::read_pod(in, metric);
    metric_ = static_cast<distance::Metric>(metric);

    storage::read_pod(in, node_count);

    dim_ = static_cast<std::size_t>(dim);
    if (dim_ == 0)
    {
        throw std::runtime_error("load_index: invalid dimension");
    }

    mL_ = 1.0f / std::log(static_cast<float>(M_));

    nodes_.clear();
    nodes_.resize(static_cast<std::size_t>(node_count));

    for (std::uint64_t i = 0; i < node_count; ++i)
    {
        HnswNode node;
        storage::read_pod(in, node.id);
        storage::read_float_vector(in, node.vec);

        std::uint32_t levels = 0;
        storage::read_pod(in, levels);
        node.neighbors_by_level.resize(static_cast<std::size_t>(levels));
        for (std::uint32_t level = 0; level < levels; ++level)
        {
            storage::read_int_vector(in, node.neighbors_by_level[level]);
        }

        if (node.id < 0 || static_cast<std::size_t>(node.id) != i)
        {
            throw std::runtime_error("load_index: node id mismatch");
        }

        nodes_[static_cast<std::size_t>(node.id)] = std::move(node);
    }
}
