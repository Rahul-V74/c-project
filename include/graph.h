#pragma once

#include <cstddef>
#include <vector>

// Simple graph that stores points in-memory and can
// return the indices of the k nearest neighbors.
class NSWGraph
{
public:
    explicit NSWGraph(std::size_t dimension);

    // Add one point (must match the configured dimension).
    void insert(const std::vector<float> &point);

    // Return indices of the k nearest neighbors of query.
    std::vector<int> search(const std::vector<float> &query, std::size_t k) const;

private:
    std::size_t dim_{0};
    std::vector<std::vector<float>> points_;
};

