#pragma once

#include <vector>

// One element stored in the HNSW index.
// Each node keeps its vector and neighbor lists per layer.
// Vectors are stored as contiguous float arrays in-memory and serialized
// as length-prefixed float buffers on disk.
struct HnswNode
{
    int id{};
    std::vector<float> vec;
    std::vector<std::vector<int>> neighbors_by_level;
};
