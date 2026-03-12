#pragma once

#include <vector>

namespace distance
{
    // Simple L2 (Euclidean) distance between two equal-length vectors.
    float euclidean(const std::vector<float> &a, const std::vector<float> &b);
}
