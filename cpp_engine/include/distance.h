#pragma once

#include <vector>

namespace distance
{
    // Distance metric selection for extensible comparisons.
    enum class Metric
    {
        L2,
        Cosine
    };

    // Simple L2 (Euclidean) distance between two equal-length vectors.
    float euclidean(const std::vector<float> &a, const std::vector<float> &b);

    // Cosine distance = 1 - cosine similarity.
    float cosine_distance(const std::vector<float> &a, const std::vector<float> &b);

    // Compute distance with the selected metric.
    float compute(const std::vector<float> &a, const std::vector<float> &b, Metric metric);
}
