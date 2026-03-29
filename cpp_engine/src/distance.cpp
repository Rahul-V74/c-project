#include "../include/distance.h"

#include <cmath>
#include <stdexcept>

namespace distance
{
    float euclidean(const std::vector<float> &a, const std::vector<float> &b)
    {
        if (a.size() != b.size())
        {
            throw std::invalid_argument("distance::euclidean: vectors must have same dimension");
        }

        float sum = 0.0f;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            float diff = a[i] - b[i];
            sum += diff * diff;
        }

        return std::sqrt(sum);
    }

    float cosine_distance(const std::vector<float> &a, const std::vector<float> &b)
    {
        if (a.size() != b.size())
        {
            throw std::invalid_argument("distance::cosine_distance: vectors must have same dimension");
        }

        float dot = 0.0f;
        float norm_a = 0.0f;
        float norm_b = 0.0f;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            dot += a[i] * b[i];
            norm_a += a[i] * a[i];
            norm_b += b[i] * b[i];
        }

        if (norm_a == 0.0f || norm_b == 0.0f)
        {
            throw std::invalid_argument("distance::cosine_distance: zero-norm vector");
        }

        float denom = std::sqrt(norm_a) * std::sqrt(norm_b);
        float cosine_sim = dot / denom;
        return 1.0f - cosine_sim;
    }

    float compute(const std::vector<float> &a, const std::vector<float> &b, Metric metric)
    {
        switch (metric)
        {
        case Metric::L2:
            return euclidean(a, b);
        case Metric::Cosine:
            return cosine_distance(a, b);
        default:
            return euclidean(a, b);
        }
    }
}
