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
}

