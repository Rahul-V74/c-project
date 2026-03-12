#include "../include/graph.h"
#include "../include/distance.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

NSWGraph::NSWGraph(std::size_t dimension)
    : dim_(dimension)
{
    if (dim_ == 0)
    {
        throw std::invalid_argument("NSWGraph dimension must be positive");
    }
}

void NSWGraph::insert(const std::vector<float> &point)
{
    if (point.size() != dim_)
    {
        throw std::invalid_argument("Inserted point has incorrect dimension");
    }
    points_.push_back(point);
}

std::vector<int> NSWGraph::search(const std::vector<float> &query, std::size_t k) const
{
    if (query.size() != dim_)
    {
        throw std::invalid_argument("Query point has incorrect dimension");
    }

    if (points_.empty() || k == 0)
    {
        return {};
    }

    if (k > points_.size())
    {
        k = points_.size();
    }

    std::vector<std::pair<float, int>> distances;
    distances.reserve(points_.size());

    for (std::size_t i = 0; i < points_.size(); ++i)
    {
        float d = distance::euclidean(query, points_[i]);
        distances.emplace_back(d, static_cast<int>(i));
    }

    std::nth_element(
        distances.begin(),
        distances.begin() + static_cast<std::ptrdiff_t>(k),
        distances.end(),
        [](const auto &a, const auto &b)
        {
            return a.first < b.first;
        });

    distances.resize(k);

    std::vector<int> result;
    result.reserve(k);
    for (const auto &entry : distances)
    {
        result.push_back(entry.second);
    }

    return result;
}

