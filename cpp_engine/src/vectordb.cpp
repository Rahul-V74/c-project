#include "../include/vectordb.h"

#include <stdexcept>

VectorDB::VectorDB(std::size_t dimension,
                   int M,
                   int ef_construction,
                   int ef_search,
                   distance::Metric metric)
{
    graph_ = std::make_unique<NSWGraph>(dimension, M, ef_construction, ef_search, metric);
}

void VectorDB::insert(const std::vector<float> &vec)
{
    if (!graph_)
    {
        throw std::runtime_error("VectorDB::insert: database not initialized");
    }
    graph_->insert(vec);
}

std::vector<int> VectorDB::search(const std::vector<float> &query, int k) const
{
    if (!graph_)
    {
        throw std::runtime_error("VectorDB::search: database not initialized");
    }
    if (k <= 0)
    {
        return {};
    }
    return graph_->search(query, static_cast<std::size_t>(k));
}

void VectorDB::save(const std::string &path) const
{
    if (!graph_)
    {
        throw std::runtime_error("VectorDB::save: database not initialized");
    }
    graph_->save_index(path);
}

void VectorDB::load(const std::string &path)
{
    if (!graph_)
    {
        graph_ = std::make_unique<NSWGraph>(1);
    }
    graph_->load_index(path);
}

std::size_t VectorDB::size() const
{
    if (!graph_)
    {
        return 0;
    }
    return graph_->size();
}

std::size_t VectorDB::dimension() const
{
    if (!graph_)
    {
        return 0;
    }
    return graph_->dimension();
}

int VectorDB::max_level() const
{
    if (!graph_)
    {
        return -1;
    }
    return graph_->max_level();
}

int VectorDB::ef_search() const
{
    if (!graph_)
    {
        return 0;
    }
    return graph_->ef_search();
}

void VectorDB::set_ef_search(int ef_search)
{
    if (!graph_)
    {
        throw std::runtime_error("VectorDB::set_ef_search: database not initialized");
    }
    graph_->set_ef_search(ef_search);
}

int VectorDB::M() const
{
    if (!graph_)
    {
        return 0;
    }
    return graph_->M();
}

int VectorDB::M0() const
{
    if (!graph_)
    {
        return 0;
    }
    return graph_->M0();
}

int VectorDB::ef_construction() const
{
    if (!graph_)
    {
        return 0;
    }
    return graph_->ef_construction();
}

distance::Metric VectorDB::metric() const
{
    if (!graph_)
    {
        return distance::Metric::L2;
    }
    return graph_->metric();
}
