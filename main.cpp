#include "include/graph.h"
#include <iostream>
#include <vector>

int main()
{
    NSWGraph graph(2);

    graph.insert({1.0f, 2.0f});
    graph.insert({2.0f, 3.0f});
    graph.insert({5.0f, 4.0f});
    graph.insert({8.0f, 7.0f});
    graph.insert({1.5f, 2.5f});

    std::vector<float> query = {2.1f, 3.0f};

    auto result = graph.search(query, 2);

    std::cout << "Nearest neighbors:\n";

    for (int id : result)
    {
        std::cout << "Node " << id << std::endl;
    }
}