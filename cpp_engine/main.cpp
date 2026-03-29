#include "include/dataset_loader.h"
#include "include/vectordb.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace
{
    void print_usage()
    {
        std::cout << "Vector Micro-DB CLI\n";
        std::cout << "Usage:\n";
        std::cout << "  build <dataset_file> [index_path] [--metric l2|cosine] [--M N] [--ef-construction N] [--ef-search N]\n";
        std::cout << "  search <query_file> <k> [index_path] [groundtruth_file] [--ef-search N]\n";
        std::cout << "  search-one <query_file> <k> [index_path] [--ef-search N]\n";
        std::cout << "  stats [index_path]\n";
    }

    double seconds_since(const std::chrono::steady_clock::time_point &start)
    {
        auto now = std::chrono::steady_clock::now();
        std::chrono::duration<double> elapsed = now - start;
        return elapsed.count();
    }

    double compute_recall_at_k(const std::vector<int> &result,
                               const std::vector<int> &truth,
                               int k)
    {
        if (k <= 0 || truth.empty() || result.empty())
        {
            return 0.0;
        }

        std::unordered_set<int> truth_set;
        int limit = std::min<int>(k, static_cast<int>(truth.size()));
        truth_set.reserve(static_cast<std::size_t>(limit));
        for (int i = 0; i < limit; ++i)
        {
            truth_set.insert(truth[static_cast<std::size_t>(i)]);
        }

        int hits = 0;
        int res_limit = std::min<int>(k, static_cast<int>(result.size()));
        for (int i = 0; i < res_limit; ++i)
        {
            if (truth_set.find(result[static_cast<std::size_t>(i)]) != truth_set.end())
            {
                ++hits;
            }
        }

        return static_cast<double>(hits) / static_cast<double>(k);
    }

    bool is_flag(const std::string &arg)
    {
        return arg.rfind("--", 0) == 0;
    }

    distance::Metric parse_metric(const std::string &name)
    {
        if (name == "cosine")
        {
            return distance::Metric::Cosine;
        }
        if (name == "l2")
        {
            return distance::Metric::L2;
        }
        throw std::runtime_error("metric must be 'l2' or 'cosine'");
    }

    struct BuildOptions
    {
        std::string metric{"l2"};
        int M{16};
        int ef_construction{200};
        int ef_search{50};
    };

    struct SearchOptions
    {
        int ef_search{-1};
    };

    void parse_build_flags(int argc, char **argv, int start_index, BuildOptions &options)
    {
        for (int i = start_index; i < argc; ++i)
        {
            std::string arg = argv[i];
            if (arg == "--metric" && i + 1 < argc)
            {
                options.metric = argv[++i];
            }
            else if (arg == "--M" && i + 1 < argc)
            {
                options.M = std::stoi(argv[++i]);
            }
            else if (arg == "--ef-construction" && i + 1 < argc)
            {
                options.ef_construction = std::stoi(argv[++i]);
            }
            else if (arg == "--ef-search" && i + 1 < argc)
            {
                options.ef_search = std::stoi(argv[++i]);
            }
            else
            {
                throw std::runtime_error("build: unknown option " + arg);
            }
        }
    }

    void parse_search_flags(int argc, char **argv, int start_index, SearchOptions &options)
    {
        for (int i = start_index; i < argc; ++i)
        {
            std::string arg = argv[i];
            if (arg == "--ef-search" && i + 1 < argc)
            {
                options.ef_search = std::stoi(argv[++i]);
            }
            else
            {
                throw std::runtime_error("search: unknown option " + arg);
            }
        }
    }
}

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        print_usage();
        return 1;
    }

    const std::string command = argv[1];

    try
    {
        if (command == "build")
        {
            if (argc < 3)
            {
                print_usage();
                return 1;
            }

            const std::string dataset_path = argv[2];
            std::string index_path = "index.bin";
            int arg_index = 3;
            if (arg_index < argc && !is_flag(argv[arg_index]))
            {
                index_path = argv[arg_index];
                ++arg_index;
            }

            BuildOptions options;
            if (arg_index < argc)
            {
                parse_build_flags(argc, argv, arg_index, options);
            }

            auto vectors = dataset_loader::load_text_vectors(dataset_path);
            if (vectors.empty())
            {
                throw std::runtime_error("build: dataset file is empty");
            }

            const std::size_t dim = vectors.front().size();
            VectorDB db(dim,
                        options.M,
                        options.ef_construction,
                        options.ef_search,
                        parse_metric(options.metric));

            auto start = std::chrono::steady_clock::now();
            for (const auto &vec : vectors)
            {
                db.insert(vec);
            }
            double build_time_sec = seconds_since(start);

            db.save(index_path);

            std::cout << "Built index with " << db.size() << " vectors\n";
            std::cout << "Dimension: " << db.dimension() << "\n";
            std::cout << "Metric: " << (options.metric == "cosine" ? "cosine" : "l2") << "\n";
            std::cout << "M: " << db.M() << "\n";
            std::cout << "efConstruction: " << db.ef_construction() << "\n";
            std::cout << "efSearch: " << db.ef_search() << "\n";
            std::cout << "Build time (s): " << build_time_sec << "\n";
            std::cout << "Saved to: " << index_path << "\n";
        }
        else if (command == "search")
        {
            if (argc < 4)
            {
                print_usage();
                return 1;
            }

            const std::string query_path = argv[2];
            int k = std::stoi(argv[3]);
            std::string index_path = "index.bin";
            std::string groundtruth_path;
            int arg_index = 4;

            if (arg_index < argc && !is_flag(argv[arg_index]))
            {
                index_path = argv[arg_index];
                ++arg_index;
            }

            if (arg_index < argc && !is_flag(argv[arg_index]))
            {
                groundtruth_path = argv[arg_index];
                ++arg_index;
            }

            SearchOptions options;
            if (arg_index < argc)
            {
                parse_search_flags(argc, argv, arg_index, options);
            }

            VectorDB db(1);
            db.load(index_path);
            if (options.ef_search > 0)
            {
                db.set_ef_search(options.ef_search);
            }

            auto queries = dataset_loader::load_text_vectors(query_path, db.dimension());
            if (queries.empty())
            {
                throw std::runtime_error("search: query file is empty");
            }

            std::vector<std::vector<int>> groundtruth;
            if (!groundtruth_path.empty())
            {
                groundtruth = dataset_loader::load_text_int_lists(groundtruth_path);
                if (!groundtruth.empty() && groundtruth.size() != queries.size())
                {
                    throw std::runtime_error("search: groundtruth size mismatch");
                }
            }

            auto start = std::chrono::steady_clock::now();
            std::vector<std::vector<int>> all_results;
            all_results.reserve(queries.size());

            for (const auto &q : queries)
            {
                all_results.push_back(db.search(q, k));
            }

            double total_time_sec = seconds_since(start);
            double avg_latency_ms = (total_time_sec / queries.size()) * 1000.0;
            double qps = queries.empty() ? 0.0 : static_cast<double>(queries.size()) / total_time_sec;

            std::cout << "Queries: " << queries.size() << "\n";
            std::cout << "Avg latency (ms): " << avg_latency_ms << "\n";
            std::cout << "QPS: " << qps << "\n";

            if (!groundtruth.empty())
            {
                double sum_recall = 0.0;
                for (std::size_t i = 0; i < queries.size(); ++i)
                {
                    sum_recall += compute_recall_at_k(all_results[i], groundtruth[i], k);
                }
                double recall_at_k = sum_recall / static_cast<double>(queries.size());
                std::cout << "Recall@" << k << ": " << recall_at_k << "\n";
            }
        }
        else if (command == "search-one")
        {
            if (argc < 4)
            {
                print_usage();
                return 1;
            }

            const std::string query_path = argv[2];
            int k = std::stoi(argv[3]);
            std::string index_path = "index.bin";
            int arg_index = 4;

            if (arg_index < argc && !is_flag(argv[arg_index]))
            {
                index_path = argv[arg_index];
                ++arg_index;
            }

            SearchOptions options;
            if (arg_index < argc)
            {
                parse_search_flags(argc, argv, arg_index, options);
            }

            VectorDB db(1);
            db.load(index_path);
            if (options.ef_search > 0)
            {
                db.set_ef_search(options.ef_search);
            }

            auto queries = dataset_loader::load_text_vectors(query_path, db.dimension());
            if (queries.size() != 1)
            {
                throw std::runtime_error("search-one: expected exactly one query vector");
            }

            auto result = db.search(queries.front(), k);
            for (std::size_t i = 0; i < result.size(); ++i)
            {
                if (i > 0)
                {
                    std::cout << " ";
                }
                std::cout << result[i];
            }
            std::cout << "\n";
        }
        else if (command == "stats")
        {
            const std::string index_path = (argc >= 3) ? argv[2] : "index.bin";
            if (!std::filesystem::exists(index_path))
            {
                throw std::runtime_error("stats: index file not found");
            }

            VectorDB db(1);
            db.load(index_path);

            std::cout << "Index: " << index_path << "\n";
            std::cout << "Vectors: " << db.size() << "\n";
            std::cout << "Dimension: " << db.dimension() << "\n";
            std::cout << "Max level: " << db.max_level() << "\n";
            std::cout << "efSearch: " << db.ef_search() << "\n";
            std::cout << "M: " << db.M() << "\n";
            std::cout << "efConstruction: " << db.ef_construction() << "\n";
            std::cout << "Metric: " << (db.metric() == distance::Metric::Cosine ? "cosine" : "l2") << "\n";
        }
        else
        {
            print_usage();
            return 1;
        }
    }
    catch (const std::exception &ex)
    {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
