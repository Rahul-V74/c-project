#include "../include/dataset_loader.h"

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace dataset_loader
{
    std::vector<std::vector<float>> load_text_vectors(const std::string &file_path,
                                                      std::size_t expected_dim)
    {
        std::ifstream in(file_path);
        if (!in)
        {
            throw std::runtime_error("load_text_vectors: failed to open file");
        }

        std::vector<std::vector<float>> result;
        std::string line;
        std::size_t dim = expected_dim;

        while (std::getline(in, line))
        {
            bool has_non_space = false;
            for (char ch : line)
            {
                if (!std::isspace(static_cast<unsigned char>(ch)))
                {
                    has_non_space = true;
                    break;
                }
            }
            if (!has_non_space)
            {
                continue;
            }

            std::istringstream iss(line);
            std::vector<float> vec;
            float value = 0.0f;
            while (iss >> value)
            {
                vec.push_back(value);
            }

            if (vec.empty())
            {
                continue;
            }

            if (dim == 0)
            {
                dim = vec.size();
            }
            else if (vec.size() != dim)
            {
                throw std::runtime_error("load_text_vectors: inconsistent vector dimension");
            }

            result.push_back(std::move(vec));
        }

        return result;
    }

    std::vector<std::vector<int>> load_text_int_lists(const std::string &file_path)
    {
        std::ifstream in(file_path);
        if (!in)
        {
            throw std::runtime_error("load_text_int_lists: failed to open file");
        }

        std::vector<std::vector<int>> result;
        std::string line;

        while (std::getline(in, line))
        {
            bool has_non_space = false;
            for (char ch : line)
            {
                if (!std::isspace(static_cast<unsigned char>(ch)))
                {
                    has_non_space = true;
                    break;
                }
            }
            if (!has_non_space)
            {
                continue;
            }

            std::istringstream iss(line);
            std::vector<int> ids;
            int value = 0;
            while (iss >> value)
            {
                ids.push_back(value);
            }

            if (!ids.empty())
            {
                result.push_back(std::move(ids));
            }
        }

        return result;
    }
}
