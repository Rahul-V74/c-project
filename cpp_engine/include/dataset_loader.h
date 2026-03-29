#pragma once

#include <cstddef>
#include <string>
#include <vector>

// Simple dataset loader utilities for text-based embedding files.
namespace dataset_loader
{
    // Each line contains whitespace-separated floats. Empty lines are skipped.
    // If expected_dim > 0, each vector must match that dimension.
    std::vector<std::vector<float>> load_text_vectors(const std::string &file_path,
                                                      std::size_t expected_dim = 0);

    // Each line contains whitespace-separated integer ids (ground truth).
    std::vector<std::vector<int>> load_text_int_lists(const std::string &file_path);
}
