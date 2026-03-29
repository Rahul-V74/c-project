#pragma once

#include <cstdint>
#include <istream>
#include <ostream>
#include <string>
#include <vector>

// Binary serialization helpers for HNSW persistence.
// These helpers are intentionally small and reusable across modules.
namespace storage
{
    // Write/read plain-old-data (POD) types in binary form.
    template <typename T>
    void write_pod(std::ostream &out, const T &value)
    {
        out.write(reinterpret_cast<const char *>(&value), sizeof(T));
    }

    template <typename T>
    void read_pod(std::istream &in, T &value)
    {
        in.read(reinterpret_cast<char *>(&value), sizeof(T));
    }

    void write_float_vector(std::ostream &out, const std::vector<float> &vec);
    void read_float_vector(std::istream &in, std::vector<float> &vec);

    void write_int_vector(std::ostream &out, const std::vector<int> &vec);
    void read_int_vector(std::istream &in, std::vector<int> &vec);

    void write_string(std::ostream &out, const std::string &value);
    void read_string(std::istream &in, std::string &value);
}
