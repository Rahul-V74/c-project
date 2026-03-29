#include "../include/storage.h"

#include <cstdint>
#include <stdexcept>

namespace storage
{
    void write_float_vector(std::ostream &out, const std::vector<float> &vec)
    {
        std::uint64_t size = static_cast<std::uint64_t>(vec.size());
        write_pod(out, size);
        if (!vec.empty())
        {
            out.write(reinterpret_cast<const char *>(vec.data()),
                      static_cast<std::streamsize>(sizeof(float) * vec.size()));
        }
    }

    void read_float_vector(std::istream &in, std::vector<float> &vec)
    {
        std::uint64_t size = 0;
        read_pod(in, size);
        vec.resize(static_cast<std::size_t>(size));
        if (size > 0)
        {
            in.read(reinterpret_cast<char *>(vec.data()),
                    static_cast<std::streamsize>(sizeof(float) * vec.size()));
        }
    }

    void write_int_vector(std::ostream &out, const std::vector<int> &vec)
    {
        std::uint64_t size = static_cast<std::uint64_t>(vec.size());
        write_pod(out, size);
        if (!vec.empty())
        {
            out.write(reinterpret_cast<const char *>(vec.data()),
                      static_cast<std::streamsize>(sizeof(int) * vec.size()));
        }
    }

    void read_int_vector(std::istream &in, std::vector<int> &vec)
    {
        std::uint64_t size = 0;
        read_pod(in, size);
        vec.resize(static_cast<std::size_t>(size));
        if (size > 0)
        {
            in.read(reinterpret_cast<char *>(vec.data()),
                    static_cast<std::streamsize>(sizeof(int) * vec.size()));
        }
    }

    void write_string(std::ostream &out, const std::string &value)
    {
        std::uint64_t size = static_cast<std::uint64_t>(value.size());
        write_pod(out, size);
        if (size > 0)
        {
            out.write(value.data(), static_cast<std::streamsize>(size));
        }
    }

    void read_string(std::istream &in, std::string &value)
    {
        std::uint64_t size = 0;
        read_pod(in, size);
        value.resize(static_cast<std::size_t>(size));
        if (size > 0)
        {
            in.read(&value[0], static_cast<std::streamsize>(size));
        }
    }
}
