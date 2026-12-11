#ifndef GPUSIM_CORRELATION_IO_H
#define GPUSIM_CORRELATION_IO_H

#include <climits>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <istream>
#include <limits>
#include <stdexcept>
#include <string>

namespace correlation_io {

constexpr char magic[] = "NORTAC01";
constexpr std::size_t magicSize = sizeof(magic) - 1;
constexpr std::size_t headerSize = magicSize + sizeof(std::uint32_t);
constexpr std::size_t chunkValues = 65536;

inline void requireBinaryPlatform() {
    static_assert(CHAR_BIT == 8 && sizeof(double) == 8 &&
                  std::numeric_limits<double>::is_iec559,
                  "Binary correlation files require IEEE 754 binary64");
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1) {
        throw std::runtime_error("Binary correlation files require a little-endian host");
    }
}

inline std::size_t valueCount(std::uint32_t dimension) {
    const std::uint64_t count = std::uint64_t(dimension) * dimension;
    if (dimension == 0 || count > (std::numeric_limits<std::size_t>::max)() / sizeof(double) ||
        count > (std::numeric_limits<std::streamoff>::max)() / sizeof(double)) {
        throw std::runtime_error("Correlation matrix dimensions are too large or zero");
    }
    return static_cast<std::size_t>(count);
}

inline void readTextValues(std::istream& input, double* output, std::size_t count,
                           std::size_t offset = 0) {
    for (std::size_t i = 0; i < count; ++i) {
        if (!(input >> output[i])) {
            throw std::runtime_error("Invalid or missing correlation value at position " +
                                     std::to_string(offset + i + 1));
        }
    }
}

inline void requireTextEnd(std::istream& input) {
    input >> std::ws;
    if (!input.eof() || input.bad()) {
        throw std::runtime_error("Unexpected data after the correlation matrix");
    }
}

inline void load(const char* path, double* output, std::uint32_t dimension) {
    const auto count = valueCount(dimension);
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open correlation matrix");
    }

    char prefix[magicSize];
    if (!input.read(prefix, sizeof(prefix)) ||
        std::char_traits<char>::compare(prefix, magic, magicSize) != 0) {
        input.close();
        input.clear();
        input.open(path);
        if (!input) {
            throw std::runtime_error("Cannot open text correlation matrix");
        }
        readTextValues(input, output, count);
        requireTextEnd(input);
        return;
    }

    requireBinaryPlatform();
    std::uint32_t storedDimension = 0;
    if (!input.read(reinterpret_cast<char*>(&storedDimension), sizeof(storedDimension))) {
        throw std::runtime_error("Incomplete binary correlation header");
    }
    if (storedDimension != dimension) {
        throw std::runtime_error("Binary correlation dimension does not match d");
    }
    const auto bytes = static_cast<std::streamoff>(count * sizeof(double));
    input.seekg(0, std::ios::end);
    const auto fileSize = input.tellg();
    if (fileSize < static_cast<std::streamoff>(headerSize) ||
        fileSize - static_cast<std::streamoff>(headerSize) != bytes) {
        throw std::runtime_error("Binary correlation payload has the wrong size");
    }
    input.seekg(headerSize);
    for (std::size_t offset = 0; offset < count;) {
        const auto remaining = count - offset;
        const auto chunk = remaining < chunkValues ? remaining : chunkValues;
        if (!input.read(reinterpret_cast<char*>(output + offset), chunk * sizeof(double))) {
            throw std::runtime_error("Could not read binary correlation payload");
        }
        offset += chunk;
    }
}

} // namespace correlation_io

#endif
