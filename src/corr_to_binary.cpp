#include "correlation_io.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " d <input.txt> <output.bin>\n";
        return EXIT_FAILURE;
    }

    char* end = nullptr;
    errno = 0;
    const long long d = std::strtoll(argv[1], &end, 10);
    if (errno != 0 || end == argv[1] || *end != '\0' || d <= 0 || d > INT_MAX) {
        std::cerr << "d must be a positive integer within the CLI dimension range\n";
        return EXIT_FAILURE;
    }

    const auto dimension = static_cast<std::uint32_t>(d);
    const char* outputPath = argv[3];
    std::FILE* output = nullptr;
    bool created = false;
    try {
        correlation_io::requireBinaryPlatform();
        const auto count = correlation_io::valueCount(dimension);
        std::ifstream input(argv[2]);
        if (!input) {
            throw std::runtime_error("Cannot open text input");
        }
        std::vector<double> buffer(correlation_io::chunkValues);
        // Exclusive creation also protects the source when the paths identify the same file.
        output = std::fopen(outputPath, "wbx");
        if (!output) {
            throw std::runtime_error("Cannot create binary output (the destination must be new)");
        }
        created = true;
        if (std::fwrite(correlation_io::magic, 1, correlation_io::magicSize, output) !=
                correlation_io::magicSize ||
            std::fwrite(&dimension, sizeof(dimension), 1, output) != 1) {
            throw std::runtime_error("Could not write binary correlation header");
        }
        for (std::size_t offset = 0; offset < count;) {
            const auto remaining = count - offset;
            const auto chunk = remaining < buffer.size() ? remaining : buffer.size();
            correlation_io::readTextValues(input, buffer.data(), chunk, offset);
            if (std::fwrite(buffer.data(), sizeof(double), chunk, output) != chunk) {
                throw std::runtime_error("Could not write binary correlation payload");
            }
            offset += chunk;
        }
        correlation_io::requireTextEnd(input);
        const int closeStatus = std::fclose(output);
        output = nullptr;
        if (closeStatus != 0) {
            throw std::runtime_error("Could not finish writing binary output");
        }
        std::cout << "Wrote " << dimension << " x " << dimension << " matrix to "
                  << outputPath << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        if (output) {
            std::fclose(output);
        }
        if (created && std::remove(outputPath) != 0) {
            std::cerr << "Could not remove incomplete output " << outputPath << '\n';
        }
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
