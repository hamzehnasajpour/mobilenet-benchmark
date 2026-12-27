#include "edge_ai/SystemInfo.hpp"

#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::string error;
    const std::string digest = edge_ai::sha256_file(argv[1], error);
    if (!error.empty() || digest != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
        std::cerr << "SHA-256 test failed: " << error << " " << digest << "\n";
        return 1;
    }
    return 0;
}
