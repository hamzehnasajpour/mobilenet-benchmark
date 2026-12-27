#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace edge_ai {

struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<std::uint8_t> pixels;
    std::string source_path;
};

enum class TensorDataType {
    UInt8,
    Int8,
};

enum class TensorLayout {
    NHWC,
    NCHW,
};

struct Tensor {
    std::vector<std::uint8_t> bytes;
    int height = 0;
    int width = 0;
    int channels = 0;
    TensorDataType data_type = TensorDataType::UInt8;
    TensorLayout layout = TensorLayout::NHWC;
    double quantization_scale = 1.0;
    int quantization_zero_point = 0;
};

} // namespace edge_ai
