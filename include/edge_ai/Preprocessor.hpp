#pragma once

#include "edge_ai/Image.hpp"

#include <string>

namespace edge_ai {

struct PreprocessConfig {
    int width = 256;
    int height = 256;
    bool rgb = true;
    TensorDataType data_type = TensorDataType::UInt8;
    TensorLayout layout = TensorLayout::NHWC;
    double quantization_scale = 1.0;
    int quantization_zero_point = 0;
};

bool preprocess(const Image& image, const PreprocessConfig& config, Tensor& output, std::string& error);
const char* tensor_data_type_name(TensorDataType type);
const char* tensor_layout_name(TensorLayout layout);

} // namespace edge_ai
