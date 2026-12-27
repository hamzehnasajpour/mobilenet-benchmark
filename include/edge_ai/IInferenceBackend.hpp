#pragma once

#include "edge_ai/Image.hpp"

#include <string>
#include <vector>

namespace edge_ai {

struct Detection {
    float x_min = 0.0f;
    float y_min = 0.0f;
    float x_max = 0.0f;
    float y_max = 0.0f;
    float confidence = 0.0f;
    int class_id = -1;
};

struct OutputTensor {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<float> values;
};

struct InferenceResult {
    bool success = false;
    std::string error;
    std::vector<OutputTensor> outputs;
};

struct BackendInfo {
    std::string name;
    std::string execution_device;
    std::string runtime_version;
    bool input_quantization_known = false;
    double input_quantization_scale = 0.0;
    int input_quantization_zero_point = 0;
};

class IInferenceBackend {
public:
    virtual ~IInferenceBackend() = default;
    virtual bool initialize(const std::string& model_path, std::size_t threads = 1) = 0;
    virtual InferenceResult infer(const Tensor& input) = 0;
    virtual BackendInfo getBackendInfo() const = 0;
    virtual void shutdown() = 0;
};

} // namespace edge_ai
