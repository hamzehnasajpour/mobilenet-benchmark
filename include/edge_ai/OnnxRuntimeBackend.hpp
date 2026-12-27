#pragma once

#include "edge_ai/IInferenceBackend.hpp"

namespace edge_ai {

class OnnxRuntimeBackend final : public IInferenceBackend {
public:
    OnnxRuntimeBackend();
    ~OnnxRuntimeBackend() override;
    bool initialize(const std::string& model_path, std::size_t threads = 1) override;
    InferenceResult infer(const Tensor& input) override;
    BackendInfo getBackendInfo() const override;
    void shutdown() override;

private:
    struct Impl;
    Impl* impl_;
};

} // namespace edge_ai
