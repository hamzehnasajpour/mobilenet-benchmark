#pragma once

#include "edge_ai/IInferenceBackend.hpp"

#include <memory>

namespace edge_ai {

class StaiMpuBackend final : public IInferenceBackend {
public:
    StaiMpuBackend();
    ~StaiMpuBackend() override;
    bool initialize(const std::string& model_path, std::size_t threads = 1) override;
    InferenceResult infer(const Tensor& input) override;
    BackendInfo getBackendInfo() const override;
    void shutdown() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace edge_ai
