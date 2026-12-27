#include "edge_ai/StaiMpuBackend.hpp"
#include "edge_ai/Logger.hpp"

#ifdef EDGE_AI_HAS_STAI_MPU
#include <cstdlib>
#include <exception>
#include <limits>
#include <stai_mpu_network.h>
#endif

namespace edge_ai {

struct StaiMpuBackend::Impl {
#ifdef EDGE_AI_HAS_STAI_MPU
    std::unique_ptr<stai_mpu_network> network;
    std::vector<stai_mpu_tensor> input_info;
    std::vector<stai_mpu_tensor> output_info;
#endif
};

StaiMpuBackend::StaiMpuBackend() : impl_(std::make_unique<Impl>()) {}
StaiMpuBackend::~StaiMpuBackend() = default;

bool StaiMpuBackend::initialize(const std::string& model_path, std::size_t threads) {
#ifndef EDGE_AI_HAS_STAI_MPU
    (void)model_path;
    (void)threads;
    log(LogLevel::Error, "STAI MPU development headers or library were not found at build time");
    return false;
#else
    if (threads != 1) {
        log(LogLevel::Error, "STAI MPU does not expose a thread setting in this adapter; use --threads 1");
        return false;
    }
    if (model_path.size() < 3 || model_path.substr(model_path.size() - 3) != ".nb") {
        log(LogLevel::Error, "The STAI NPU adapter requires an NBG model with a .nb extension");
        return false;
    }
    try {
        impl_->network = std::make_unique<stai_mpu_network>(model_path, true);
        if (impl_->network->get_backend_engine() != stai_mpu_backend_engine::STAI_MPU_OVX_NPU_ENGINE) {
            log(LogLevel::Error, "STAI did not select the OpenVX NPU engine; refusing fallback");
            shutdown();
            return false;
        }
        impl_->input_info = impl_->network->get_input_infos();
        impl_->output_info = impl_->network->get_output_infos();
        if (impl_->network->get_num_inputs() != 1 || impl_->network->get_num_outputs() != 3 ||
            impl_->input_info.size() != 1 || impl_->output_info.size() != 3 ||
            impl_->input_info[0].get_dtype() != stai_mpu_dtype::STAI_MPU_DTYPE_UINT8 ||
            impl_->input_info[0].get_shape() != std::vector<int>{1, 256, 256, 3}) {
            log(LogLevel::Error, "Unsupported STAI model input/output metadata");
            shutdown();
            return false;
        }
        log(LogLevel::Warning, "STAI selected the OpenVX NPU engine; operator placement and model equivalence are unverified");
        return true;
    } catch (const std::exception& exception) {
        log(LogLevel::Error, std::string("STAI initialization failed: ") + exception.what());
        shutdown();
        return false;
    }
#endif
}

InferenceResult StaiMpuBackend::infer(const Tensor& input) {
#ifndef EDGE_AI_HAS_STAI_MPU
    (void)input;
    return InferenceResult{false, "STAI MPU backend is unavailable", {}};
#else
    if (!impl_->network) return InferenceResult{false, "STAI MPU session is not initialized", {}};
    if (input.data_type != TensorDataType::UInt8 || input.layout != TensorLayout::NHWC ||
        input.height != 256 || input.width != 256 || input.channels != 3 ||
        input.bytes.size() != 256 * 256 * 3) {
        return InferenceResult{false, "STAI model requires UINT8 NHWC 1x256x256x3 input", {}};
    }
    try {
        impl_->network->set_input(0, input.bytes.data());
        if (!impl_->network->run()) return InferenceResult{false, "STAI inference failed", {}};
        InferenceResult result{true, "", {}};
        for (std::size_t index = 0; index < impl_->output_info.size(); ++index) {
            const auto& info = impl_->output_info[index];
            const auto type = info.get_dtype();
            if (type != stai_mpu_dtype::STAI_MPU_DTYPE_FLOAT16 &&
                type != stai_mpu_dtype::STAI_MPU_DTYPE_FLOAT32) {
                return InferenceResult{false, "Unsupported STAI output type", {}};
            }
            OutputTensor output;
            output.name = info.get_name();
            std::size_t count = 1;
            for (const int dimension : info.get_shape()) {
                if (dimension <= 0 ||
                    count > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(dimension)) {
                    return InferenceResult{false, "Invalid STAI output dimensions", {}};
                }
                output.shape.push_back(dimension);
                count *= static_cast<std::size_t>(dimension);
            }
            std::unique_ptr<float, decltype(&std::free)> values(
                static_cast<float*>(impl_->network->get_output(static_cast<int>(index))), &std::free);
            if (!values) return InferenceResult{false, "STAI returned a null output", {}};
            output.values.assign(values.get(), values.get() + count);
            result.outputs.push_back(std::move(output));
        }
        return result;
    } catch (const std::exception& exception) {
        return InferenceResult{false, std::string("STAI inference failed: ") + exception.what(), {}};
    }
#endif
}

BackendInfo StaiMpuBackend::getBackendInfo() const {
#ifdef EDGE_AI_HAS_STAI_MPU
    BackendInfo info{"STAI MPU OpenVX", "NPU engine (placement unverified)", "STAI MPU 6"};
    if (!impl_->input_info.empty() &&
        impl_->input_info[0].get_qtype() == stai_mpu_qtype::STAI_MPU_QTYPE_STATIC_AFFINE) {
        const auto params = impl_->input_info[0].get_qparams();
        info.input_quantization_known = true;
        info.input_quantization_scale = params.static_affine.scale;
        info.input_quantization_zero_point = static_cast<int>(params.static_affine.zero_point);
    }
    return info;
#else
    return {"STAI MPU", "unavailable", "unavailable"};
#endif
}

void StaiMpuBackend::shutdown() {
#ifdef EDGE_AI_HAS_STAI_MPU
    impl_->network.reset();
    impl_->input_info.clear();
    impl_->output_info.clear();
#endif
}

} // namespace edge_ai
