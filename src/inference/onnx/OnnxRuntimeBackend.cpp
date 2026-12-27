#include "edge_ai/OnnxRuntimeBackend.hpp"
#include "edge_ai/Logger.hpp"

#include <limits>

#ifdef EDGE_AI_HAS_ONNX_RUNTIME
#include <filesystem>
#include <onnxruntime_cxx_api.h>
#endif

namespace edge_ai {

#ifdef EDGE_AI_HAS_ONNX_RUNTIME
struct OnnxRuntimeBackend::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "edge-ai-benchmark"};
    Ort::SessionOptions options;
    Ort::Session* session = nullptr;
    std::string model_path;
};
#else
struct OnnxRuntimeBackend::Impl {};
#endif

OnnxRuntimeBackend::OnnxRuntimeBackend() : impl_(new Impl()) {}

OnnxRuntimeBackend::~OnnxRuntimeBackend() {
    shutdown();
    delete impl_;
}

bool OnnxRuntimeBackend::initialize(const std::string& model_path, std::size_t threads) {
#ifndef EDGE_AI_HAS_ONNX_RUNTIME
    (void)model_path;
    (void)threads;
    log(LogLevel::Error,
        "ONNX Runtime was not found during CMake configuration. "
        "Install/configure ONNX Runtime and reconfigure the build.");
    return false;
#else
    if (threads == 0 || threads > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        log(LogLevel::Error, "ONNX Runtime thread count is out of range");
        return false;
    }
    try {
        impl_->options.SetIntraOpNumThreads(static_cast<int>(threads));
        impl_->options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        const auto native_model_path = std::filesystem::u8path(model_path);
        impl_->session = new Ort::Session(impl_->env, native_model_path.c_str(), impl_->options);
        if (impl_->session->GetInputCount() != 1 || impl_->session->GetOutputCount() != 3) {
            log(LogLevel::Error, "Expected one input and three SSD MobileNet V2 outputs");
            shutdown();
            return false;
        }
        impl_->model_path = model_path;
        log(LogLevel::Info, "ONNX Runtime CPU backend initialized: " + model_path);
        return true;
    } catch (const Ort::Exception& exception) {
        log(LogLevel::Error, std::string("ONNX Runtime initialization failed: ") + exception.what());
        return false;
    }
#endif
}

InferenceResult OnnxRuntimeBackend::infer(const Tensor& input) {
#ifndef EDGE_AI_HAS_ONNX_RUNTIME
    (void)input;
    return InferenceResult{false, "ONNX Runtime backend is unavailable", {}};
#else
    if (!impl_->session) return InferenceResult{false, "ONNX Runtime session is not initialized", {}};
    try {
        Ort::AllocatorWithDefaultOptions allocator;
        Ort::MemoryInfo memory_info =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<const char*> input_names;
        std::vector<const char*> output_names;
        auto input_name = impl_->session->GetInputNameAllocated(0, allocator);
        input_names.push_back(input_name.get());
        std::vector<Ort::AllocatedStringPtr> output_name_storage;
        for (std::size_t i = 0; i < impl_->session->GetOutputCount(); ++i) {
            output_name_storage.push_back(impl_->session->GetOutputNameAllocated(i, allocator));
            output_names.push_back(output_name_storage.back().get());
        }

        std::vector<int64_t> shape;
        if (input.layout == TensorLayout::NHWC) {
            shape = {1, input.height, input.width, input.channels};
        } else {
            shape = {1, input.channels, input.height, input.width};
        }
        const auto input_type_info = impl_->session->GetInputTypeInfo(0);
        const auto input_info = input_type_info.GetTensorTypeAndShapeInfo();
        const auto expected_shape = input_info.GetShape();
        const auto expected_type = input.data_type == TensorDataType::UInt8
            ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
        if (input_info.GetElementType() != expected_type || expected_shape.size() != shape.size()) {
            return InferenceResult{false, "Model input type or rank does not match preprocessing", {}};
        }
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (expected_shape[i] >= 0 && expected_shape[i] != shape[i]) {
                return InferenceResult{false, "Model input shape does not match preprocessing", {}};
            }
        }

        Ort::Value tensor{nullptr};
        if (input.data_type == TensorDataType::UInt8) {
            tensor = Ort::Value::CreateTensor<uint8_t>(
                memory_info, const_cast<uint8_t*>(input.bytes.data()), input.bytes.size(),
                shape.data(), shape.size());
        } else {
            tensor = Ort::Value::CreateTensor<int8_t>(
                memory_info,
                reinterpret_cast<int8_t*>(const_cast<uint8_t*>(input.bytes.data())),
                input.bytes.size(), shape.data(), shape.size());
        }

        auto outputs = impl_->session->Run(
            Ort::RunOptions{nullptr}, input_names.data(), &tensor, 1,
            output_names.data(), output_names.size());
        InferenceResult result{true, "", {}};
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            if (!outputs[i].IsTensor()) {
                return InferenceResult{false, "Model output is not a tensor", {}};
            }
            const auto info = outputs[i].GetTensorTypeAndShapeInfo();
            if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                return InferenceResult{false, "Expected floating-point SSD output tensors", {}};
            }
            const float* values = outputs[i].GetTensorData<float>();
            OutputTensor output;
            output.name = output_names[i];
            output.shape = info.GetShape();
            output.values.assign(values, values + info.GetElementCount());
            result.outputs.push_back(std::move(output));
        }
        return result;
    } catch (const Ort::Exception& exception) {
        return InferenceResult{false, std::string("ONNX Runtime inference failed: ") + exception.what(), {}};
    }
#endif
}

BackendInfo OnnxRuntimeBackend::getBackendInfo() const {
#ifndef EDGE_AI_HAS_ONNX_RUNTIME
    return {"ONNX Runtime CPU", "CPU (unavailable)", "not available"};
#else
    return {"ONNX Runtime CPU", "CPU", OrtGetApiBase()->GetVersionString()};
#endif
}

void OnnxRuntimeBackend::shutdown() {
#ifdef EDGE_AI_HAS_ONNX_RUNTIME
    if (impl_->session) {
        delete impl_->session;
        impl_->session = nullptr;
    }
#endif
}

} // namespace edge_ai
