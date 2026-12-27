#include "edge_ai/Preprocessor.hpp"
#include "edge_ai/Logger.hpp"

#include <cmath>
#include <cstring>
#include <limits>

#ifdef EDGE_AI_HAS_OPENCV
#include <opencv2/imgproc.hpp>
#endif

namespace edge_ai {

const char* tensor_data_type_name(TensorDataType type) {
    return type == TensorDataType::Int8 ? "INT8" : "UINT8";
}

const char* tensor_layout_name(TensorLayout layout) {
    return layout == TensorLayout::NCHW ? "NCHW" : "NHWC";
}

bool preprocess(const Image& image, const PreprocessConfig& config, Tensor& output, std::string& error) {
    if (image.width <= 0 || image.height <= 0 || image.pixels.empty()) {
        error = "Image is empty";
        return false;
    }

    std::vector<std::uint8_t> rgb;
#ifdef EDGE_AI_HAS_OPENCV
    cv::Mat source(image.height, image.width, CV_8UC3, const_cast<std::uint8_t*>(image.pixels.data()));
    cv::Mat resized;
    cv::resize(source, resized, cv::Size(config.width, config.height), 0.0, 0.0, cv::INTER_LINEAR);
    if (!resized.isContinuous()) resized = resized.clone();
    rgb.assign(resized.data, resized.data + resized.total() * resized.channels());
#else
    error = "OpenCV is required for resize and color preprocessing";
    return false;
#endif

    if (!config.rgb) {
        for (std::size_t i = 0; i + 2 < rgb.size(); i += 3) {
            std::swap(rgb[i], rgb[i + 2]);
        }
    }

    output.height = config.height;
    output.width = config.width;
    output.channels = 3;
    output.data_type = config.data_type;
    output.layout = config.layout;
    output.quantization_scale = config.quantization_scale;
    output.quantization_zero_point = config.quantization_zero_point;
    output.bytes.resize(rgb.size());

    for (std::size_t i = 0; i < rgb.size(); ++i) {
        if (config.data_type == TensorDataType::UInt8) {
            output.bytes[i] = rgb[i];
        } else {
            if (config.quantization_scale <= 0.0) {
                error = "INT8 quantization scale must be greater than zero";
                return false;
            }
            double quantized =
                static_cast<double>(rgb[i]) / config.quantization_scale +
                config.quantization_zero_point;
            int rounded = static_cast<int>(std::lrint(quantized));
            rounded = std::max(-128, std::min(127, rounded));
            output.bytes[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(rounded));
        }
    }

    if (config.layout == TensorLayout::NCHW) {
        std::vector<std::uint8_t> nchw(output.bytes.size());
        const std::size_t pixels = static_cast<std::size_t>(config.width * config.height);
        for (std::size_t c = 0; c < 3; ++c) {
            for (std::size_t p = 0; p < pixels; ++p) {
                nchw[c * pixels + p] = output.bytes[p * 3 + c];
            }
        }
        output.bytes.swap(nchw);
    }
    return true;
}

} // namespace edge_ai
