#include "edge_ai/ImageLoader.hpp"
#include "edge_ai/Logger.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>

#ifdef EDGE_AI_HAS_OPENCV
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#endif

namespace edge_ai {

bool has_supported_image_extension(const std::string& path) {
    std::string extension = std::filesystem::path(path).extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return extension == ".jpg" || extension == ".jpeg" ||
           extension == ".png" || extension == ".bmp";
}

bool load_image(const std::string& path, Image& output, std::string& error) {
#ifdef EDGE_AI_HAS_OPENCV
    cv::Mat decoded = cv::imread(path, cv::IMREAD_COLOR);
    if (decoded.empty()) {
        error = "OpenCV could not decode the image";
        return false;
    }
    if (!decoded.isContinuous()) decoded = decoded.clone();

    output.width = decoded.cols;
    output.height = decoded.rows;
    output.channels = 3;
    output.source_path = path;
    cv::Mat rgb;
    cv::cvtColor(decoded, rgb, cv::COLOR_BGR2RGB);
    if (!rgb.isContinuous()) rgb = rgb.clone();
    output.pixels.assign(rgb.data, rgb.data + rgb.total() * rgb.channels());
    return true;
#else
    (void)path;
    (void)output;
    error = "OpenCV is not available; install/enable OpenCV imgcodecs to load JPEG/PNG/BMP images";
    return false;
#endif
}

} // namespace edge_ai
