#include "edge_ai/Benchmark.hpp"
#include "edge_ai/ImageLoader.hpp"
#include "edge_ai/Logger.hpp"
#include "edge_ai/Preprocessor.hpp"
#include "edge_ai/SsdPostprocessor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>

namespace edge_ai {

BenchmarkEngine::BenchmarkEngine(BenchmarkConfig config) : config_(config) {}

namespace {
double percentile(std::vector<double>& values, double fraction) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double position = fraction * static_cast<double>(values.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(position);
    const std::size_t upper = std::min(values.size() - 1, lower + 1);
    const double weight = position - lower;
    return values[lower] * (1.0 - weight) + values[upper] * weight;
}
}

BenchmarkStatistics calculate_statistics(std::vector<double> values) {
    BenchmarkStatistics result;
    if (values.empty()) return result;
    result.minimum_ms = *std::min_element(values.begin(), values.end());
    result.maximum_ms = *std::max_element(values.begin(), values.end());
    result.mean_ms = std::accumulate(values.begin(), values.end(), 0.0) /
                     static_cast<double>(values.size());

    double variance = 0.0;
    for (double value : values) {
        double delta = value - result.mean_ms;
        variance += delta * delta;
    }
    variance /= static_cast<double>(values.size());
    result.standard_deviation_ms = std::sqrt(variance);

    result.median_ms = percentile(values, 0.50);
    result.p90_ms = percentile(values, 0.90);
    result.p95_ms = percentile(values, 0.95);
    result.p99_ms = percentile(values, 0.99);
    return result;
}

BenchmarkResult BenchmarkEngine::run(
    IInferenceBackend& backend,
    const std::vector<std::string>& image_paths,
    const PreprocessConfig& preprocess_config,
    bool full_pipeline) {

    BenchmarkResult result;
    std::vector<double> inference_times;
    std::vector<double> preprocessing_times;
    std::vector<double> postprocessing_times;
    std::vector<double> end_to_end_times;

    if (image_paths.empty() || config_.benchmark_iterations == 0) {
        log(LogLevel::Error, "Dataset must not be empty and iterations must be positive");
        return result;
    }

    // Warm up using the first image. Warm-up is deliberately excluded
    // from all measured statistics.
    Image warmup_image;
    std::string warmup_error;
    Tensor warmup_tensor;
    if (!load_image(image_paths.front(), warmup_image, warmup_error) ||
        !preprocess(warmup_image, preprocess_config, warmup_tensor, warmup_error)) {
        log(LogLevel::Error, "Could not prepare warm-up image: " + warmup_error);
        ++result.load_failures;
        return result;
    }
    for (std::size_t i = 0; i < config_.warmup_iterations; ++i) {
        InferenceResult warmup = backend.infer(warmup_tensor);
        if (!warmup.success) {
            log(LogLevel::Error, "Warm-up inference failed: " + warmup.error);
            return result;
        }
    }

    const double cpu_start = get_process_cpu_seconds();
    const auto wall_start = std::chrono::steady_clock::now();
    for (const std::string& path : image_paths) {
        PerImageResult image_result;
        image_result.image_name = path;
        std::vector<double> image_inference_times;
        std::vector<double> image_preprocessing_times;
        std::vector<double> image_postprocessing_times;
        std::vector<double> image_end_to_end_times;

        bool image_failed = false;
        for (std::size_t i = 0; i < config_.benchmark_iterations; ++i) {
            const auto end_to_end_start = std::chrono::steady_clock::now();
            Image image;
            std::string error;
            if (!load_image(path, image, error)) {
                log(LogLevel::Error, "Failed to load " + path + ": " + error);
                ++result.load_failures;
                image_failed = true;
                break;
            }
            image_result.load_success = true;
            const auto preprocess_start = std::chrono::steady_clock::now();
            Tensor tensor;
            if (!preprocess(image, preprocess_config, tensor, error)) {
                log(LogLevel::Error, "Failed to preprocess " + path + ": " + error);
                ++result.load_failures;
                image_failed = true;
                break;
            }
            const auto preprocess_end = std::chrono::steady_clock::now();
            const double preprocess_ms =
                std::chrono::duration<double, std::milli>(preprocess_end - preprocess_start).count();
            image_preprocessing_times.push_back(preprocess_ms);
            image_result.preprocessing_ms += preprocess_ms;

            const auto inference_start = std::chrono::steady_clock::now();
            InferenceResult inference = backend.infer(tensor);
            const auto inference_end = std::chrono::steady_clock::now();
            if (!inference.success) {
                log(LogLevel::Error, "Inference failed: " + inference.error);
                result.per_image.push_back(image_result);
                return result;
            }

            const double inference_ms =
                std::chrono::duration<double, std::milli>(inference_end - inference_start).count();
            image_inference_times.push_back(inference_ms);
            image_result.inference_ms += inference_ms;

            if (full_pipeline) {
                const auto post_start = std::chrono::steady_clock::now();
                std::vector<Detection> detections;
                if (!postprocess_ssd(inference.outputs, config_.confidence_threshold,
                                     config_.iou_threshold, detections, error)) {
                    log(LogLevel::Error, "SSD postprocessing failed: " + error);
                    result.per_image.push_back(image_result);
                    return result;
                }
                // Store one representative detection set per image, not one copy
                // per measured iteration.
                if (i == 0) image_result.detections = std::move(detections);
                const auto post_end = std::chrono::steady_clock::now();
                const double post_ms =
                    std::chrono::duration<double, std::milli>(post_end - post_start).count();
                image_postprocessing_times.push_back(post_ms);
                image_result.postprocessing_ms += post_ms;
            }
            const auto end_to_end_end = std::chrono::steady_clock::now();
            const double end_to_end_ms =
                std::chrono::duration<double, std::milli>(end_to_end_end - end_to_end_start).count();
            image_result.end_to_end_ms += end_to_end_ms;
            image_end_to_end_times.push_back(end_to_end_ms);
        }

        if (image_failed) {
            result.per_image.push_back(image_result);
            continue;
        }
        inference_times.insert(inference_times.end(), image_inference_times.begin(), image_inference_times.end());
        preprocessing_times.insert(preprocessing_times.end(), image_preprocessing_times.begin(), image_preprocessing_times.end());
        postprocessing_times.insert(postprocessing_times.end(), image_postprocessing_times.begin(), image_postprocessing_times.end());
        end_to_end_times.insert(end_to_end_times.end(), image_end_to_end_times.begin(), image_end_to_end_times.end());
        const double iterations = static_cast<double>(config_.benchmark_iterations);
        image_result.preprocessing_ms /= iterations;
        image_result.inference_ms /= iterations;
        image_result.postprocessing_ms /= iterations;
        image_result.end_to_end_ms /= iterations;
        image_result.inference_success = true;
        ++result.images_processed;
        result.per_image.push_back(image_result);
    }

    const double cpu_end = get_process_cpu_seconds();
    const double wall_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
    result.inference = calculate_statistics(inference_times);
    result.preprocessing = calculate_statistics(preprocessing_times);
    result.postprocessing = calculate_statistics(postprocessing_times);
    result.end_to_end = calculate_statistics(end_to_end_times);
    result.inference_fps = result.inference.mean_ms > 0.0 ? 1000.0 / result.inference.mean_ms : 0.0;
    result.end_to_end_fps =
        result.end_to_end.mean_ms > 0.0 ? 1000.0 / result.end_to_end.mean_ms : 0.0;
    if (cpu_start >= 0.0 && cpu_end >= cpu_start && wall_seconds > 0.0) {
        result.process_cpu_percent = 100.0 * (cpu_end - cpu_start) / wall_seconds;
        result.process_cpu_percent_available = true;
    }
    result.completed = true;
    return result;
}

} // namespace edge_ai
