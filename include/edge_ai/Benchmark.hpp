#pragma once

#include "edge_ai/IInferenceBackend.hpp"
#include "edge_ai/Image.hpp"
#include "edge_ai/Preprocessor.hpp"
#include "edge_ai/SystemInfo.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace edge_ai {

struct BenchmarkConfig {
    std::size_t warmup_iterations = 50;
    std::size_t benchmark_iterations = 500;
    std::size_t thread_count = 1;
    float confidence_threshold = 0.5f;
    float iou_threshold = 0.45f;
};

struct PerImageResult {
    std::string image_name;
    bool load_success = false;
    bool inference_success = false;
    double preprocessing_ms = 0.0;
    double inference_ms = 0.0;
    double postprocessing_ms = 0.0;
    double end_to_end_ms = 0.0;
    std::vector<Detection> detections;
};

struct BenchmarkStatistics {
    double minimum_ms = 0.0;
    double maximum_ms = 0.0;
    double mean_ms = 0.0;
    double median_ms = 0.0;
    double p90_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double standard_deviation_ms = 0.0;
};

struct BenchmarkResult {
    bool completed = false;
    BenchmarkStatistics inference;
    BenchmarkStatistics preprocessing;
    BenchmarkStatistics postprocessing;
    BenchmarkStatistics end_to_end;
    double inference_fps = 0.0;
    double end_to_end_fps = 0.0;
    double process_cpu_percent = 0.0;
    bool process_cpu_percent_available = false;
    std::size_t images_processed = 0;
    std::size_t load_failures = 0;
    std::vector<PerImageResult> per_image;
};

class BenchmarkEngine {
public:
    BenchmarkEngine(BenchmarkConfig config);

    BenchmarkResult run(
        IInferenceBackend& backend,
        const std::vector<std::string>& image_paths,
        const PreprocessConfig& preprocess_config,
        bool full_pipeline);

private:
    BenchmarkConfig config_;
};

BenchmarkStatistics calculate_statistics(std::vector<double> values);

} // namespace edge_ai
