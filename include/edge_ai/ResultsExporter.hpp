#pragma once

#include "edge_ai/Benchmark.hpp"
#include "edge_ai/SystemInfo.hpp"

#include <string>

namespace edge_ai {

struct ExportMetadata {
    std::string timestamp;
    std::string model_name;
    std::string model_sha256;
    std::string dataset_name;
    std::string backend;
    std::string execution_device;
    std::string runtime_version;
    std::string measurement_mode;
    std::string model_equivalence = "unverified";
    std::string execution_verification = "unverified";
    std::string validation_detail;
    std::size_t validation_images = 0;
    double validation_tolerance = 0.05;
    int input_width = 256;
    int input_height = 256;
    std::string input_layout;
    std::string input_data_type;
    double quantization_scale = 0.0;
    int quantization_zero_point = 0;
    bool model_quantization_known = false;
    double model_quantization_scale = 0.0;
    int model_quantization_zero_point = 0;
    bool rgb = true;
    std::size_t warmup_iterations = 0;
    std::size_t benchmark_iterations = 0;
    std::size_t thread_count = 1;
};

bool export_results(
    const std::string& output_directory,
    const ExportMetadata& metadata,
    const SystemInfo& system_info,
    const BenchmarkResult& result,
    std::string& error);

} // namespace edge_ai
