#include "edge_ai/Benchmark.hpp"
#include "edge_ai/ImageLoader.hpp"
#include "edge_ai/Logger.hpp"
#include "edge_ai/ModelValidation.hpp"
#include "edge_ai/OnnxRuntimeBackend.hpp"
#include "edge_ai/Preprocessor.hpp"
#include "edge_ai/ResultsExporter.hpp"
#include "edge_ai/StaiMpuBackend.hpp"
#include "edge_ai/SystemInfo.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct CliOptions {
    std::string model;
    std::string backend = "auto";
    std::string npu_model;
    std::string dataset = "./images";
    std::string output = "./results";
    std::string mode = "full";
    std::size_t warmup = 5;
    std::size_t iterations = 10;
    std::size_t threads = 1;
    std::string input_type = "uint8";
    std::string layout = "nhwc";
    double quantization_scale = 1.0;
    int quantization_zero_point = 0;
    bool rgb = true;
    bool verbose = false;
    bool list_backends = false;
    bool check_dependencies = false;
    bool system_info = false;
    bool help = false;
};

void print_usage() {
    std::cout
        << "Usage: edge-ai-benchmark [options]\n"
        << "  --model <path>\n"
        << "  --backend <auto|onnx-cpu|stai-npu>\n"
        << "  --npu-model <path> (for auto mode)\n"
        << "  --dataset <directory>\n"
        << "  --warmup <count>\n"
        << "  --iterations <count>\n"
        << "  --threads <count>\n"
        << "  --mode <inference|full>\n"
        << "  --output <directory>\n"
        << "  --input-type <uint8|int8>\n"
        << "  --layout <nhwc|nchw>\n"
        << "  --quant-scale <scale>\n"
        << "  --zero-point <integer>\n"
        << "  --bgr\n"
        << "  --list-backends\n"
        << "  --check-dependencies\n"
        << "  --system-info\n"
        << "  --verbose\n";
}

bool parse_size(const std::string& value, std::size_t& output) {
    if (value.empty() || value[0] == '-') return false;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), output);
    return parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size();
}

bool parse_int(const std::string& value, int& output) {
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), output);
    return parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size();
}

bool parse_scale(const std::string& value, double& output) {
    try {
        std::size_t consumed = 0;
        output = std::stod(value, &consumed);
        return consumed == value.size() && std::isfinite(output) && output > 0.0;
    } catch (const std::invalid_argument&) {
        return false;
    } catch (const std::out_of_range&) {
        return false;
    }
}

bool parse_args(int argc, char** argv, CliOptions& options) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto require_value = [&](std::string& destination) {
            if (i + 1 >= argc) return false;
            destination = argv[++i];
            return true;
        };

        if (arg == "--help" || arg == "-h") {
            options.help = true;
        } else if (arg == "--model") {
            if (!require_value(options.model)) return false;
        } else if (arg == "--backend") {
            if (!require_value(options.backend)) return false;
        } else if (arg == "--npu-model") {
            if (!require_value(options.npu_model)) return false;
        } else if (arg == "--dataset") {
            if (!require_value(options.dataset)) return false;
        } else if (arg == "--warmup") {
            if (++i >= argc || !parse_size(argv[i], options.warmup)) return false;
        } else if (arg == "--iterations") {
            if (++i >= argc || !parse_size(argv[i], options.iterations) || options.iterations == 0) return false;
        } else if (arg == "--threads") {
            if (++i >= argc || !parse_size(argv[i], options.threads) || options.threads == 0 ||
                options.threads > static_cast<std::size_t>(std::numeric_limits<int>::max())) return false;
        } else if (arg == "--input-type") {
            if (!require_value(options.input_type)) return false;
        } else if (arg == "--layout") {
            if (!require_value(options.layout)) return false;
        } else if (arg == "--quant-scale") {
            if (++i >= argc || !parse_scale(argv[i], options.quantization_scale)) return false;
        } else if (arg == "--zero-point") {
            if (++i >= argc || !parse_int(argv[i], options.quantization_zero_point)) return false;
        } else if (arg == "--bgr") {
            options.rgb = false;
        } else if (arg == "--mode") {
            if (!require_value(options.mode)) return false;
        } else if (arg == "--output") {
            if (!require_value(options.output)) return false;
        } else if (arg == "--list-backends") {
            options.list_backends = true;
        } else if (arg == "--check-dependencies") {
            options.check_dependencies = true;
        } else if (arg == "--system-info") {
            options.system_info = true;
        } else if (arg == "--verbose") {
            options.verbose = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }
    return true;
}

std::vector<std::string> collect_dataset(const std::string& directory) {
    std::vector<std::string> paths;
    std::error_code ec;
    if (!fs::is_directory(directory, ec)) {
        edge_ai::log(edge_ai::LogLevel::Error, "Dataset directory is not accessible: " + directory +
            (ec ? " (" + ec.message() + ")" : ""));
        return paths;
    }

    fs::directory_iterator entry(directory, ec);
    const fs::directory_iterator end;
    while (!ec && entry != end) {
        const bool regular_file = entry->is_regular_file(ec);
        if (ec) break;
        const std::string path = entry->path().string();
        if (regular_file && edge_ai::has_supported_image_extension(path)) paths.push_back(path);
        entry.increment(ec);
    }
    if (ec) {
        edge_ai::log(edge_ai::LogLevel::Error,
            "Cannot read dataset directory " + directory + ": " + ec.message());
        return {};
    }
    std::sort(paths.begin(), paths.end());
    if (paths.empty()) edge_ai::log(edge_ai::LogLevel::Warning, "Dataset contains no supported images");
    return paths;
}

int check_dependencies(const CliOptions& options) {
    bool ready = true;
    std::cout << "Dependency check (compiled features and supplied paths):\n";
#ifdef EDGE_AI_HAS_OPENCV
    std::cout << "[OK] OpenCV image support: compiled in\n";
#else
    std::cout << "[MISSING] OpenCV image support: install OpenCV and reconfigure CMake\n";
    ready = false;
#endif

    if (options.backend == "onnx-cpu" || options.backend == "auto") {
#ifdef EDGE_AI_HAS_ONNX_RUNTIME
        std::cout << "[OK] ONNX Runtime CPU backend: compiled in\n";
#else
        std::cout << "[MISSING] ONNX Runtime CPU backend: install ONNX Runtime and reconfigure CMake\n";
        ready = false;
#endif
    } else if (options.backend == "stai-npu") {
#ifdef EDGE_AI_HAS_STAI_MPU
        std::cout << "[OK] STAI MPU backend: compiled in; NPU execution is checked at initialization\n";
#else
        std::cout << "[MISSING] STAI MPU/NPU backend: not compiled\n";
        ready = false;
#endif
    } else {
        std::cout << "[MISSING] Unknown backend: " << options.backend << "\n";
        ready = false;
    }

#ifdef EDGE_AI_HAS_OPENSSL
    std::cout << "[OK] OpenSSL SHA-256 support: compiled in\n";
#else
    std::cout << "[OPTIONAL] OpenSSL SHA-256 support: not compiled in; system hashing may be available\n";
#endif

    std::error_code ec;
    if (options.model.empty()) {
        std::cout << "[MISSING] Model: supply a model file using --model\n";
        ready = false;
    } else if (!fs::is_regular_file(fs::u8path(options.model), ec)) {
        std::cout << "[MISSING] Model file: " << options.model;
        if (ec) std::cout << " (" << ec.message() << ")";
        std::cout << "\n";
        ready = false;
    } else {
        std::ifstream model(fs::u8path(options.model), std::ios::binary);
        if (!model) {
            std::cout << "[MISSING] Model file is not readable: " << options.model << "\n";
            ready = false;
        } else {
            std::cout << "[OK] Model file is readable: " << options.model << "\n";
        }
    }

    const auto paths = collect_dataset(options.dataset);
    if (paths.empty()) {
        std::cout << "[MISSING] Dataset: no accessible supported images in " << options.dataset << "\n";
        ready = false;
    } else {
        std::cout << "[OK] Dataset: " << paths.size() << " file(s) with supported image extensions in "
                  << options.dataset << "\n";
    }

    std::cout << "Model compatibility and image decoding are not checked.\n";
    return ready ? 0 : 2;
}

std::string utc_timestamp() {
    std::time_t now = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &now);
#else
    gmtime_r(&now, &tm);
#endif
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buffer;
}

bool validate_backends(edge_ai::IInferenceBackend& reference, edge_ai::IInferenceBackend& candidate,
                       const std::vector<std::string>& paths, const edge_ai::PreprocessConfig& config,
                       std::size_t& checked, std::string& detail) {
    checked = 0;
    for (const auto& path : paths) {
        edge_ai::Image image;
        edge_ai::Tensor input;
        if (!edge_ai::load_image(path, image, detail) ||
            !edge_ai::preprocess(image, config, input, detail)) {
            detail = "Validation could not prepare " + path + ": " + detail;
            return false;
        }
        const auto expected = reference.infer(input);
        const auto actual = candidate.infer(input);
        if (!expected.success || !actual.success) {
            detail = "Validation inference failed for " + path + ": " +
                     (expected.success ? actual.error : expected.error);
            return false;
        }
        ++checked;
        if (!edge_ai::compare_ssd_outputs(expected.outputs, actual.outputs, 0.05f, detail)) {
            detail = "Validation mismatch for " + path + ": " + detail;
            return false;
        }
    }
    detail = "All dataset images matched within absolute tolerance 0.05";
    return true;
}

int main(int argc, char** argv) {
    CliOptions options;
    if (!parse_args(argc, argv, options)) {
        std::cerr << "Error: invalid or missing command-line argument\n";
        return 1;
    }
    if (options.help) {
        print_usage();
        return 0;
    }

    edge_ai::set_verbose(options.verbose);
    if (options.check_dependencies) {
        return check_dependencies(options);
    }
    if (options.list_backends) {
        std::cout << "Available backends:\n";
        std::cout << "  onnx-cpu";
#ifdef EDGE_AI_HAS_ONNX_RUNTIME
        std::cout << " [available]";
#else
        std::cout << " [not compiled]";
#endif
        std::cout << "\n  stai-npu";
#ifdef EDGE_AI_HAS_STAI_MPU
        std::cout << " [compiled; runtime not probed]";
#else
        std::cout << " [not compiled]";
#endif
        std::cout << "\n  stm32-gpu [unsupported: no verified inference backend]"
                  << "\n  stm32-gpu-npu [unsupported: no verified partitioning backend]\n";
        return 0;
    }

    edge_ai::SystemInfo system_info = edge_ai::collect_system_info();
    if (options.system_info) {
        edge_ai::print_system_info(system_info);
        return 0;
    }

    if (options.model.empty()) {
        std::cerr << "Error: --model is required\n";
        print_usage();
        return 2;
    }
    if (options.mode != "inference" && options.mode != "full") {
        std::cerr << "Error: --mode must be inference or full\n";
        return 2;
    }

    edge_ai::print_system_info(system_info);

    std::vector<std::string> paths = collect_dataset(options.dataset);
    if (paths.empty()) {
        return 4;
    }

    edge_ai::PreprocessConfig preprocess_config;
    preprocess_config.width = 256;
    preprocess_config.height = 256;
    preprocess_config.rgb = options.rgb;
    if (options.input_type == "int8") preprocess_config.data_type = edge_ai::TensorDataType::Int8;
    else if (options.input_type != "uint8") {
        std::cerr << "Error: --input-type must be uint8 or int8\n";
        return 2;
    }
    if (options.layout == "nchw") preprocess_config.layout = edge_ai::TensorLayout::NCHW;
    else if (options.layout != "nhwc") {
        std::cerr << "Error: --layout must be nhwc or nchw\n";
        return 2;
    }
    preprocess_config.quantization_scale = options.quantization_scale;
    preprocess_config.quantization_zero_point = options.quantization_zero_point;
    if (preprocess_config.data_type == edge_ai::TensorDataType::UInt8 &&
        (options.quantization_scale != 1.0 || options.quantization_zero_point != 0)) {
        std::cerr << "Error: --quant-scale and --zero-point apply only to INT8 preprocessing\n";
        return 2;
    }
    edge_ai::log(edge_ai::LogLevel::Info,
        "Preprocessing: 256x256, " + std::string(options.rgb ? "RGB" : "BGR") +
        ", " + options.input_type + ", " + options.layout +
        ", scale=" + std::to_string(options.quantization_scale) +
        ", zero-point=" + std::to_string(options.quantization_zero_point));



    struct BackendJob {
        std::string id;
        std::string model;
        std::unique_ptr<edge_ai::IInferenceBackend> backend;
        bool ready = false;
    };
    std::vector<BackendJob> jobs;
    bool failed = false;
    if (options.backend == "auto") {
#ifdef EDGE_AI_HAS_ONNX_RUNTIME
        jobs.push_back({"onnx-cpu", options.model, std::make_unique<edge_ai::OnnxRuntimeBackend>()});
#else
        edge_ai::log(edge_ai::LogLevel::Warning, "onnx-cpu skipped: backend not compiled");
#endif
#ifdef EDGE_AI_HAS_STAI_MPU
        const fs::path npu_model = options.npu_model.empty()
            ? fs::path(options.model).parent_path() / "ssd_mobilenet_v2_fpnlite_10_256_int8_per_tensor.nb"
            : fs::path(options.npu_model);
        std::error_code file_error;
        if (fs::is_regular_file(npu_model, file_error)) {
            jobs.push_back({"stai-npu", npu_model.string(), std::make_unique<edge_ai::StaiMpuBackend>()});
        } else {
            edge_ai::log(edge_ai::LogLevel::Warning, "stai-npu skipped: NBG model unavailable: " + npu_model.string());
            if (!options.npu_model.empty()) failed = true;
        }
#else
        edge_ai::log(edge_ai::LogLevel::Warning, "stai-npu skipped: backend not compiled");
        if (!options.npu_model.empty()) failed = true;
#endif
        edge_ai::log(edge_ai::LogLevel::Warning, "stm32-gpu and stm32-gpu-npu skipped: execution modes not verified");
    } else if (options.backend == "onnx-cpu") {
        jobs.push_back({"onnx-cpu", options.model, std::make_unique<edge_ai::OnnxRuntimeBackend>()});
    } else if (options.backend == "stai-npu") {
        const std::string stai_model = options.npu_model.empty() ? options.model : options.npu_model;
        jobs.push_back({"stai-npu", stai_model, std::make_unique<edge_ai::StaiMpuBackend>()});
    } else {
        std::cerr << "Error: unsupported backend: " << options.backend << "\n";
        return 2;
    }

    for (auto& job : jobs) {
        job.ready = job.backend->initialize(job.model, options.threads);
        if (!job.ready) {
            edge_ai::log(edge_ai::LogLevel::Error, "Backend initialization failed: " + job.id);
            failed = true;
        }
    }
    std::string equivalence = "unverified";
    std::string validation_detail = "No second compatible backend was validated";
    std::size_t validation_images = 0;
    if (jobs.size() == 2 && jobs[0].ready && jobs[1].ready) {
        edge_ai::log(edge_ai::LogLevel::Info, "Validating all output tensors and detections against ONNX CPU");
        const bool matched = validate_backends(*jobs[0].backend, *jobs[1].backend, paths,
                                               preprocess_config, validation_images, validation_detail);
        equivalence = matched ? "matched_on_dataset" : "mismatch_or_validation_error";
        edge_ai::log(matched ? edge_ai::LogLevel::Info : edge_ai::LogLevel::Warning, validation_detail);
        if (!matched) failed = true;
    }

    std::size_t completed = 0;
    for (auto& job : jobs) {
        if (!job.ready) continue;
        edge_ai::BenchmarkEngine engine({options.warmup, options.iterations, options.threads});
        edge_ai::BenchmarkResult result =
            engine.run(*job.backend, paths, preprocess_config, options.mode == "full");
        if (!result.completed || result.images_processed == 0) {
            edge_ai::log(edge_ai::LogLevel::Error, "Benchmark failed for " + job.id);
            failed = true;
            continue;
        }
        edge_ai::ExportMetadata metadata;
        metadata.timestamp = utc_timestamp();
        metadata.model_name = fs::path(job.model).filename().string();
        std::string hash_error;
        metadata.model_sha256 = edge_ai::sha256_file(job.model, hash_error);
        if (!hash_error.empty()) {
            edge_ai::log(edge_ai::LogLevel::Error, "SHA-256 unavailable: " + hash_error);
            failed = true;
        }
        metadata.dataset_name = fs::path(options.dataset).filename().string();
        const auto info = job.backend->getBackendInfo();
        metadata.backend = info.name;
        metadata.execution_device = info.execution_device;
        metadata.runtime_version = info.runtime_version;
        metadata.model_quantization_known = info.input_quantization_known;
        metadata.model_quantization_scale = info.input_quantization_scale;
        metadata.model_quantization_zero_point = info.input_quantization_zero_point;
        metadata.rgb = preprocess_config.rgb;
        metadata.measurement_mode = options.mode;
        metadata.model_equivalence = equivalence;
        metadata.validation_detail = validation_detail;
        metadata.validation_images = validation_images;
        if (job.id == "onnx-cpu") metadata.execution_verification = "cpu_backend";
        metadata.input_width = preprocess_config.width;
        metadata.input_height = preprocess_config.height;
        metadata.input_layout = edge_ai::tensor_layout_name(preprocess_config.layout);
        metadata.input_data_type = edge_ai::tensor_data_type_name(preprocess_config.data_type);
        metadata.quantization_scale = preprocess_config.quantization_scale;
        metadata.quantization_zero_point = preprocess_config.quantization_zero_point;
        metadata.warmup_iterations = options.warmup;
        metadata.benchmark_iterations = options.iterations;
        metadata.thread_count = options.threads;

        const fs::path output = options.backend == "auto" ? fs::path(options.output) / job.id : fs::path(options.output);
        std::string export_error;
        if (!edge_ai::export_results(output.string(), metadata, system_info, result, export_error)) {
            edge_ai::log(edge_ai::LogLevel::Error, "Export failed for " + job.id + ": " + export_error);
            failed = true;
            continue;
        }
        ++completed;
        std::cout << "\n========================================\n";
        std::cout << "Backend: " << metadata.backend << " / " << metadata.execution_device << "\n";
        std::cout << "Model equivalence: " << equivalence << "\n";
        std::cout << "Images processed: " << result.images_processed << "\n";
        std::cout << "Load failures: " << result.load_failures << "\n";
        std::cout << "Average inference: " << result.inference.mean_ms << " ms\n";
        std::cout << "Median inference: " << result.inference.median_ms << " ms\n";
        std::cout << "P95 inference: " << result.inference.p95_ms << " ms\n";
        std::cout << "P99 inference: " << result.inference.p99_ms << " ms\n";
        std::cout << "Inference FPS: " << result.inference_fps << "\n";
        std::cout << "End-to-end FPS: " << result.end_to_end_fps << "\n";
        std::cout << "Output: " << output.string() << "\n";
        std::cout << "========================================\n";
        if (result.load_failures != 0) failed = true;
    }
    for (auto& job : jobs) job.backend->shutdown();
    if (completed == 0) {
        edge_ai::log(edge_ai::LogLevel::Error, "No backend completed successfully");
        return 5;
    }
    return failed ? 7 : 0;
}
