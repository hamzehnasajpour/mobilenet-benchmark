#include "edge_ai/ResultsExporter.hpp"
#include "edge_ai/SystemInfo.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace edge_ai {

namespace {
std::string csv_escape(const std::string& value) {
    if (value.find_first_of(",\"\n\r") == std::string::npos) return value;
    std::string escaped = "\"";
    for (char ch : value) {
        if (ch == '"') escaped += "\"\"";
        else escaped += ch;
    }
    escaped += "\"";
    return escaped;
}

std::string json_escape(const std::string& value) {
    std::ostringstream escaped;
    for (unsigned char ch : value) {
        switch (ch) {
            case '"': escaped << "\\\""; break;
            case '\\': escaped << "\\\\"; break;
            case '\b': escaped << "\\b"; break;
            case '\f': escaped << "\\f"; break;
            case '\n': escaped << "\\n"; break;
            case '\r': escaped << "\\r"; break;
            case '\t': escaped << "\\t"; break;
            default:
                if (ch < 0x20) escaped << "\\u" << std::hex << std::setw(4)
                                      << std::setfill('0') << static_cast<unsigned int>(ch)
                                      << std::dec << std::setfill(' ');
                else escaped << static_cast<char>(ch);
        }
    }
    return escaped.str();
}

void write_statistics(std::ostream& out, const BenchmarkStatistics& stats) {
    out << "{\"minimum_ms\":" << stats.minimum_ms
        << ",\"maximum_ms\":" << stats.maximum_ms
        << ",\"mean_ms\":" << stats.mean_ms
        << ",\"median_ms\":" << stats.median_ms
        << ",\"p90_ms\":" << stats.p90_ms
        << ",\"p95_ms\":" << stats.p95_ms
        << ",\"p99_ms\":" << stats.p99_ms
        << ",\"standard_deviation_ms\":" << stats.standard_deviation_ms << "}";
}
}

bool export_results(
    const std::string& output_directory,
    const ExportMetadata& metadata,
    const SystemInfo& system_info,
    const BenchmarkResult& result,
    std::string& error) {

    std::error_code ec;
    std::filesystem::create_directories(output_directory, ec);
    if (ec) {
        error = ec.message();
        return false;
    }

    std::ofstream csv(output_directory + "/benchmark.csv");
    if (!csv) {
        error = "Could not create benchmark.csv";
        return false;
    }
    const std::uint64_t peak_memory = get_process_memory_bytes();
    csv << "timestamp,platform,cpu_model,architecture,backend,execution_device,"
           "runtime_version,measurement_mode,model_equivalence,execution_verification,"
           "model_name,model_sha256,dataset_name,num_images,warmup_iterations,"
           "benchmark_iterations,thread_count,input_width,input_height,input_layout,"
           "input_data_type,quantization_scale,quantization_zero_point,"
           "minimum_inference_ms,max_inference_ms,mean_inference_ms,median_inference_ms,"
           "p90_inference_ms,p95_inference_ms,p99_inference_ms,standard_deviation_ms,"
           "inference_fps,end_to_end_fps,mean_end_to_end_ms,median_end_to_end_ms,"
           "p90_end_to_end_ms,p95_end_to_end_ms,p99_end_to_end_ms,load_failures,peak_ram_bytes\n";
    csv << std::fixed << std::setprecision(6);
    csv << csv_escape(metadata.timestamp) << ","
        << csv_escape(system_info.operating_system) << ","
        << csv_escape(system_info.cpu_model) << ","
        << csv_escape(system_info.architecture) << ","
        << csv_escape(metadata.backend) << ","
        << csv_escape(metadata.execution_device) << ","
        << csv_escape(metadata.runtime_version) << ","
        << csv_escape(metadata.measurement_mode) << ","
        << csv_escape(metadata.model_equivalence) << ","
        << csv_escape(metadata.execution_verification) << ","
        << csv_escape(metadata.model_name) << ","
        << csv_escape(metadata.model_sha256) << ","
        << csv_escape(metadata.dataset_name) << ","
        << result.images_processed << ","
        << metadata.warmup_iterations << ","
        << metadata.benchmark_iterations << ","
        << metadata.thread_count << ","
        << metadata.input_width << ","
        << metadata.input_height << ","
        << csv_escape(metadata.input_layout) << ","
        << csv_escape(metadata.input_data_type) << ","
        << metadata.quantization_scale << ","
        << metadata.quantization_zero_point << ","
        << result.inference.minimum_ms << ","
        << result.inference.maximum_ms << ","
        << result.inference.mean_ms << ","
        << result.inference.median_ms << ","
        << result.inference.p90_ms << ","
        << result.inference.p95_ms << ","
        << result.inference.p99_ms << ","
        << result.inference.standard_deviation_ms << ","
        << result.inference_fps << ","
        << result.end_to_end_fps << ","
        << result.end_to_end.mean_ms << ","
        << result.end_to_end.median_ms << ","
        << result.end_to_end.p90_ms << ","
        << result.end_to_end.p95_ms << ","
        << result.end_to_end.p99_ms << ","
        << result.load_failures << ",";
    if (peak_memory != 0) csv << peak_memory;
    csv << "\n";

    csv << "\nimage_name,load_success,inference_success,preprocessing_ms,inference_ms,"
           "postprocessing_ms,end_to_end_ms,detection_count\n";
    for (const PerImageResult& item : result.per_image) {
        csv << csv_escape(item.image_name) << ","
            << (item.load_success ? "true" : "false") << ","
            << (item.inference_success ? "true" : "false") << ","
            << item.preprocessing_ms << ","
            << item.inference_ms << ","
            << item.postprocessing_ms << ","
            << item.end_to_end_ms << ","
            << item.detections.size() << "\n";
    }

    std::ofstream json(output_directory + "/benchmark.json");
    if (!json) {
        error = "Could not create benchmark.json";
        return false;
    }
    json << std::fixed << std::setprecision(6);
    json << "{\n"
         << "  \"schema_version\":2,\n"
         << "  \"timestamp\":\"" << json_escape(metadata.timestamp) << "\",\n"
         << "  \"platform\":\"" << json_escape(system_info.operating_system) << "\",\n"
         << "  \"cpu_model\":\"" << json_escape(system_info.cpu_model) << "\",\n"
         << "  \"architecture\":\"" << json_escape(system_info.architecture) << "\",\n"
         << "  \"backend\":\"" << json_escape(metadata.backend) << "\",\n"
         << "  \"execution_device\":\"" << json_escape(metadata.execution_device) << "\",\n"
         << "  \"runtime_version\":\"" << json_escape(metadata.runtime_version) << "\",\n"
         << "  \"measurement_mode\":\"" << json_escape(metadata.measurement_mode) << "\",\n"
         << "  \"model_equivalence\":\"" << json_escape(metadata.model_equivalence) << "\",\n"
         << "  \"execution_verification\":\"" << json_escape(metadata.execution_verification) << "\",\n"
         << "  \"validation_detail\":\"" << json_escape(metadata.validation_detail) << "\",\n"
         << "  \"validation_images\":" << metadata.validation_images << ",\n"
         << "  \"validation_absolute_tolerance\":" << metadata.validation_tolerance << ",\n"
         << "  \"preprocessing_validation\":\"unverified\",\n"
         << "  \"model_name\":\"" << json_escape(metadata.model_name) << "\",\n"
         << "  \"model_sha256\":\"" << json_escape(metadata.model_sha256) << "\",\n"
         << "  \"dataset_name\":\"" << json_escape(metadata.dataset_name) << "\",\n"
         << "  \"num_images\":" << result.images_processed << ",\n"
         << "  \"warmup_iterations\":" << metadata.warmup_iterations << ",\n"
         << "  \"benchmark_iterations\":" << metadata.benchmark_iterations << ",\n"
         << "  \"thread_count\":" << metadata.thread_count << ",\n"
         << "  \"input\":{\"width\":" << metadata.input_width
         << ",\"height\":" << metadata.input_height
         << ",\"layout\":\"" << json_escape(metadata.input_layout) << "\""
         << ",\"data_type\":\"" << json_escape(metadata.input_data_type) << "\""
         << ",\"color_order\":\"" << (metadata.rgb ? "RGB" : "BGR") << "\""
         << ",\"quantization_scale\":" << metadata.quantization_scale
         << ",\"quantization_zero_point\":" << metadata.quantization_zero_point << "},\n"
         << "  \"model_input_quantization\":";
    if (metadata.model_quantization_known) {
        json << "{\"scale\":" << metadata.model_quantization_scale
             << ",\"zero_point\":" << metadata.model_quantization_zero_point << "}";
    } else {
        json << "null";
    }
    json << ",\n  \"inference\":";
    write_statistics(json, result.inference);
    json << ",\n  \"preprocessing\":";
    write_statistics(json, result.preprocessing);
    json << ",\n  \"postprocessing\":";
    write_statistics(json, result.postprocessing);
    json << ",\n  \"end_to_end\":";
    write_statistics(json, result.end_to_end);
    json << ",\n"
         << "  \"inference_fps\":" << result.inference_fps << ",\n"
         << "  \"end_to_end_fps\":" << result.end_to_end_fps << ",\n"
         << "  \"load_failures\":" << result.load_failures << ",\n"
         << "  \"peak_ram_bytes\":";
    if (peak_memory != 0) json << peak_memory;
    else json << "null";
    json << ",\n"
         << "  \"peak_ram_scope\":\"process_lifetime_all_initialized_backends\",\n"
         << "  \"process_cpu_utilization_percent\":";
    if (result.process_cpu_percent_available) json << result.process_cpu_percent;
    else json << "null";
    json << ",\n"
         << "  \"process_cpu_utilization_scope\":\"process_one_core_100_percent\",\n"
         << "  \"gpu_utilization_percent\":null,\n"
         << "  \"npu_utilization_percent\":null,\n"
         << "  \"per_image\":[";

    for (std::size_t i = 0; i < result.per_image.size(); ++i) {
        const PerImageResult& item = result.per_image[i];
        if (i > 0) json << ",";
        json << "\n    {\"image_name\":\"" << json_escape(item.image_name)
             << "\",\"load_success\":" << (item.load_success ? "true" : "false")
             << ",\"inference_success\":" << (item.inference_success ? "true" : "false")
             << ",\"preprocessing_ms\":" << item.preprocessing_ms
             << ",\"inference_ms\":" << item.inference_ms
             << ",\"postprocessing_ms\":" << item.postprocessing_ms
             << ",\"end_to_end_ms\":" << item.end_to_end_ms
             << ",\"detections\":[";
        for (std::size_t j = 0; j < item.detections.size(); ++j) {
            if (j > 0) json << ",";
            const Detection& detection = item.detections[j];
            json << "{\"class_id\":" << detection.class_id
                 << ",\"confidence\":" << detection.confidence
                 << ",\"x_min\":" << detection.x_min << ",\"y_min\":" << detection.y_min
                 << ",\"x_max\":" << detection.x_max << ",\"y_max\":" << detection.y_max << "}";
        }
        json << "]}";
    }
    json << "\n  ]\n}\n";
    csv.flush();
    json.flush();
    if (!csv || !json) {
        error = "Failed while writing benchmark results";
        return false;
    }
    return true;
}

} // namespace edge_ai
