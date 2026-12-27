#pragma once

#include <cstdint>
#include <string>

namespace edge_ai {

struct SystemInfo {
    std::string operating_system;
    std::string architecture;
    std::string cpu_model;
    unsigned int physical_cpu_cores = 0;
    unsigned int logical_cpu_cores = 0;
    double cpu_frequency_mhz = 0.0;
    std::uint64_t total_ram_bytes = 0;
    std::uint64_t available_ram_bytes = 0;
    std::string application_version;
    std::string compiler_version;
};

SystemInfo collect_system_info();
std::uint64_t get_process_memory_bytes();
double get_process_cpu_seconds();
std::string sha256_file(const std::string& path, std::string& error);
void print_system_info(const SystemInfo& info);

} // namespace edge_ai
