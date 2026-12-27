#include "edge_ai/SystemInfo.hpp"

#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <bcrypt.h>
#else
#include <cstring>
#include <linux/if_alg.h>
#include <sys/socket.h>
#include <sys/sysinfo.h>
#include <time.h>
#include <unistd.h>
#endif

#ifdef EDGE_AI_HAS_OPENSSL
#include <openssl/sha.h>
#endif

namespace edge_ai {

SystemInfo collect_system_info() {
    SystemInfo info;
    info.logical_cpu_cores = static_cast<unsigned int>(std::thread::hardware_concurrency());
#ifdef _WIN32
    info.operating_system = "Windows";
    info.architecture = sizeof(void*) == 8 ? "x86_64" : "x86";
    SYSTEM_INFO native{};
    GetNativeSystemInfo(&native);
    info.logical_cpu_cores = native.dwNumberOfProcessors;
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (GlobalMemoryStatusEx(&memory)) {
        info.total_ram_bytes = memory.ullTotalPhys;
        info.available_ram_bytes = memory.ullAvailPhys;
    }
#else
    info.operating_system = "Linux";
#if defined(__x86_64__)
    info.architecture = "x86_64";
#elif defined(__aarch64__)
    info.architecture = "ARM64";
#else
    info.architecture = "unknown";
#endif
    struct sysinfo system_info {};
    if (sysinfo(&system_info) == 0) {
        info.total_ram_bytes = static_cast<std::uint64_t>(system_info.totalram) * system_info.mem_unit;
        info.available_ram_bytes = static_cast<std::uint64_t>(system_info.freeram) * system_info.mem_unit;
    }
#endif

#ifndef _WIN32
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        if (line.rfind("model name", 0) == 0 || line.rfind("Hardware", 0) == 0) {
            auto separator = line.find(':');
            if (separator != std::string::npos) info.cpu_model = line.substr(separator + 2);
            break;
        }
    }
#else
    info.cpu_model = "Windows CPU";
#endif
    if (info.cpu_model.empty()) info.cpu_model = "unknown";
    info.application_version = "0.1.0";
#ifdef _MSC_VER
    info.compiler_version = "MSVC " + std::to_string(_MSC_VER);
#elif defined(__clang__)
    info.compiler_version = "Clang " __clang_version__;
#elif defined(__GNUC__)
    info.compiler_version = "GCC " + std::to_string(__GNUC__) + "." +
                             std::to_string(__GNUC_MINOR__) + "." +
                             std::to_string(__GNUC_PATCHLEVEL__);
#else
    info.compiler_version = "unknown";
#endif
    return info;
}

std::uint64_t get_process_memory_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
        return counters.PeakWorkingSetSize;
    }
    return 0;
#else
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream fields(line.substr(6));
            std::uint64_t value = 0;
            std::string unit;
            if (fields >> value >> unit) return unit == "kB" ? value * 1024 : value;
            return 0;
        }
    }
    return 0;
#endif
}

double get_process_cpu_seconds() {
#ifdef _WIN32
    FILETIME creation{}, exit{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user)) return -1.0;
    ULARGE_INTEGER kernel_time{}, user_time{};
    kernel_time.LowPart = kernel.dwLowDateTime;
    kernel_time.HighPart = kernel.dwHighDateTime;
    user_time.LowPart = user.dwLowDateTime;
    user_time.HighPart = user.dwHighDateTime;
    return static_cast<double>(kernel_time.QuadPart + user_time.QuadPart) / 10000000.0;
#else
    timespec value{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &value) != 0) return -1.0;
    return static_cast<double>(value.tv_sec) + static_cast<double>(value.tv_nsec) / 1000000000.0;
#endif
}

void print_system_info(const SystemInfo& info) {
    std::cout << "Platform: " << info.operating_system << "\n";
    std::cout << "Architecture: " << info.architecture << "\n";
    std::cout << "CPU: " << info.cpu_model << "\n";
    std::cout << "CPU logical cores: " << info.logical_cpu_cores << "\n";
    std::cout << "Application version: " << info.application_version << "\n";
    std::cout << "Compiler: " << info.compiler_version << "\n";
}

std::string sha256_file(const std::string& path, std::string& error) {
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary);
    if (!file) {
        error = "Could not open model file";
        return "";
    }
    unsigned char digest[32]{};
    char buffer[65536];
#ifdef EDGE_AI_HAS_OPENSSL
    SHA256_CTX context;
    if (SHA256_Init(&context) != 1) {
        error = "SHA-256 initialization failed";
        return "";
    }
    while (file) {
        file.read(buffer, sizeof(buffer));
        std::streamsize count = file.gcount();
        if (count > 0 && SHA256_Update(&context, buffer, static_cast<std::size_t>(count)) != 1) {
            error = "SHA-256 update failed";
            return "";
        }
    }
    if (file.bad()) {
        error = "Could not read model file";
        return "";
    }
    if (SHA256_Final(digest, &context) != 1) {
        error = "SHA-256 finalization failed";
        return "";
    }
#elif defined(_WIN32)
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    ULONG object_size = 0;
    ULONG received = 0;
    if (BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) {
        error = "Could not initialize Windows SHA-256 provider";
        return "";
    }
    if (BCryptGetProperty(algorithm, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&object_size),
                          sizeof(object_size), &received, 0) < 0) {
        BCryptCloseAlgorithmProvider(algorithm, 0);
        error = "Could not determine Windows SHA-256 state size";
        return "";
    }
    std::vector<unsigned char> state(object_size);
    if (BCryptCreateHash(algorithm, &hash, state.data(), object_size, nullptr, 0, 0) < 0) {
        BCryptCloseAlgorithmProvider(algorithm, 0);
        error = "Could not create Windows SHA-256 state";
        return "";
    }
    while (file) {
        file.read(buffer, sizeof(buffer));
        const auto count = file.gcount();
        if (count > 0 && BCryptHashData(hash, reinterpret_cast<PUCHAR>(buffer),
                                       static_cast<ULONG>(count), 0) < 0) {
            error = "Windows SHA-256 update failed";
            break;
        }
    }
    if (file.bad()) error = "Could not read model file";
    if (error.empty() && BCryptFinishHash(hash, digest, sizeof(digest), 0) < 0) {
        error = "Windows SHA-256 finalization failed";
    }
    BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(algorithm, 0);
    if (!error.empty()) return "";
#elif defined(__linux__)
    struct Socket {
        int fd;
        ~Socket() { if (fd >= 0) close(fd); }
    };
    Socket algorithm{socket(AF_ALG, SOCK_SEQPACKET, 0)};
    if (algorithm.fd < 0) {
        error = "Linux SHA-256 socket is unavailable";
        return "";
    }
    sockaddr_alg address{};
    address.salg_family = AF_ALG;
    std::memcpy(address.salg_type, "hash", sizeof("hash"));
    std::memcpy(address.salg_name, "sha256", sizeof("sha256"));
    if (bind(algorithm.fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) {
        error = "Linux SHA-256 algorithm is unavailable";
        return "";
    }
    Socket operation{accept(algorithm.fd, nullptr, nullptr)};
    if (operation.fd < 0) {
        error = "Could not create Linux SHA-256 operation";
        return "";
    }
    while (file) {
        file.read(buffer, sizeof(buffer));
        const auto count = static_cast<std::size_t>(file.gcount());
        std::size_t offset = 0;
        while (offset < count) {
            const auto sent = send(operation.fd, buffer + offset, count - offset, MSG_MORE);
            if (sent <= 0) {
                error = "Linux SHA-256 update failed";
                return "";
            }
            offset += static_cast<std::size_t>(sent);
        }
    }
    if (file.bad()) {
        error = "Could not read model file";
        return "";
    }
    if (send(operation.fd, nullptr, 0, 0) < 0 ||
        read(operation.fd, digest, sizeof(digest)) != sizeof(digest)) {
        error = "Linux SHA-256 finalization failed";
        return "";
    }
#else
    error = "SHA-256 is unavailable on this platform";
    return "";
#endif
    std::ostringstream hex;
    hex << std::hex << std::setfill('0');
    for (unsigned char byte : digest) hex << std::setw(2) << static_cast<unsigned int>(byte);
    return hex.str();
}

} // namespace edge_ai
