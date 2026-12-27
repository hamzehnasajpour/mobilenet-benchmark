#include "edge_ai/Logger.hpp"

#include <iostream>

namespace edge_ai {
namespace {
bool verbose_enabled = false;

const char* level_name(LogLevel level) {
    switch (level) {
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info: return "INFO";
        case LogLevel::Warning: return "WARNING";
        case LogLevel::Error: return "ERROR";
    }
    return "INFO";
}
}

void set_verbose(bool enabled) {
    verbose_enabled = enabled;
}

void log(LogLevel level, const std::string& message) {
    if (level == LogLevel::Debug && !verbose_enabled) return;
    std::ostream& stream = level == LogLevel::Error ? std::cerr : std::cout;
    stream << "[" << level_name(level) << "] " << message << "\n";
}

} // namespace edge_ai
