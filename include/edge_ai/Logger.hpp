#pragma once

#include <string>

namespace edge_ai {

enum class LogLevel { Debug, Info, Warning, Error };

void set_verbose(bool enabled);
void log(LogLevel level, const std::string& message);

} // namespace edge_ai
