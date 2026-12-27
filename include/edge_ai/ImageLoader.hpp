#pragma once

#include "edge_ai/Image.hpp"

#include <string>

namespace edge_ai {

bool load_image(const std::string& path, Image& output, std::string& error);
bool has_supported_image_extension(const std::string& path);

} // namespace edge_ai
