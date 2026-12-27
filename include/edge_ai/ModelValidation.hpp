#pragma once

#include "edge_ai/IInferenceBackend.hpp"

#include <string>
#include <vector>

namespace edge_ai {

bool compare_ssd_outputs(const std::vector<OutputTensor>& reference,
                         const std::vector<OutputTensor>& candidate,
                         float absolute_tolerance, std::string& error);

} // namespace edge_ai
