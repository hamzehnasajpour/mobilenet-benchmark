#pragma once

#include "edge_ai/IInferenceBackend.hpp"

#include <string>
#include <vector>

namespace edge_ai {

bool postprocess_ssd(const std::vector<OutputTensor>& outputs,
                     float confidence_threshold, float iou_threshold,
                     std::vector<Detection>& detections, std::string& error);

} // namespace edge_ai
