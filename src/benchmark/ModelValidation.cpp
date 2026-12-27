#include "edge_ai/ModelValidation.hpp"
#include "edge_ai/SsdPostprocessor.hpp"

#include <cmath>
#include <sstream>

namespace edge_ai {

bool compare_ssd_outputs(const std::vector<OutputTensor>& reference,
                         const std::vector<OutputTensor>& candidate,
                         float absolute_tolerance, std::string& error) {
    if (!std::isfinite(absolute_tolerance) || absolute_tolerance < 0.0f ||
        reference.size() != candidate.size() || reference.size() != 3) {
        error = "Invalid validation tolerance or output count";
        return false;
    }
    for (std::size_t i = 0; i < reference.size(); ++i) {
        if (reference[i].shape != candidate[i].shape ||
            reference[i].values.size() != candidate[i].values.size()) {
            error = "Output tensor shape mismatch at index " + std::to_string(i);
            return false;
        }
        for (std::size_t j = 0; j < reference[i].values.size(); ++j) {
            const float left = reference[i].values[j];
            const float right = candidate[i].values[j];
            if (!std::isfinite(left) || !std::isfinite(right) ||
                std::abs(left - right) > absolute_tolerance) {
                std::ostringstream message;
                message << "Output " << i << " value " << j << " differs: "
                        << left << " versus " << right << " (absolute tolerance "
                        << absolute_tolerance << ")";
                error = message.str();
                return false;
            }
        }
    }

    std::vector<Detection> expected;
    std::vector<Detection> actual;
    if (!postprocess_ssd(reference, 0.5f, 0.45f, expected, error) ||
        !postprocess_ssd(candidate, 0.5f, 0.45f, actual, error)) return false;
    if (expected.size() != actual.size()) {
        error = "Detection count differs after confidence filtering and NMS";
        return false;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& a = expected[i];
        const auto& b = actual[i];
        if (a.class_id != b.class_id || std::abs(a.confidence - b.confidence) > absolute_tolerance ||
            std::abs(a.x_min - b.x_min) > absolute_tolerance ||
            std::abs(a.y_min - b.y_min) > absolute_tolerance ||
            std::abs(a.x_max - b.x_max) > absolute_tolerance ||
            std::abs(a.y_max - b.y_max) > absolute_tolerance) {
            error = "Detection mismatch at index " + std::to_string(i);
            return false;
        }
    }
    return true;
}

} // namespace edge_ai
