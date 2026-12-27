#include "edge_ai/SsdPostprocessor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace edge_ai {
namespace {

float intersection_over_union(const Detection& a, const Detection& b) {
    const float width = std::max(0.0f, std::min(a.x_max, b.x_max) - std::max(a.x_min, b.x_min));
    const float height = std::max(0.0f, std::min(a.y_max, b.y_max) - std::max(a.y_min, b.y_min));
    const float intersection = width * height;
    const float area_a = std::max(0.0f, a.x_max - a.x_min) * std::max(0.0f, a.y_max - a.y_min);
    const float area_b = std::max(0.0f, b.x_max - b.x_min) * std::max(0.0f, b.y_max - b.y_min);
    const float total = area_a + area_b - intersection;
    return total > 0.0f ? intersection / total : 0.0f;
}

bool valid_shape(const OutputTensor& tensor, std::int64_t rows, std::int64_t columns) {
    if (tensor.shape.size() != 3 || tensor.shape[0] != 1 ||
        tensor.shape[1] != rows || tensor.shape[2] != columns ||
        rows <= 0 || columns <= 0) return false;
    const auto row_count = static_cast<std::size_t>(rows);
    const auto column_count = static_cast<std::size_t>(columns);
    return row_count <= std::numeric_limits<std::size_t>::max() / column_count &&
           tensor.values.size() == row_count * column_count;
}

} // namespace

bool postprocess_ssd(const std::vector<OutputTensor>& outputs,
                     float confidence_threshold, float iou_threshold,
                     std::vector<Detection>& detections, std::string& error) {
    detections.clear();
    if (!std::isfinite(confidence_threshold) || !std::isfinite(iou_threshold) ||
        confidence_threshold < 0.0f || confidence_threshold > 1.0f ||
        iou_threshold < 0.0f || iou_threshold > 1.0f) {
        error = "SSD thresholds must be finite values between zero and one";
        return false;
    }
    if (outputs.size() != 3 || outputs[0].shape.size() != 3) {
        error = "SSD MobileNet V2 requires three output tensors";
        return false;
    }
    const std::int64_t rows = outputs[0].shape[1];
    const std::int64_t classes = outputs[0].shape[2];
    if (classes != 81 || !valid_shape(outputs[0], rows, classes) ||
        !valid_shape(outputs[1], rows, 4) || !valid_shape(outputs[2], rows, 4)) {
        error = "Unexpected SSD MobileNet V2 output shapes";
        return false;
    }
    for (const auto& output : outputs) {
        if (!std::all_of(output.values.begin(), output.values.end(),
                         [](float value) { return std::isfinite(value); })) {
            error = "SSD output contains non-finite values";
            return false;
        }
    }

    std::vector<Detection> candidates;
    const std::size_t count = static_cast<std::size_t>(rows);
    for (std::size_t row = 0; row < count; ++row) {
        const auto first = outputs[0].values.begin() + row * 81;
        const auto best = std::max_element(first + 1, first + 81);
        if (*best <= confidence_threshold) continue;
        const std::size_t offset = row * 4;
        const auto& encoded = outputs[1].values;
        const auto& anchors = outputs[2].values;
        const float width = anchors[offset + 2] - anchors[offset];
        const float height = anchors[offset + 3] - anchors[offset + 1];
        Detection item;
        item.x_min = anchors[offset] + encoded[offset] * width;
        item.y_min = anchors[offset + 1] + encoded[offset + 1] * height;
        item.x_max = anchors[offset + 2] + encoded[offset + 2] * width;
        item.y_max = anchors[offset + 3] + encoded[offset + 3] * height;
        item.confidence = *best;
        item.class_id = static_cast<int>(best - first);
        candidates.push_back(item);
    }
    std::stable_sort(candidates.begin(), candidates.end(),
        [](const Detection& a, const Detection& b) { return a.confidence > b.confidence; });
    for (const auto& candidate : candidates) {
        bool suppressed = false;
        for (const auto& selected : detections) {
            if (intersection_over_union(candidate, selected) > iou_threshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) detections.push_back(candidate);
    }
    return true;
}

} // namespace edge_ai
