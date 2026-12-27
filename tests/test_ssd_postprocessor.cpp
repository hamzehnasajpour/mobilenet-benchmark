#include "edge_ai/SsdPostprocessor.hpp"
#include "edge_ai/ModelValidation.hpp"

#include <cmath>
#include <iostream>

namespace {
bool near(float a, float b) {
    return std::abs(a - b) < 1e-5f;
}
}

int main() {
    std::vector<edge_ai::OutputTensor> outputs(3);
    outputs[0].shape = {1, 3, 81};
    outputs[0].values.resize(3 * 81);
    outputs[0].values[1] = 0.9f;
    outputs[0].values[81 + 2] = 0.8f;
    outputs[0].values[162 + 3] = 0.7f;
    outputs[1].shape = {1, 3, 4};
    outputs[1].values = {0.1f, 0.1f, -0.1f, -0.1f,
                         0.1f, 0.1f, -0.1f, -0.1f,
                         0.0f, 0.0f, 0.0f, 0.0f};
    outputs[2].shape = {1, 3, 4};
    outputs[2].values = {0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3};
    std::vector<edge_ai::Detection> detections;
    std::string error;
    if (!edge_ai::postprocess_ssd(outputs, 0.5f, 0.45f, detections, error) ||
        detections.size() != 2 || detections[0].class_id != 1 ||
        !near(detections[0].x_min, 0.1f) || !near(detections[0].x_max, 0.9f) ||
        detections[1].class_id != 3) {
        std::cerr << "SSD decoding or suppression failed: " << error << "\n";
        return 1;
    }
    if (!edge_ai::postprocess_ssd(outputs, 0.95f, 0.45f, detections, error) || !detections.empty()) {
        std::cerr << "SSD confidence filtering failed\n";
        return 1;
    }
    auto other = outputs;
    if (!edge_ai::compare_ssd_outputs(outputs, other, 0.05f, error)) {
        std::cerr << "Identical outputs did not validate: " << error << "\n";
        return 1;
    }
    other[0].values[1] += 0.1f;
    if (edge_ai::compare_ssd_outputs(outputs, other, 0.05f, error)) {
        std::cerr << "Differing outputs incorrectly validated\n";
        return 1;
    }
    outputs[1].shape[2] = 5;
    if (edge_ai::postprocess_ssd(outputs, 0.5f, 0.45f, detections, error)) {
        std::cerr << "Invalid SSD tensor shape accepted\n";
        return 1;
    }
    return 0;
}
