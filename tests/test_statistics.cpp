#include "edge_ai/Benchmark.hpp"

#include <cmath>
#include <iostream>
#include <vector>

class TestBackend : public edge_ai::IInferenceBackend {
public:
    bool initialize(const std::string&, std::size_t) override { return true; }
    edge_ai::InferenceResult infer(const edge_ai::Tensor&) override {
        return {true, "", {}};
    }
    edge_ai::BackendInfo getBackendInfo() const override { return {}; }
    void shutdown() override {}
};

int main() {
    edge_ai::BenchmarkStatistics stats =
        edge_ai::calculate_statistics(std::vector<double>{1.0, 2.0, 3.0, 4.0});
    if (std::abs(stats.mean_ms - 2.5) >= 1e-9 ||
        std::abs(stats.median_ms - 2.5) >= 1e-9 ||
        std::abs(stats.minimum_ms - 1.0) >= 1e-9 ||
        std::abs(stats.maximum_ms - 4.0) >= 1e-9) {
        std::cerr << "Statistics calculation failed\n";
        return 1;
    }

    TestBackend backend;
    edge_ai::BenchmarkEngine engine({1, 1, 1});
    const auto result = engine.run(
        backend, {"edge-ai-nonexistent-test-image.jpg"}, edge_ai::PreprocessConfig{}, false);
    if (result.completed || result.images_processed != 0) {
        std::cerr << "Missing image incorrectly produced a successful result\n";
        return 1;
    }
    return 0;
}
