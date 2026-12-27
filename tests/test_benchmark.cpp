#include "edge_ai/Benchmark.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>

class TestBackend : public edge_ai::IInferenceBackend {
public:
    std::size_t calls = 0;
    bool initialize(const std::string&, std::size_t) override { return true; }
    edge_ai::InferenceResult infer(const edge_ai::Tensor&) override {
        ++calls;
        std::vector<edge_ai::OutputTensor> outputs(3);
        outputs[0].shape = {1, 1, 81};
        outputs[0].values.resize(81);
        outputs[0].values[1] = 0.9f;
        outputs[1].shape = {1, 1, 4};
        outputs[1].values = {0, 0, 0, 0};
        outputs[2].shape = {1, 1, 4};
        outputs[2].values = {0, 0, 1, 1};
        return {true, "", std::move(outputs)};
    }
    edge_ai::BackendInfo getBackendInfo() const override { return {}; }
    void shutdown() override {}
};

int main(int argc, char** argv) {
    if (argc != 2 || !cv::imwrite(argv[1], cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 0)))) return 1;
    TestBackend backend;
    edge_ai::BenchmarkEngine engine({2, 3, 1});
    const auto result = engine.run(backend, {argv[1]}, edge_ai::PreprocessConfig{}, true);
    if (!result.completed || result.images_processed != 1 || backend.calls != 5 ||
        result.per_image.size() != 1 || result.per_image[0].detections.size() != 1 ||
        result.end_to_end.mean_ms < result.inference.mean_ms) {
        std::cerr << "Benchmark did not run one full pipeline per measured iteration\n";
        return 1;
    }
    TestBackend zero_backend;
    edge_ai::BenchmarkEngine zero_engine({0, 0, 1});
    if (zero_engine.run(zero_backend, {argv[1]}, edge_ai::PreprocessConfig{}, true).completed ||
        zero_backend.calls != 0) {
        std::cerr << "Zero-iteration benchmark was accepted\n";
        return 1;
    }
    return 0;
}
