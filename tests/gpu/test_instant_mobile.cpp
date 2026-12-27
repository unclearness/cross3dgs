// Exercise the actual capture app's C++ worker and viewer without UIKit or
// camera access. Both mobile platforms use the same InstantGS run path.
#include "../instant_fixture.h"

#include <algorithm>
#include <cmath>
#include <future>
#include <iostream>

#include "E2eEngine.h"
#include "cross3dgs/gaussian_forward.h"
#include "cross3dgs/gaussian_state.h"
#include "cross3dgs/gpu/compute_runtime.h"
#include "shader.h"

namespace {

using instant_test::Require;
using cross3dgs_ios::Engine;
using cross3dgs_ios::EngineCallbacks;
using cross3dgs_ios::TrainingRequest;

// Force the playback split on a small model so desktop CI also exercises
// the path used above the storage buffer limit on a phone.
void CheckViewerPages(const std::filesystem::path& root, const std::string& checkpoint) {
    using namespace cross3dgs;
    auto model = LoadGaussianCheckpoint(checkpoint);
    const auto scene = LoadColmapScene(root, "images", "sparse/0");
    for (size_t i = 0; i < model.sh_rest.size(); ++i) {
        model.sh_rest[i] = glm::vec4(0.01f * static_cast<float>(i % 17));
    }
    GaussianForwardConfig config;
    config.width = scene.cameras.front().width;
    config.height = scene.cameras.front().height;
    config.gaussian_capacity = model.size() + 1;
    config.sh_degree = 3;
    config.tile_bin_capacity = 2048;
    config.instantgs_world_scale = glm::length(glm::vec3(scene.dataset_transform[0]));
    const auto render = [&](bool split) {
        config.force_split_sh_rest_storage = split;
        GaussianForwardProgram program(config);
        program.uploadState(model);
        Require(program.downloadState().sh_rest == model.sh_rest, "SH page readback mismatch");
        program.setCamera(scene.cameras.front());
        program.execute();
        Require(program.stats().overflow_count == 0, "viewer overflow");
        return program.downloadColor();
    };
    const auto direct = render(false);
    const auto split = render(true);
    for (size_t i = 0; i < direct.pixels.size(); ++i) {
        Require(std::abs(direct.pixels[i] - split.pixels[i]) < 1e-4f,
                "paged SH colour mismatch");
    }
}

void CheckTraining(const std::filesystem::path& root, bool cancel) {
    auto& engine = Engine::instance();
    const auto output = root / (cancel ? "cancelled" : "finished");
    TrainingRequest request;
    request.instantgs = true;
    request.scene_dir = root.string();
    request.output_dir = output.string();
    request.image_dir = "images";
    request.sparse_dir = "sparse/0";
    request.iterations = 8;
    request.progress_every = 4;
    request.gaussian_capacity = 4096;
    request.pair_capacity = 262144;
    request.density_strategy = "instantgs";
    int last_update = 0, previews = 0;
    bool layout_seen = false;
    cross3dgs_ios::RgbaImage image;
    std::promise<int> finished;
    EngineCallbacks callbacks;
    callbacks.training_preview_layout = [&](const auto& layout) {
        layout_seen = layout.width > 0 && layout.height > 0;
    };
    callbacks.frame = [&](const auto& frame) { image = frame; };
    callbacks.progress = [&](int i, int total, float loss, double t) {
        Require(total == 8 && i == last_update + 4, "incorrect progress");
        Require(layout_seen && std::isfinite(loss) && t > 0, "invalid preview");
        Require(!image.pixels.empty(), "missing preview frame");
        ++previews;
        last_update = i;
        if (cancel) engine.requestStop();
    };
    callbacks.finished = [&](int code, const std::string& message, const std::string&) {
        std::cout << message << '\n';
        finished.set_value(code);
    };
    engine.setCallbacks(callbacks);
    Require(engine.startTraining(request), "app rejected InstantGS");
    const int code = finished.get_future().get();
    Require(!engine.isRunning(), "training still running");
    if (cancel) {
        engine.setCallbacks({});
        Require(code == 1 && previews == 1, "cancel did not stop training");
        Require(!std::filesystem::exists(output / "bench.json"), "published cancelled run");
        return;
    }
    Require(code == 0 && previews == 2, "mobile training did not finish");
    for (const auto* file : {"splat.ply", "checkpoint.d3gs", "bench.json",
                             "render/view_000.png", "target/view_001.png"}) {
        Require(std::filesystem::file_size(output / file) > 0, file);
    }
    const auto checkpoint = (output / "checkpoint.d3gs").string();
    Require(engine.prepareViewer(root.string(), "images", "sparse/0", checkpoint,
                                 "frame_0.png", "", "", 3, true), "viewer rejected model");
    image = {};
    Require(engine.renderOrbit(0, 0, 1, 0, 0, 128, 80), "orbit render failed");
    engine.setCallbacks({});
    engine.releaseViewer();
    Require(!engine.renderOrbit(0, 0, 1, 0, 0, 128, 80), "released viewer still active");
    CheckViewerPages(root, checkpoint);
    const auto direct = cross3dgs::LoadImageRgbaF32(output / "render/view_000.png");
    Require(image.width == direct.width && image.height == direct.height &&
            image.pixels.size() == direct.pixels.size(), "unexpected viewer resolution");
    double error = 0.0, signal = 0.0;
    for (size_t i = 0; i < image.pixels.size(); ++i) {
        if (i % 4 == 3) continue;
        const double v = image.pixels[i] / 255.0;
        error += std::abs(v - direct.pixels[i]);
        signal += direct.pixels[i];
    }
    Require(signal > 0.0 && error < 0.3 * signal, "viewer and training renders disagree");
}

}  // namespace

int main() try {
    if (!cross3dgs::instant::detail::SupportedSubgroup(
                cross3dgs::gpu::ComputeRuntime().deviceCaps().subgroup_size)) {
        return 77;
    }
    instant_test::Workspace temp;
    instant_test::WriteScene(temp.root);
    CheckTraining(temp.root, true);
    CheckTraining(temp.root, false);
    std::cout << "InstantGS mobile training and viewing passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
