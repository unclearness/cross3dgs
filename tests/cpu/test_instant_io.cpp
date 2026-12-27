#include "../instant_fixture.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

#include "cross3dgs/instant/run.h"
#include "model.h"

namespace {

using instant_test::Require;

void CheckCameras(const std::filesystem::path& scene_dir) {
    using namespace cross3dgs::instant;
    SceneOptions options;
    options.scene_path = scene_dir;
    glm::mat4 to_viewer(1);
    auto scene = LoadScene(options, &to_viewer);
    Require(scene.train.size() == 8 && scene.test.size() == 2, "unexpected split");
    const auto centered = [](const ViewInfo& view) {
        return view.fx == 100 && view.fy == 102 && view.cx == 64 && view.cy == 40;
    };
    const auto shifted = [](const ViewInfo& view) {
        return view.fx == 120 && view.fy == 108 && view.cx == 60 && view.cy == 42;
    };
    Require(centered(scene.train[0]) && shifted(scene.train[1]) &&
            shifted(scene.test[0]) && shifted(scene.test[1]), "per-camera intrinsics");
    const auto normal = cross3dgs::LoadColmapScene(scene_dir, "images", "sparse/0");
    for (size_t i = 0; i < normal.points.size(); ++i) {
        const float* p = &scene.points_xyz[3 * i];
        const auto q = to_viewer * glm::vec4(p[0], p[1], p[2], 1.0f);
        Require(glm::length(glm::vec3(q) - normal.points[i].position) < 1e-5f,
                "model and viewer coordinate systems differ");
    }
}

cross3dgs::GaussianStateCpu MakeModel(size_t first, size_t count) {
    using namespace cross3dgs::instant::detail;
    std::vector<float> geometry(count * kGeomStride);
    std::vector<uint32_t> rest(count * kRestStride);
    for (size_t i = 0; i < count; ++i) {
        float* g = geometry.data() + kGeomStride * i;
        g[0] = float(first + i);
        g[3] = std::log(3.0f);
        g[4] = std::log(2.0f);
        g[8] = 2;
        g[12] = 0.25f;
        // +7, -1 and -255 with a shared scale of 1/16.
        rest[kRestStride * i + 1] = (30u << 27) | (257u << 18) | (511u << 9) | 7u;
    }
    glm::mat4 transform(2.0f);
    transform[3] = glm::vec4(0, 3, 0, 1);
    return DecodeModel(geometry, rest, transform);
}

void CheckExport(const std::filesystem::path& path) {
    using namespace cross3dgs;
    const auto ply = path / "test.ply";
    const auto checkpoint = path / "test.d3gs";
    constexpr size_t count = 16391;
    SaveGaussianModelChunks(ply, checkpoint, count, MakeModel);
    const auto state = LoadGaussianCheckpoint(checkpoint);
    Require(state.size() == count, "incorrect model length");
    for (size_t i : {size_t{0}, size_t{16383}, size_t{16384}, count - 1}) {
        Require(state.means[i] == glm::vec4(2.0f * i, 3, 0, 0), "position decode");
        Require(state.rotations[i] == glm::vec4(1, 0, 0, 0), "quaternion decode");
        Require(glm::length(state.scales_opacity[i] - glm::vec4(4, 2, 2, 0.75f)) < 1e-6f,
                "scale and opacity decode");
        Require(state.sh_dc[i].x == 0.25f, "SH DC decode");
        Require(std::abs(state.sh_rest[12 * i][3] - 7.0f / 16) < 1e-6f &&
                std::abs(state.sh_rest[12 * i + 1][0] + 1.0f / 16) < 1e-6f &&
                std::abs(state.sh_rest[12 * i + 1][1] + 255.0f / 16) < 1e-6f,
                "signed SH decode");
    }
    SaveGaussianPly(path / "reference.ply", state);
    SaveGaussianCheckpoint(path / "reference.d3gs", state);
    for (const auto* ext : {".ply", ".d3gs"}) {
        std::ifstream a(path / (std::string("test") + ext), std::ios::binary);
        std::ifstream b(path / (std::string("reference") + ext), std::ios::binary);
        Require(std::equal(std::istreambuf_iterator<char>(a), {},
                           std::istreambuf_iterator<char>(b), {}), "chunked output differs");
    }
}

}  // namespace

int main() try {
    instant_test::Workspace temp;
    instant_test::WriteScene(temp.root);
    CheckCameras(temp.root);
    CheckExport(temp.root);
    std::cout << "InstantGS camera and export checks passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
