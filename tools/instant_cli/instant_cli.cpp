#include "instant_cli.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace cross3dgs::instant {
namespace {

uint32_t Number(std::string_view value) {
    uint32_t number = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, number);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::invalid_argument("expected an unsigned integer, got " + std::string(value));
    }
    return number;
}

float Real(const std::string& value) {
    size_t parsed = 0;
    const float result = std::stof(value, &parsed);
    if (parsed != value.size() || !std::isfinite(result)) {
        throw std::invalid_argument("expected a finite number, got " + value);
    }
    return result;
}

std::vector<uint32_t> List(std::string_view text) {
    std::vector<uint32_t> out;
    while (!text.empty()) {
        const size_t comma = text.find(',');
        out.push_back(Number(text.substr(0, comma)));
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1);
    }
    return out;
}

void Help(bool standalone) {
    if (standalone) {
        std::cout << "cross_3dgs_instant -s SCENE -i IMAGES -m OUTPUT [--eval]\n"
                     "  --iterations N       exclusive end (1000 gives 999 updates)\n"
                     "  --strict_raster      use the original 1/8192 cutoff\n"
                     "  --no_images          score without saving PNGs\n";
    } else {
        std::cout << "cross_3dgs_train --trainer instantgs --dataset-root PATH --scene NAME\n"
                     "  --image-dir NAME --sparse-dir PATH (defaults: images_4, sparse/0)\n"
                     "  --train-iterations N   actual updates (default 999)\n"
                     "  --strict-raster        1/8192 cutoff (default)\n"
                     "  --init-seed N          view sampling seed (default 0)\n"
                     "  --ssim-weight F        DSSIM weight (default 0.65)\n"
                     "  --compact-box-mult F   compact footprint scale (default 0.25)\n"
                     "  --viewer [--viewer-every N] [--viewer-width N]\n"
                     "  --benchmark-json FILE --evaluation-image-dir DIR\n";
    }
    std::cout << "  --output-ply FILE --output-checkpoint FILE\n"
                 "  --gaussian-capacity N --pair-capacity N --submit-interval N\n"
                 "  --stream-train-targets --map-images (POSIX only)\n"
                 "  --no-cooperative-matrix | --subgroup-backward\n"
                 "  --repeat N --profile --verbose --shader-dir DIR\n"
                 "  --speed-mode quality|normal|fast applies only to the standard trainer.\n";
}

}  // namespace

bool SelectInstant(int argc, char** argv) {
    bool selected = false;
    bool instant = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) != "--trainer") continue;
        if (selected || ++i >= argc) {
            throw std::invalid_argument("specify --trainer once with cross3dgs or instantgs");
        }
        const std::string_view name(argv[i]);
        if (name != "instantgs" && name != "cross3dgs") {
            throw std::invalid_argument("--trainer must be cross3dgs or instantgs");
        }
        selected = true;
        instant = name == "instantgs";
    }
    return instant;
}

CommandLine ParseCommandLine(int argc, char** argv, bool standalone) {
    CommandLine command;
    auto& run = command.run;
    auto& scene = run.scene;
    auto& t = run.train;
    run.print_summary = true;
    std::filesystem::path root = "data/360_v2", name = "bicycle";
    std::filesystem::path legacy_output = "out/instant";
    bool no_images = false, updates_set = false, end_set = false;
    if (standalone) {
        t = TrainOptions{};  // The standalone CLI uses an exclusive end iteration.
        scene.eval = false;
        run.legacy_images = true;
    } else {
        scene.image_dir = "images_4";
    }
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        std::replace(key.begin(), key.end(), '_', '-');
        const auto next = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("missing value for " + key);
            return argv[i];
        };
        if (key == "--help" || key == "-h") {
            command.help = true;
            Help(standalone);
            return command;
        }
        if (key == "--trainer" && !standalone) {
            if (next() != "instantgs") throw std::invalid_argument("expected --trainer instantgs");
        } else if (key == "--dataset-root" && !standalone) {
            root = next();
        } else if (key == "--scene" && !standalone) {
            name = next();
        } else if ((key == "-s" || key == "--source-path") && standalone) {
            scene.scene_path = next();
        } else if (key == "-i" || key == "--images" || key == "--image-dir") {
            scene.image_dir = next();
        } else if (key == "--sparse" || key == "--sparse-dir") {
            scene.sparse_dir = next();
        } else if ((key == "-m" || key == "--model-path") && standalone) {
            legacy_output = next();
        } else if (key == "--eval") {
            scene.eval = true;
        } else if (key == "--train-iterations") {
            run.setUpdates(Number(next()));
            updates_set = true;
        } else if (key == "--iterations" && standalone) {
            t.iterations = Number(next());
            end_set = true;
        } else if (key == "--benchmark-json") {
            run.benchmark = next();
        } else if (key == "--evaluation-image-dir" && !standalone) {
            run.images = next();
        } else if (key == "--output-ply") {
            run.ply = next();
        } else if (key == "--output-checkpoint") {
            run.checkpoint = next();
        } else if (key == "--compact-box-mult") {
            t.compact_box_mult = Real(next());
        } else if (key == "--lambda-dssim" || key == "--ssim-weight") {
            t.lambda_dssim = Real(next());
        } else if (key == "--lambda-l2") {
            t.lambda_l2 = Real(next());
        } else if (key == "--capacity" || key == "--gaussian-capacity") {
            t.capacity = Number(next());
        } else if (key == "--pair-capacity") {
            t.pair_capacity = Number(next());
        } else if (key == "--submit-interval") {
            t.submit_interval = Number(next());
        } else if (key == "--batch-sizes") {
            t.batch_sizes = List(next());
        } else if (key == "--batch-size-until-iter") {
            t.batch_size_until_iter = List(next());
        } else if (key == "--res-downscales") {
            t.res_downscales = List(next());
        } else if (key == "--res-downscale-until-iter") {
            t.res_downscale_until_iter = List(next());
        } else if (key == "--sh-degree-iterations") {
            t.sh_degree_iterations = List(next());
        } else if (key == "--sh-degree") {
            const uint32_t degree = Number(next());
            if (degree > 3) throw std::invalid_argument("--sh-degree must be in [0, 3]");
            t.sh_degree_iterations.resize(degree);
        } else if (key == "--strict-raster") {
            t.strict_raster = true;
        } else if (key == "--subgroup-backward") {
            t.subgroup_backward = true;
        } else if (key == "--stream-train-targets") {
            t.stream_targets = true;
        } else if (key == "--map-images") {
            scene.map_images = true;
        } else if (key == "--speed-mode") {
            throw std::invalid_argument("--speed-mode is only available for --trainer cross3dgs");
        } else if (key == "--no-cooperative-matrix") {
            t.cooperative_matrix = false;
        } else if (key == "--no-density-control") {
            t.density_control = false;
        } else if (key == "--no-sample-bbox-faces") {
            t.sample_bbox_faces = false;
        } else if (key == "--profile" || key == "--pass-profiling") {
            t.profile = true;
        } else if (key == "--verbose") {
            t.verbose = true;
        } else if (key == "--shader-dir") {
            t.shader_dir = next();
        } else if (key == "--seed" || key == "--init-seed") {
            t.seed = Number(next());
        } else if (key == "--no-images") {
            no_images = true;
        } else if (key == "--render-train") {
            run.render_train = true;
        } else if (key == "--repeat") {
            run.repeat = Number(next());
        } else if (key == "--viewer" && !standalone) {
            command.viewer = true;
        } else if (key == "--viewer-every" && !standalone) {
            command.viewer_every = Number(next());
        } else if (key == "--viewer-width" && !standalone) {
            command.viewer_width = Number(next());
        } else {
            throw std::invalid_argument("unsupported InstantGS argument " + key);
        }
    }
    if (standalone) {
        if (scene.scene_path.empty() || legacy_output.empty()) {
            throw std::invalid_argument("expected -s SCENE and a non-empty model path");
        }
        if (run.benchmark.empty()) run.benchmark = legacy_output / "results.json";
        if (!no_images) run.images = legacy_output;
    } else {
        scene.scene_path = root / name;
        if (no_images && !run.images.empty()) {
            throw std::invalid_argument("--no-images conflicts with --evaluation-image-dir");
        }
    }
    if (end_set && updates_set) {
        throw std::invalid_argument("choose --iterations or --train-iterations");
    }
    if (!t.cooperative_matrix && t.subgroup_backward) {
        throw std::invalid_argument("choose --no-cooperative-matrix or --subgroup-backward");
    }
    if (!command.viewer_every || !command.viewer_width ||
        t.iterations < 2 || t.iterations > uint32_t(std::numeric_limits<int>::max()) ||
        run.repeat == 0 || t.lambda_dssim < 0.0f || t.lambda_dssim > 1.0f ||
        t.lambda_l2 < 0.0f || t.compact_box_mult <= 0.0f ||
        t.sh_degree_iterations.size() > 3) {
        throw std::invalid_argument("invalid InstantGS options (see --help)");
    }
    return command;
}

int RunStandalone(int argc, char** argv) try {
    const auto command = ParseCommandLine(argc, argv, true);
    if (!command.help) Run(command.run);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
}

}  // namespace cross3dgs::instant
