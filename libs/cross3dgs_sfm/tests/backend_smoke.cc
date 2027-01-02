// On-device test of the same C ABI that the capture apps call. Accepts an
// existing directory of overlapping images. Always use a new output directory.
#include "cross3dgs_sfm.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace {
struct State {
  std::atomic<unsigned> stages{0};
  std::atomic<bool> invalid{false};
  std::atomic<int> match_features{0};
};

void Log(const char* message, void* user) {
  auto& state = *static_cast<State*>(user);
  if (std::strstr(message, "pairs with up to 2048 features")) state.match_features = 2048;
  if (std::strstr(message, "pairs with up to 4096 features")) state.match_features = 4096;
  std::puts(message);
  std::fflush(stdout);
}

void Preview(const cross3dgs_sfm_preview* frame, void* user) {
  auto& state = *static_cast<State*>(user);
  if (!frame->rgba || !frame->caption || frame->width != 320 ||
      frame->height != 240 || frame->stage < 1 || frame->stage > 4) {
    state.invalid = true;
    return;
  }
  state.stages.fetch_or(1u << frame->stage);
}
}  // namespace

int main(int argc, char** argv) {
  if ((argc != 4 && argc != 5) ||
      (std::strcmp(argv[1], "flashsfm") && std::strcmp(argv[1], "colmap")) ||
      (argc == 5 && (std::strcmp(argv[1], "flashsfm") ||
                     (std::strcmp(argv[4], "fastest") && std::strcmp(argv[4], "fine"))))) {
    std::fputs("Usage: backend_smoke colmap|flashsfm IMAGES NEW_WORKSPACE [fastest|fine]\n", stderr);
    return 1;
  }
  int engine = std::strcmp(argv[1], "colmap") == 0 ? CROSS3DGS_SFM_BACKEND_COLMAP
                                                  : CROSS3DGS_SFM_BACKEND_FLASHSFM;
  if (!cross3dgs_sfm_has_backend(engine) || cross3dgs_sfm_has_backend(42)) return 2;
  if (cross3dgs_sfm_run_backend(42, nullptr, nullptr, nullptr, nullptr,
                               0, 0, 1, nullptr, nullptr) != CROSS3DGS_SFM_FAILED) return 3;
  const std::filesystem::path root(argv[3]);
  if (std::filesystem::exists(root)) {
    std::fputs("Use a new workspace\n", stderr);
    return 4;
  }
  State state;
  cross3dgs_sfm_set_seed(0);
  cross3dgs_sfm_set_threads(2, 2, 2);
  cross3dgs_sfm_set_preview(Preview, &state, 320, 240);
  const int preset = argc == 5 && !std::strcmp(argv[4], "fine")
                         ? CROSS3DGS_SFM_PRESET_FINE : CROSS3DGS_SFM_PRESET_FASTEST;
  if (engine == CROSS3DGS_SFM_BACKEND_FLASHSFM &&
      cross3dgs_sfm_run_with_preset(engine, -1, argv[2], argv[3], nullptr, "PINHOLE",
                                   0, CROSS3DGS_SFM_MATCHING_AUTO, 1, Log, &state)
          != CROSS3DGS_SFM_FAILED) return 7;
  const int code = argc == 5
      ? cross3dgs_sfm_run_with_preset(engine, preset, argv[2], argv[3], nullptr, "PINHOLE",
                                     0, CROSS3DGS_SFM_MATCHING_AUTO, 1, Log, &state)
      : cross3dgs_sfm_run_backend(engine, argv[2], argv[3], nullptr, "PINHOLE",
                                 0, CROSS3DGS_SFM_MATCHING_AUTO, 1, Log, &state);
  cross3dgs_sfm_set_preview(nullptr, nullptr, 0, 0);
  std::printf("backend=%s exit=%d preview_mask=%u\n", argv[1], code, state.stages.load());
  if (code != 0 || state.invalid || !(state.stages & (1u << CROSS3DGS_SFM_STAGE_DONE))) return 5;
  if (engine == CROSS3DGS_SFM_BACKEND_FLASHSFM && state.match_features != preset) return 8;
  for (const char* file : {"cameras.bin", "images.bin", "points3D.bin"}) {
    std::ifstream stream(root / "sparse" / "0" / file, std::ios::binary);
    uint64_t count = 0;
    if (!stream.read(reinterpret_cast<char*>(&count), sizeof(count)) || !count) return 6;
    std::printf("%s: %llu\n", file, static_cast<unsigned long long>(count));
  }
  return 0;
}
