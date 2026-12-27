#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>

#include "cross3dgs/dataset.h"

namespace instant_test {

inline void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

struct Workspace {
    std::filesystem::path root;
    Workspace() {
        root = std::filesystem::temp_directory_path() /
               ("cross3dgs-instant-" + std::to_string(std::random_device{}()));
        Require(std::filesystem::create_directory(root), "could not create test workspace");
    }
    Workspace(const Workspace&) = delete;
    ~Workspace() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }
};

template <class T>
void Write(std::ofstream& stream, const T& value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

// Non-sequential IDs and alternating PINHOLE intrinsics. The loaded
// frames are half the calibrated size. Images 0 and 8 are held out.
inline void WriteScene(const std::filesystem::path& path) {
    const auto sparse = path / "sparse" / "0";
    std::filesystem::create_directories(sparse);
    std::filesystem::create_directories(path / "images");
    std::ofstream cameras(sparse / "cameras.bin", std::ios::binary);
    Write(cameras, uint64_t{2});
    for (uint32_t id : {37u, 19u}) {
        Write(cameras, id);
        Write(cameras, int32_t{1});
        Write(cameras, uint64_t{256});
        Write(cameras, uint64_t{160});
        Write(cameras, id == 19 ? std::array<double, 4>{200, 204, 128, 80} :
                                  std::array<double, 4>{240, 216, 120, 84});
    }
    std::ofstream views(sparse / "images.bin", std::ios::binary);
    Write(views, uint64_t{10});
    for (int i = 9; i >= 0; --i) {
        const std::string name = "frame_" + std::to_string(i) + ".png";
        Write(views, uint32_t(100 - i));
        Write(views, std::array<double, 7>{1, 0, 0, 0, 0.04 * (i - 5), 0, 0});
        Write(views, i % 2 ? 19u : 37u);
        views.write(name.c_str(), static_cast<std::streamsize>(name.size() + 1));
        Write(views, uint64_t{0});
        cross3dgs::FloatImage image{128, 80, 4, std::vector<float>(128 * 80 * 4, 1.0f)};
        for (size_t p = 0; p < 128 * 80; ++p) {
            image.pixels[4 * p] = float(p % 128) / 128.0f;
            image.pixels[4 * p + 1] = float(p / 128) / 80.0f;
            image.pixels[4 * p + 2] = float(i) / 10.0f;
        }
        cross3dgs::SaveImagePng(path / "images" / name, image);
    }
    std::ofstream points(sparse / "points3D.bin", std::ios::binary);
    Write(points, uint64_t{20});
    for (uint64_t i = 0; i < 20; ++i) {
        Write(points, i + 1);
        Write(points, std::array<double, 3>{0.18 * double(i % 5) - 0.36,
                                            0.14 * double(i / 5) - 0.21,
                                            2.0 + double(i % 3) * 0.05});
        Write(points, std::array<uint8_t, 3>{180, 130, 70});
        Write(points, 0.0);
        Write(points, uint64_t{0});
    }
    Require(cameras && views && points, "could not write synthetic COLMAP data");
}

}  // namespace instant_test
