#ifndef CROSS3DGS_INSTANT_SCENE_H
#define CROSS3DGS_INSTANT_SCENE_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <glm/mat4x4.hpp>

namespace cross3dgs::instant {

// One posed COLMAP pinhole view. COLMAP places the first pixel centre at (0.5, 0.5).
struct ViewInfo {
    std::string name;
    std::filesystem::path image_path;
    std::array<float, 12> world_to_camera{};  // rows of [R | t]
    std::array<float, 3> position{};
    // Pixels at the loaded resolution, in the same convention as
    // cross3dgs::Camera. Each image can have a different calibration.
    float fx = 0.0f, fy = 0.0f;
    float cx = 0.0f, cy = 0.0f;
};

// Image memory. Mapped blocks live in an unlinked temporary file, so the OS
// can write their pages back instead of charging them to the process. iOS
// ends an app by that charge (its footprint), not by its address space.
void* AllocateImageMemory(size_t bytes, bool mapped,
                          const std::filesystem::path& directory);
void FreeImageMemory(void* data, size_t bytes, bool mapped) noexcept;

template <typename T>
struct ImageAllocator {
    using value_type = T;
    using propagate_on_container_copy_assignment = std::true_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;

    ImageAllocator(bool map = false, std::filesystem::path folder = {})
        : mapped(map), directory(std::move(folder)) {}
    template <typename U>
    ImageAllocator(const ImageAllocator<U>& other)
        : mapped(other.mapped), directory(other.directory) {}
    T* allocate(size_t count) {
        if (count > (std::numeric_limits<size_t>::max)() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        if (count == 0) return nullptr;
        return static_cast<T*>(AllocateImageMemory(count * sizeof(T), mapped, directory));
    }
    void deallocate(T* data, size_t count) noexcept {
        if (data) FreeImageMemory(data, count * sizeof(T), mapped);
    }
    // Start each pixel's lifetime without dirtying every mapped page
    // before the decoder or resizer writes it. Heap vectors keep their
    // usual value-initialization semantics.
    template <typename U>
    void construct(U* item) {
        if (mapped && std::is_same_v<U, uint32_t>) {
            ::new (static_cast<void*>(item)) U;
        } else {
            ::new (static_cast<void*>(item)) U();
        }
    }
    template <typename U, typename V>
    void construct(U* item, V&& value) {
        ::new (static_cast<void*>(item)) U(std::forward<V>(value));
    }
    template <typename U>
    bool operator==(const ImageAllocator<U>& other) const {
        return mapped == other.mapped;
    }
    template <typename U>
    bool operator!=(const ImageAllocator<U>& other) const {
        return mapped != other.mapped;
    }

    bool mapped = false;
    std::filesystem::path directory;
};

// A stack of equally sized images, packed 0x00BBGGRR per pixel.
struct ImageStack {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t count = 0;
    std::vector<uint32_t, ImageAllocator<uint32_t>> pixels;

    size_t pixelsPerImage() const {
        return static_cast<size_t>(width) * height;
    }
    const uint32_t* image(size_t index) const {
        return pixels.data() + index * pixelsPerImage();
    }
};

struct SceneOptions {
    std::filesystem::path scene_path;
    std::string image_dir = "images";
    std::string sparse_dir = "sparse/0";
    bool eval = true;  // hold out every 8th view (sorted by name)
    bool map_images = false;  // keep decoded images in mapped temporary files
    std::filesystem::path mapping_directory;  // optional app-private directory
};

struct SceneData {
    uint32_t width = 0;  // full resolution shared by every view
    uint32_t height = 0;
    std::vector<ViewInfo> train;
    std::vector<ViewInfo> test;
    ImageStack train_images;
    ImageStack test_images;
    float extent = 1.0f;  // 1.1 x max train-camera distance from their mean
    std::vector<float> points_xyz;  // 3 per point
    std::vector<float> points_rgb;  // 3 per point, in [0, 1]
};

// If requested, also return the transform to the regular viewer's world.
SceneData LoadScene(const SceneOptions& options, glm::mat4* export_transform = nullptr);

// PyTorch-style antialiased bilinear resize (triangle filter widened by the
// scale factor) of every image to max(1, nearbyint(size / scale)). The result
// uses the same kind of memory as the source.
ImageStack DownscaleStack(const ImageStack& source, uint32_t scale);

// Gaussian parameters in the trainer's storage layout.
//   geom: 12 floats = xyz, opacity logit, log scale xyz, pad, quaternion wxyz
//   dc:   3 floats  = SH DC coefficients
struct InitialGaussians {
    uint32_t count = 0;
    std::vector<float> geom;
    std::vector<float> dc;
};

// Point-cloud initialization (exact 3-NN isotropic scales, opacity 0.2) plus
// the optional 6*16*16 bounding-box face Gaussians, in Morton order.
InitialGaussians BuildInitialGaussians(const SceneData& scene,
                                       bool bbox_faces = true);

void ParallelFor(size_t count, const std::function<void(size_t)>& body);

}  // namespace cross3dgs::instant

#endif  // CROSS3DGS_INSTANT_SCENE_H
