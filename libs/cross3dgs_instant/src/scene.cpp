#include "cross3dgs/instant/scene.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <thread>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <glm/glm.hpp>
#include <stb_image.h>

#include "cross3dgs/dataset.h"

namespace cross3dgs::instant {

void* AllocateImageMemory(size_t bytes, bool mapped,
                          const std::filesystem::path& directory) {
    if (!mapped) {
        return ::operator new(bytes);
    }
#ifdef _WIN32
    (void)directory;
    throw std::runtime_error("mapped images are not supported on Windows");
#else
    if (bytes > static_cast<size_t>((std::numeric_limits<off_t>::max)())) {
        throw std::bad_array_new_length();
    }
    const auto temp = directory.empty() ? std::filesystem::temp_directory_path() : directory;
    std::string path = (temp / "cross3dgs_images_XXXXXX").string();
    const int fd = mkstemp(path.data());
    if (fd < 0) {
        throw std::runtime_error("cannot create " + path);
    }
    if (unlink(path.c_str()) != 0) {
        close(fd);
        throw std::runtime_error("cannot unlink temporary image file " + path);
    }
    // Reserve the blocks now. Running out of disk space while writing to
    // a sparse mapping would raise SIGBUS instead of an error.
#ifdef __APPLE__
    fstore_t store{};
    store.fst_flags = F_ALLOCATEALL;
    store.fst_posmode = F_PEOFPOSMODE;
    store.fst_length = static_cast<off_t>(bytes);
    const bool reserved = fcntl(fd, F_PREALLOCATE, &store) != -1 &&
                          ftruncate(fd, static_cast<off_t>(bytes)) == 0;
#else
    const bool reserved =
            posix_fallocate(fd, 0, static_cast<off_t>(bytes)) == 0;
#endif
    void* data = reserved ? mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                 MAP_SHARED, fd, 0)
                          : MAP_FAILED;
    close(fd);
    if (data == MAP_FAILED) {
        throw std::runtime_error("cannot map " + std::to_string(bytes) +
                                 " bytes of temporary image storage");
    }
    return data;
#endif
}

void FreeImageMemory(void* data, size_t bytes, bool mapped) noexcept {
    if (!mapped) {
        ::operator delete(data);
        return;
    }
#ifndef _WIN32
    munmap(data, bytes);
#else
    (void)bytes;
#endif
}

void ParallelFor(size_t count, const std::function<void(size_t)>& body) {
    if (count == 0) {
        return;
    }
    const size_t workers = std::min<size_t>(
            count, std::max(1u, std::thread::hardware_concurrency()));
    std::atomic<size_t> next{0};
    std::mutex error_mutex;
    std::exception_ptr error;
    const auto run = [&]() {
        for (;;) {
            const size_t index = next.fetch_add(1);
            if (index >= count) {
                return;
            }
            try {
                body(index);
            } catch (...) {
                const std::lock_guard<std::mutex> lock(error_mutex);
                if (!error) {
                    error = std::current_exception();
                }
                next.store(count);
                return;
            }
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(workers - 1);
    for (size_t i = 1; i < workers; i++) {
        threads.emplace_back(run);
    }
    run();
    for (std::thread& thread : threads) {
        thread.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

namespace {

ViewInfo MakeView(const Camera& camera) {
    if (camera.model != CameraModel::Pinhole) {
        throw std::runtime_error(
                "InstantGS port supports only pinhole COLMAP cameras: " +
                camera.image_name);
    }
    ViewInfo view;
    view.name = camera.image_name;
    view.image_path = camera.image_path;
    const glm::mat4& m = camera.world_to_camera;  // column-major
    for (int row = 0; row < 3; row++) {
        for (int column = 0; column < 4; column++) {
            view.world_to_camera[static_cast<size_t>(row * 4 + column)] =
                    m[column][row];
        }
    }
    const glm::dmat3 rotation(camera.world_to_camera);
    const glm::dvec3 translation(camera.world_to_camera[3]);
    const glm::dvec3 centre = -(glm::transpose(rotation) * translation);
    view.position = {static_cast<float>(centre.x),
                     static_cast<float>(centre.y),
                     static_cast<float>(centre.z)};
    view.fx = camera.fx;
    view.fy = camera.fy;
    view.cx = camera.cx;
    view.cy = camera.cy;
    return view;
}

ImageStack LoadStack(const std::vector<ViewInfo>& views, uint32_t width,
                     uint32_t height, const SceneOptions& options) {
    ImageStack stack;
    stack.pixels = decltype(stack.pixels)(
            ImageAllocator<uint32_t>(options.map_images, options.mapping_directory));
    stack.width = width;
    stack.height = height;
    stack.count = static_cast<uint32_t>(views.size());
    stack.pixels.resize(stack.pixelsPerImage() * views.size());
    ParallelFor(views.size(), [&](size_t index) {
        int w = 0;
        int h = 0;
        int channels = 0;
        stbi_uc* data = stbi_load(views[index].image_path.string().c_str(),
                                  &w, &h, &channels, 3);
        if (data == nullptr) {
            throw std::runtime_error("cannot load image " +
                                     views[index].image_path.string());
        }
        if (static_cast<uint32_t>(w) != width ||
            static_cast<uint32_t>(h) != height) {
            stbi_image_free(data);
            throw std::runtime_error(
                    "InstantGS port needs equally sized images: " +
                    views[index].image_path.string());
        }
        uint32_t* out = stack.pixels.data() + index * stack.pixelsPerImage();
        const size_t pixels = stack.pixelsPerImage();
        for (size_t p = 0; p < pixels; p++) {
            out[p] = static_cast<uint32_t>(data[3 * p]) |
                     (static_cast<uint32_t>(data[3 * p + 1]) << 8) |
                     (static_cast<uint32_t>(data[3 * p + 2]) << 16);
        }
        stbi_image_free(data);
    });
    return stack;
}

struct ResizeTaps {
    std::vector<int> first;
    std::vector<int> size;
    std::vector<float> weights;  // max_size per output sample
    int max_size = 0;
};

// torch.nn.functional.interpolate(mode="bilinear", antialias=True,
// align_corners=False) index/weight computation.
ResizeTaps MakeTaps(uint32_t input, uint32_t output) {
    const double scale = static_cast<double>(input) / output;
    const double support = scale >= 1.0 ? scale : 1.0;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    ResizeTaps taps;
    taps.max_size = static_cast<int>(std::ceil(support)) * 2 + 1;
    taps.first.resize(output);
    taps.size.resize(output);
    taps.weights.assign(static_cast<size_t>(output) * taps.max_size, 0.0f);
    for (uint32_t i = 0; i < output; i++) {
        const double center = scale * (i + 0.5);
        const int xmin = std::max(
                static_cast<int>(center - support + 0.5), 0);
        const int xsize = std::min(static_cast<int>(center + support + 0.5),
                                   static_cast<int>(input)) -
                          xmin;
        double total = 0.0;
        std::vector<double> w(static_cast<size_t>(std::max(xsize, 0)));
        for (int j = 0; j < xsize; j++) {
            const double x = (j + xmin - center + 0.5) * invscale;
            w[static_cast<size_t>(j)] = std::max(0.0, 1.0 - std::abs(x));
            total += w[static_cast<size_t>(j)];
        }
        taps.first[i] = xmin;
        taps.size[i] = xsize;
        for (int j = 0; j < xsize; j++) {
            taps.weights[static_cast<size_t>(i) * taps.max_size + j] =
                    static_cast<float>(total > 0.0
                                               ? w[static_cast<size_t>(j)] /
                                                         total
                                               : 0.0);
        }
    }
    return taps;
}

uint32_t ScaledSize(uint32_t size, uint32_t scale) {
    return static_cast<uint32_t>(std::max(
            1.0, std::nearbyint(static_cast<double>(size) / scale)));
}

uint64_t Part1By2(uint64_t v) {
    v &= 0x1fffffull;
    v = (v | (v << 32)) & 0x1f00000000ffffull;
    v = (v | (v << 16)) & 0x1f0000ff0000ffull;
    v = (v | (v << 8)) & 0x100f00f00f00f00full;
    v = (v | (v << 4)) & 0x10c30c30c30c30c3ull;
    v = (v | (v << 2)) & 0x1249249249249249ull;
    return v;
}

// Exact k=3 nearest-neighbour mean squared distance with a k-d tree.
class KdTree {
public:
    explicit KdTree(const std::vector<float>& xyz)
        : m_xyz(xyz), m_order(xyz.size() / 3) {
        std::iota(m_order.begin(), m_order.end(), 0u);
        m_nodes.reserve(m_order.size() / 4 + 16);
        build(0, static_cast<uint32_t>(m_order.size()));
    }

    float meanSquaredDistance3(uint32_t query) const {
        float best[3] = {INFINITY, INFINITY, INFINITY};
        search(0, query, best);
        return (best[0] + best[1] + best[2]) / 3.0f;
    }

private:
    struct Node {
        uint32_t begin = 0;
        uint32_t end = 0;
        int32_t left = -1;
        int32_t right = -1;
        int axis = 0;
        float split = 0.0f;
    };

    int32_t build(uint32_t begin, uint32_t end) {
        const int32_t id = static_cast<int32_t>(m_nodes.size());
        m_nodes.push_back({begin, end, -1, -1, 0, 0.0f});
        if (end - begin <= 12) {
            return id;
        }
        float lo[3] = {INFINITY, INFINITY, INFINITY};
        float hi[3] = {-INFINITY, -INFINITY, -INFINITY};
        for (uint32_t i = begin; i < end; i++) {
            for (int a = 0; a < 3; a++) {
                const float v = m_xyz[3 * static_cast<size_t>(m_order[i]) + a];
                lo[a] = std::min(lo[a], v);
                hi[a] = std::max(hi[a], v);
            }
        }
        int axis = 0;
        for (int a = 1; a < 3; a++) {
            if (hi[a] - lo[a] > hi[axis] - lo[axis]) {
                axis = a;
            }
        }
        if (!(hi[axis] > lo[axis])) {
            return id;  // all points coincide: keep as a leaf
        }
        const uint32_t middle = begin + (end - begin) / 2;
        std::nth_element(
                m_order.begin() + begin, m_order.begin() + middle,
                m_order.begin() + end, [&](uint32_t a, uint32_t b) {
                    return m_xyz[3 * static_cast<size_t>(a) + axis] <
                           m_xyz[3 * static_cast<size_t>(b) + axis];
                });
        const float split =
                m_xyz[3 * static_cast<size_t>(m_order[middle]) + axis];
        const int32_t left = build(begin, middle);
        const int32_t right = build(middle, end);
        Node& node = m_nodes[static_cast<size_t>(id)];
        node.axis = axis;
        node.split = split;
        node.left = left;
        node.right = right;
        return id;
    }

    void search(int32_t id, uint32_t query, float best[3]) const {
        const Node& node = m_nodes[static_cast<size_t>(id)];
        const float* q = &m_xyz[3 * static_cast<size_t>(query)];
        if (node.left < 0) {
            for (uint32_t i = node.begin; i < node.end; i++) {
                const uint32_t other = m_order[i];
                if (other == query) {
                    continue;
                }
                const float* p = &m_xyz[3 * static_cast<size_t>(other)];
                const float dx = p[0] - q[0];
                const float dy = p[1] - q[1];
                const float dz = p[2] - q[2];
                float d = dx * dx + dy * dy + dz * dz;
                for (int k = 0; k < 3; k++) {
                    if (d < best[k]) {
                        std::swap(d, best[k]);
                    }
                }
            }
            return;
        }
        const float delta = q[node.axis] - node.split;
        const int32_t near_child = delta < 0.0f ? node.left : node.right;
        const int32_t far_child = delta < 0.0f ? node.right : node.left;
        search(near_child, query, best);
        if (delta * delta < best[2]) {
            search(far_child, query, best);
        }
    }

    const std::vector<float>& m_xyz;
    std::vector<uint32_t> m_order;
    std::vector<Node> m_nodes;
};

}  // namespace

SceneData LoadScene(const SceneOptions& options, glm::mat4* export_transform) {
    Scene colmap = LoadColmapScene(options.scene_path, options.image_dir,
                                    options.sparse_dir, 8, /*normalize_world=*/false);
    if (colmap.cameras.empty()) {
        throw std::runtime_error("scene has no cameras");
    }
    SceneData scene;
    scene.width = colmap.cameras.front().width;
    scene.height = colmap.cameras.front().height;
    for (const Camera& camera : colmap.cameras) {
        if (camera.width != scene.width || camera.height != scene.height) {
            throw std::runtime_error(
                    "InstantGS port needs equally sized images");
        }
        const bool held_out = options.eval && camera.validation;
        (held_out ? scene.test : scene.train).push_back(MakeView(camera));
    }
    if (scene.train.empty()) {
        throw std::runtime_error("scene has no training views");
    }
    glm::vec3 mean(0.0f);
    for (const ViewInfo& view : scene.train) {
        mean += glm::vec3(view.position[0], view.position[1],
                          view.position[2]);
    }
    mean /= static_cast<float>(scene.train.size());
    float radius = 0.0f;
    for (const ViewInfo& view : scene.train) {
        radius = std::max(
                radius, glm::distance(glm::vec3(view.position[0],
                                                view.position[1],
                                                view.position[2]),
                                      mean));
    }
    scene.extent = 1.1f * radius;
    scene.points_xyz.reserve(colmap.points.size() * 3);
    scene.points_rgb.reserve(colmap.points.size() * 3);
    for (const SparsePoint& point : colmap.points) {
        for (int a = 0; a < 3; a++) {
            scene.points_xyz.push_back(point.position[a]);
            scene.points_rgb.push_back(
                    static_cast<float>(point.color[static_cast<size_t>(a)]) /
                    255.0f);
        }
    }
    if (scene.extent <= 0.0f) {
        for (size_t i = 0; i < colmap.points.size(); i++) {
            radius = std::max(radius,
                              glm::distance(colmap.points[i].position, mean));
        }
        scene.extent = 1.1f * radius;
    }
    // Training uses the original metric space. Only exported models
    // need the normalized frame used by the viewer and other trainers.
    if (export_transform) {
        if (colmap.points.size() < 4) throw std::runtime_error("need at least 4 SfM points");
        NormalizeColmapScene(colmap);
        *export_transform = colmap.dataset_transform;
    }
    scene.train_images = LoadStack(scene.train, scene.width, scene.height, options);
    scene.test_images = LoadStack(scene.test, scene.width, scene.height, options);
    return scene;
}

ImageStack DownscaleStack(const ImageStack& source, uint32_t scale) {
    ImageStack result;
    result.pixels = decltype(result.pixels)(source.pixels.get_allocator());
    result.width = ScaledSize(source.width, scale);
    result.height = ScaledSize(source.height, scale);
    result.count = source.count;
    result.pixels.resize(result.pixelsPerImage() * source.count);
    const ResizeTaps tx = MakeTaps(source.width, result.width);
    const ResizeTaps ty = MakeTaps(source.height, result.height);
    ParallelFor(source.count, [&](size_t index) {
        const uint32_t* in = source.image(index);
        // Stream only the horizontal lines touched by the vertical filter.
        // The source intervals move monotonically and overlap between rows.
        const size_t stride = static_cast<size_t>(result.width) * 3;
        std::vector<float> rows(stride * ty.max_size);
        std::vector<float> sum(stride);
        const auto horizontal = [&](int y) {
            const uint32_t* line = in + static_cast<size_t>(y) * source.width;
            float* out = &rows[(y % ty.max_size) * stride];
            for (uint32_t x = 0; x < result.width; x++) {
                const float* w =
                        &tx.weights[static_cast<size_t>(x) * tx.max_size];
                float r = 0.0f;
                float g = 0.0f;
                float b = 0.0f;
                for (int j = 0; j < tx.size[x]; j++) {
                    const uint32_t p = line[tx.first[x] + j];
                    r += w[j] * static_cast<float>(p & 255u);
                    g += w[j] * static_cast<float>((p >> 8) & 255u);
                    b += w[j] * static_cast<float>((p >> 16) & 255u);
                }
                out[3 * x] = r;
                out[3 * x + 1] = g;
                out[3 * x + 2] = b;
            }
        };
        uint32_t* out = result.pixels.data() + index * result.pixelsPerImage();
        int ready = 0;
        for (uint32_t y = 0; y < result.height; y++) {
            const float* w = &ty.weights[static_cast<size_t>(y) * ty.max_size];
            while (ready < ty.first[y] + ty.size[y]) {
                horizontal(ready++);
            }
            std::fill(sum.begin(), sum.end(), 0.0f);
            for (int j = 0; j < ty.size[y]; j++) {
                const float* row =
                        &rows[((ty.first[y] + j) % ty.max_size) * stride];
                for (size_t k = 0; k < stride; k++) {
                    sum[k] += w[j] * row[k];
                }
            }
            for (uint32_t x = 0; x < result.width; x++) {
                const float* c = &sum[x * 3];
                uint32_t packed = 0;
                for (int a = 0; a < 3; a++) {
                    // clamp(v / 255, 0, 1) * 255 + 0.5, truncated.
                    const float v = std::clamp(c[a], 0.0f, 255.0f) + 0.5f;
                    packed |= std::min(255u, static_cast<uint32_t>(v))
                              << (8 * a);
                }
                out[static_cast<size_t>(y) * result.width + x] = packed;
            }
        }
    });
    return result;
}

InitialGaussians BuildInitialGaussians(const SceneData& scene,
                                       bool bbox_faces) {
    const size_t points = scene.points_xyz.size() / 3;
    if (points < 4) {
        throw std::runtime_error("need at least 4 SfM points");
    }
    constexpr float kC0 = 0.28209479177387814f;
    const size_t extra = bbox_faces ? 6 * 16 * 16 : 0;
    const size_t total = points + extra;
    std::vector<float> geom(total * 12, 0.0f);
    std::vector<float> dc(total * 3, 0.0f);

    const KdTree tree(scene.points_xyz);
    const float point_opacity = std::log(0.2f / 0.8f);
    ParallelFor(points, [&](size_t i) {
        const float dist2 = std::max(
                tree.meanSquaredDistance3(static_cast<uint32_t>(i)), 1e-7f);
        const float log_scale = std::log(std::sqrt(dist2));
        float* g = &geom[i * 12];
        g[0] = scene.points_xyz[3 * i];
        g[1] = scene.points_xyz[3 * i + 1];
        g[2] = scene.points_xyz[3 * i + 2];
        g[3] = point_opacity;
        g[4] = g[5] = g[6] = log_scale;
        g[8] = 1.0f;
        for (int a = 0; a < 3; a++) {
            dc[i * 3 + a] = (scene.points_rgb[3 * i + a] - 0.5f) / kC0;
        }
    });

    float lo[3] = {INFINITY, INFINITY, INFINITY};
    float hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (size_t i = 0; i < points; i++) {
        for (int a = 0; a < 3; a++) {
            lo[a] = std::min(lo[a], scene.points_xyz[3 * i + a]);
            hi[a] = std::max(hi[a], scene.points_xyz[3 * i + a]);
        }
    }
    if (bbox_faces) {
        const float mean_extent =
                ((hi[0] - lo[0]) + (hi[1] - lo[1]) + (hi[2] - lo[2])) / 3.0f;
        const float log_scale = std::log(mean_extent / 16.0f);
        const float face_opacity = std::log(0.05f / 0.95f);
        for (size_t t = 0; t < extra; t++) {
            const int face = static_cast<int>(t / 256);
            const int cell = static_cast<int>(t % 256);
            const int axis = face >> 1;
            const int a = axis == 0 ? 1 : 0;
            const int b = axis == 2 ? 1 : 2;
            float p[3];
            p[axis] = (face & 1) ? hi[axis] : lo[axis];
            p[a] = lo[a] + (hi[a] - lo[a]) *
                                   (static_cast<float>(cell / 16) / 15.0f);
            p[b] = lo[b] + (hi[b] - lo[b]) *
                                   (static_cast<float>(cell % 16) / 15.0f);
            float* g = &geom[(points + t) * 12];
            g[0] = p[0];
            g[1] = p[1];
            g[2] = p[2];
            g[3] = face_opacity;
            g[4] = g[5] = g[6] = log_scale;
            g[8] = 1.0f;
        }
    }

    // Morton order over the live bounding box, 21 bits per axis.
    float mn[3] = {INFINITY, INFINITY, INFINITY};
    float mx[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (size_t i = 0; i < total; i++) {
        for (int a = 0; a < 3; a++) {
            mn[a] = std::min(mn[a], geom[i * 12 + a]);
            mx[a] = std::max(mx[a], geom[i * 12 + a]);
        }
    }
    std::vector<uint64_t> codes(total);
    for (size_t i = 0; i < total; i++) {
        uint64_t code = 0;
        for (int a = 0; a < 3; a++) {
            const double span = std::max(
                    static_cast<double>(mx[a]) - mn[a], 1e-12);
            const double v = (static_cast<double>(geom[i * 12 + a]) - mn[a]) *
                             2097151.0 / span;
            const uint64_t q = static_cast<uint64_t>(
                    std::clamp(std::trunc(v), 0.0, 2097151.0));
            code |= Part1By2(q) << a;
        }
        codes[i] = code;
    }
    std::vector<uint32_t> order(total);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return codes[a] < codes[b];
    });

    InitialGaussians result;
    result.count = static_cast<uint32_t>(total);
    result.geom.resize(total * 12);
    result.dc.resize(total * 3);
    for (size_t i = 0; i < total; i++) {
        const size_t src = order[i];
        std::memcpy(&result.geom[i * 12], &geom[src * 12], 12 * sizeof(float));
        std::memcpy(&result.dc[i * 3], &dc[src * 3], 3 * sizeof(float));
    }
    return result;
}

}  // namespace cross3dgs::instant
