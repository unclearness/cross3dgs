#include "cross3dgs/instant/structure_tensor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace cross3dgs::instant {

// CPU port of InstantGS training/densification/structure_tensor.cpp and
// structure_tensor_kernels.cu. The arithmetic keeps the order of operations
// of the kernels, so only their approximate reciprocal and square root, the
// fused multiply-adds and the half-float output make the results differ.

namespace {

constexpr size_t kLevels = 4;
constexpr size_t kBands = kLevels - 1;
constexpr std::array<double, kLevels> kScales{1.0, 1.5, 2.25, 3.375};
constexpr int kBaseRadius = 4;
constexpr double kSupportSigma = 4.0;
constexpr float kEpsilon = 1e-6f;

// Planar float image: `channels` planes of height * width, row-major.
struct Planes {
    int width = 0;
    int height = 0;
    std::vector<float> data;

    Planes() = default;
    Planes(int w, int h, size_t channels) : width(w), height(h) {
        data.resize(channels * planeSize());
    }

    size_t stride() const { return static_cast<size_t>(width); }
    size_t planeSize() const { return stride() * static_cast<size_t>(height); }
    float* plane(size_t c) { return data.data() + c * planeSize(); }
    const float* plane(size_t c) const {
        return data.data() + c * planeSize();
    }
    float* row(size_t c, int y) {
        return plane(c) + static_cast<size_t>(y) * stride();
    }
    const float* row(size_t c, int y) const {
        return plane(c) + static_cast<size_t>(y) * stride();
    }
};

struct Kernel {
    int radius = 0;
    std::vector<float> weights;  // 2 * radius + 1 taps that sum to 1
};

Kernel MakeKernel(int size, double sigma) {
    Kernel kernel;
    kernel.radius = size / 2;
    kernel.weights.resize(static_cast<size_t>(size));
    double sum = 0.0;
    for (int k = -kernel.radius; k <= kernel.radius; k++) {
        const double v = std::exp(-static_cast<double>(k * k) /
                                  (2.0 * sigma * sigma));
        kernel.weights[static_cast<size_t>(k + kernel.radius)] =
                static_cast<float>(v);
        sum += v;
    }
    for (float& weight : kernel.weights) {
        weight = static_cast<float>(static_cast<double>(weight) / sum);
    }
    return kernel;
}

// The kernel covers 4 sigma on each side, cut down so that it never reaches
// past a single reflection on a width x height grid.
Kernel BlurKernel(int height, int width, double sigma) {
    const int size = std::min(
            {static_cast<int>(2.0 * kSupportSigma * sigma + 1.0) | 1,
             (height - 1) * 2 - 1, (width - 1) * 2 - 1});
    return MakeKernel(std::max(size, 1), sigma);
}

// A reduced grid together with the blur that runs on it.
struct Level {
    int width = 0;
    int height = 0;
    Kernel kernel;
};

// Shrinks the image by int(sigma), at most to a quarter, and rescales the
// blur so that it still spans `sigma` full-resolution pixels. The reference
// rejects images below 8 px; here they keep a factor of 1.
Level DownsampledLevel(int height, int width, double sigma) {
    const int factor = std::max(
            1, std::min({static_cast<int>(sigma), height / 4, width / 4}));
    Level level;
    level.height = height / factor;
    level.width = width / factor;
    level.kernel =
            BlurKernel(level.height, level.width,
                       sigma / (static_cast<double>(height) / level.height));
    return level;
}

int Reflect(int x, int size) {
    if (size <= 1) {
        return 0;
    }
    while (x < 0 || x >= size) {
        if (x < 0) {
            x = -x;
        }
        if (x >= size) {
            x = 2 * size - 2 - x;
        }
    }
    return x;
}

// dst[x] = sum over k of rows(k)[x] * weights[k], added in tap order.
template <typename Rows>
void Convolve(float* dst, int width, const Kernel& kernel, const Rows& rows) {
    std::fill(dst, dst + width, 0.0f);
    for (int k = 0; k <= 2 * kernel.radius; k++) {
        const float weight = kernel.weights[static_cast<size_t>(k)];
        const float* src = rows(k);
        for (int x = 0; x < width; x++) {
            dst[x] += src[x] * weight;
        }
    }
}

// Separable Gaussian with reflect-101 borders, rows first. The horizontally
// blurred rows are kept in a ring of 2 * radius + 1 rows, so the image is
// traversed only once and `out` may alias `in`: row y is written after the
// rows up to y + radius have been read. `scratch` holds the ring and grows
// as needed.
void Blur(const float* in, float* out, int width, int height,
          const Kernel& kernel, std::vector<float>& scratch) {
    const int radius = kernel.radius;
    const int taps = 2 * radius + 1;
    const size_t stride = static_cast<size_t>(width);
    const size_t ring_size = static_cast<size_t>(taps) * stride;
    const size_t line_size = stride + 2 * static_cast<size_t>(radius);
    if (scratch.size() < ring_size + line_size) {
        scratch.resize(ring_size + line_size);
    }
    float* line = scratch.data() + ring_size;
    const auto ring = [&](int y) {
        return scratch.data() + static_cast<size_t>(y % taps) * stride;
    };
    int ready = 0;  // rows [0, ready) have been blurred horizontally
    for (int y = 0; y < height; y++) {
        for (; ready <= std::min(y + radius, height - 1); ready++) {
            const float* src = in + static_cast<size_t>(ready) * stride;
            for (int i = 0; i < radius; i++) {
                line[i] = src[Reflect(i - radius, width)];
                line[radius + width + i] = src[Reflect(width + i, width)];
            }
            std::memcpy(line + radius, src, stride * sizeof(float));
            Convolve(ring(ready), width, kernel,
                     [&](int k) { return line + k; });
        }
        Convolve(out + static_cast<size_t>(y) * stride, width, kernel,
                 [&](int k) { return ring(Reflect(y + k - radius, height)); });
    }
}

// Bilinear interpolation along one axis: the two source indices and their
// weights. Pixel centres sit at half-integers and the border is clamped.
struct Tap {
    size_t i0 = 0;
    size_t i1 = 0;
    float w0 = 1.0f;
    float w1 = 0.0f;
};

std::vector<Tap> MakeTaps(int source, int destination) {
    const float scale =
            static_cast<float>(source) / static_cast<float>(destination);
    std::vector<Tap> taps(static_cast<size_t>(destination));
    for (int i = 0; i < destination; i++) {
        const float position = std::max(
                scale * (static_cast<float>(i) + 0.5f) - 0.5f, 0.0f);
        const int i0 =
                std::min(static_cast<int>(std::floor(position)), source - 1);
        Tap& tap = taps[static_cast<size_t>(i)];
        tap.i0 = static_cast<size_t>(i0);
        tap.i1 = static_cast<size_t>(std::min(i0 + 1, source - 1));
        tap.w1 = std::clamp(position - static_cast<float>(i0), 0.0f, 1.0f);
        tap.w0 = 1.0f - tap.w1;
    }
    return taps;
}

// Interpolates `sample(row, column)` over the 2x2 footprint of the taps.
template <typename Sample>
float Interpolate(const Tap& y, const Tap& x, const Sample& sample) {
    const float v0 = x.w0 * sample(y.i0, x.i0) + x.w1 * sample(y.i0, x.i1);
    const float v1 = x.w0 * sample(y.i1, x.i0) + x.w1 * sample(y.i1, x.i1);
    return y.w0 * v0 + y.w1 * v1;
}

float Bilinear(const float* plane, size_t stride, const Tap& y, const Tap& x) {
    return Interpolate(y, x, [&](size_t row, size_t column) {
        return plane[row * stride + column];
    });
}

// Bilinear resize (without antialiasing) of every plane onto the level's
// grid, scaled by `gain`, followed by the level's blur.
Planes Reduce(const Planes& source, size_t channels, const Level& level,
              float gain, std::vector<float>& scratch) {
    Planes result(level.width, level.height, channels);
    const std::vector<Tap> ty = MakeTaps(source.height, level.height);
    const std::vector<Tap> tx = MakeTaps(source.width, level.width);
    for (size_t c = 0; c < channels; c++) {
        float* dst = result.plane(c);
        for (const Tap& y : ty) {
            for (const Tap& x : tx) {
                *dst++ = Bilinear(source.plane(c), source.stride(), y, x) *
                         gain;
            }
        }
        Blur(result.plane(c), result.plane(c), level.width, level.height,
             level.kernel, scratch);
    }
    return result;
}

// Channel-summed products (xx, xy, yy) of unnormalised 3x3 Sobel gradients.
// Taps outside the image are skipped, which is zero padding, so the border
// pixels respond strongly; the reference does the same.
Planes SobelProducts(const Planes& image) {
    const int last = image.width - 1;
    Planes products(image.width, image.height, 3);  // starts at zero
    const std::vector<float> zero(image.stride(), 0.0f);
    for (int y = 0; y < image.height; y++) {
        float* sxx = products.row(0, y);
        float* sxy = products.row(1, y);
        float* syy = products.row(2, y);
        for (size_t c = 0; c < 3; c++) {
            const float* mid = image.row(c, y);
            const float* up = y > 0 ? image.row(c, y - 1) : zero.data();
            const float* down =
                    y + 1 < image.height ? image.row(c, y + 1) : zero.data();
            const auto add = [&](int x, bool left, bool right) {
                const float ul = left ? up[x - 1] : 0.0f;
                const float ml = left ? mid[x - 1] : 0.0f;
                const float dl = left ? down[x - 1] : 0.0f;
                const float ur = right ? up[x + 1] : 0.0f;
                const float mr = right ? mid[x + 1] : 0.0f;
                const float dr = right ? down[x + 1] : 0.0f;
                const float ix = ur - ul - 2.0f * ml + 2.0f * mr - dl + dr;
                const float iy =
                        -ul - 2.0f * up[x] - ur + dl + 2.0f * down[x] + dr;
                sxx[x] += ix * ix;
                sxy[x] += ix * iy;
                syy[x] += iy * iy;
            };
            add(0, false, last > 0);
            for (int x = 1; x < last; x++) {
                add(x, true, true);
            }
            if (last > 0) {
                add(last, true, false);
            }
        }
    }
    return products;
}

// Band response on the level's grid: the colour distance between `current`
// and `next` at each pixel of `current`, bilinearly reduced and blurred.
// A smaller `next` is bilinearly upsampled to `current` first.
Planes BandResponse(const Planes& current, const Planes& next,
                    const Level& level, std::vector<float>& scratch) {
    const bool upsample =
            next.width != current.width || next.height != current.height;
    std::vector<Tap> uy;
    std::vector<Tap> ux;
    if (upsample) {
        uy = MakeTaps(next.height, current.height);
        ux = MakeTaps(next.width, current.width);
    }
    const auto distance = [&](size_t y, size_t x) {
        const size_t p = y * current.stride() + x;
        float sum = 0.0f;
        for (size_t c = 0; c < 3; c++) {
            const float* plane = next.plane(c);
            const float other =
                    upsample ? Bilinear(plane, next.stride(), uy[y], ux[x])
                             : plane[p];
            const float d = current.plane(c)[p] - other;
            sum += d * d;
        }
        return std::sqrt(sum);
    };
    Planes response(level.width, level.height, 1);
    const std::vector<Tap> ty = MakeTaps(current.height, level.height);
    const std::vector<Tap> tx = MakeTaps(current.width, level.width);
    float* dst = response.plane(0);
    for (const Tap& y : ty) {
        for (const Tap& x : tx) {
            *dst++ = Interpolate(y, x, distance);
        }
    }
    Blur(response.plane(0), response.plane(0), level.width, level.height,
         level.kernel, scratch);
    return response;
}

float Channel(uint32_t pixel, size_t c) {
    return static_cast<float>((pixel >> (8 * c)) & 255u) / 255.0f;
}

}  // namespace

std::vector<float> ComputeStructureTensorMap(const uint32_t* pixels,
                                             uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) {
        return {};
    }
    const int w = static_cast<int>(width);
    const int h = static_cast<int>(height);
    const size_t count = static_cast<size_t>(width) * height;
    std::vector<float> scratch;
    const Kernel base = MakeKernel(2 * kBaseRadius + 1, 1.0);

    Planes smooth(w, h, 3);
    for (size_t c = 0; c < 3; c++) {
        float* plane = smooth.plane(c);
        for (size_t p = 0; p < count; p++) {
            plane[p] = Channel(pixels[p], c);
        }
        Blur(plane, plane, w, h, base, scratch);
    }

    // The finest band is what the presmoothing removed from the image.
    std::vector<float> detail(count);
    for (size_t p = 0; p < count; p++) {
        float sum = 0.0f;
        for (size_t c = 0; c < 3; c++) {
            const float d = Channel(pixels[p], c) - smooth.plane(c)[p];
            sum += d * d;
        }
        detail[p] = std::sqrt(sum);
    }

    std::array<Level, kLevels> levels;
    for (size_t i = 0; i < kLevels; i++) {
        levels[i] = DownsampledLevel(h, w, kScales[i] * 3.0);
    }

    // Integration: the base tensor, normalised by its largest trace, reduced
    // and blurred once per scale.
    Planes products = SobelProducts(smooth);
    for (size_t c = 0; c < 3; c++) {
        Blur(products.plane(c), products.plane(c), w, h, base, scratch);
    }
    float max_trace = 0.0f;
    for (size_t p = 0; p < count; p++) {
        max_trace = std::max(max_trace,
                             products.plane(0)[p] + products.plane(2)[p]);
    }
    const float normalize = 1.0f / (max_trace + kEpsilon);
    std::array<Planes, kLevels> tensors;
    for (size_t i = 0; i < kLevels; i++) {
        tensors[i] = Reduce(products, 3, levels[i], normalize, scratch);
    }

    // Band i is the detail between scales i - 1 and i. Its response uses
    // sigma 2 * s_i = 3 * s_(i-1), so it lives on integration level i - 1.
    std::array<Planes, kBands> bands;
    {
        Planes current = std::move(smooth);
        Planes next = std::move(products);  // reused as the blur target
        for (size_t i = 1; i < kLevels; i++) {
            const double scale = kScales[i];
            const double previous = kScales[i - 1];
            const double sigma = std::sqrt(
                    std::max(1e-6, scale * scale - previous * previous));
            if (i + 1 < kLevels) {
                const Kernel kernel = BlurKernel(h, w, sigma);
                for (size_t c = 0; c < 3; c++) {
                    Blur(current.plane(c), next.plane(c), w, h, kernel,
                         scratch);
                }
            } else {
                // The coarsest step blurs at reduced resolution.
                next = Reduce(current, 3, DownsampledLevel(h, w, sigma), 1.0f,
                              scratch);
            }
            bands[i - 1] = BandResponse(current, next, levels[i - 1], scratch);
            std::swap(current, next);
        }
    }

    // Fusion: per pixel, the trace-normalised tensor of every scale weighted
    // by its cubed band response and 1 / scale^2.
    std::array<std::vector<Tap>, kLevels> tx;
    std::array<std::vector<Tap>, kLevels> ty;
    std::array<float, kLevels> wavelength_sq_inv;
    for (size_t i = 0; i < kLevels; i++) {
        tx[i] = MakeTaps(levels[i].width, w);
        ty[i] = MakeTaps(levels[i].height, h);
        wavelength_sq_inv[i] =
                static_cast<float>(std::pow(1.0 / kScales[i], 2));
    }
    std::vector<float> result(count);
    for (size_t y = 0; y < height; y++) {
        for (size_t x = 0; x < width; x++) {
            const size_t p = y * width + x;
            float sxx = 0.0f;
            float sxy = 0.0f;
            float syy = 0.0f;
            float weight_sum = 0.0f;
            for (size_t i = 0; i < kLevels; i++) {
                const Planes& tensor = tensors[i];
                const size_t stride = tensor.stride();
                const Tap& tap_y = ty[i][y];
                const Tap& tap_x = tx[i][x];
                const float xx =
                        Bilinear(tensor.plane(0), stride, tap_y, tap_x);
                const float xy =
                        Bilinear(tensor.plane(1), stride, tap_y, tap_x);
                const float yy =
                        Bilinear(tensor.plane(2), stride, tap_y, tap_x);
                const float band =
                        i == 0 ? detail[p]
                               : Bilinear(bands[i - 1].plane(0),
                                          bands[i - 1].stride(), ty[i - 1][y],
                                          tx[i - 1][x]);
                const float weight = band * band * band;
                const float scale = weight * wavelength_sq_inv[i] *
                                    (1.0f / (xx + yy + kEpsilon));
                sxx += xx * scale;
                sxy += xy * scale;
                syy += yy * scale;
                weight_sum += weight;
            }
            const float inv = 1.0f / (weight_sum + kEpsilon);
            sxx *= inv;
            sxy *= inv;
            syy *= inv;
            const float half_trace = (sxx + syy) * 0.5f;
            const float det = sxx * syy - sxy * sxy;
            const float delta = std::sqrt(
                    std::max(half_trace * half_trace - det, 0.0f));
            result[p] = std::sqrt(half_trace + delta);
        }
    }
    return result;
}

}  // namespace cross3dgs::instant
