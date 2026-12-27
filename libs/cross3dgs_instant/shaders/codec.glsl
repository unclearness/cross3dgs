// Compact per-Gaussian optimizer state.  Parameters that are stepped by tiny
// amounts (SH rest values) and second-moment roots are rounded stochastically,
// so the stored value is unbiased; first moments are rounded to nearest.

// --- Geometry moments: 16 bits each -----------------------------------------
// Root: 6-bit exponent (2^-47 .. 2^15) and 10-bit mantissa; code 0 is zero.
// `random` supplies the 13 bits below the kept mantissa.
uint encodeRoot16(float x, uint random) {
    uint bits = floatBitsToUint(x) + (random & 0x1fffu);
    uint e = bits >> 23u;
    // Keep the high mantissa bits attached to the biased exponent. The
    // bias adjustment cannot borrow from the mantissa.
    return e < 80u ? 0u : min((bits >> 13u) - (79u << 10u), 0xffffu);
}

float decodeRoot16(uint code) {
    return code == 0u ? 0.0 : uintBitsToFloat((code + (79u << 10u)) << 13u);
}

// First moment: sign, 6-bit exponent (same range) and 9-bit mantissa.
uint encodeM16(float x) {
    uint bits = floatBitsToUint(x);
    uint magnitude = (bits & 0x7fffffffu) + 0x2000u;
    uint e = magnitude >> 23u;
    uint sign = (bits >> 16u) & 0x8000u;
    uint code = min((magnitude >> 14u) - (79u << 9u), 0x7fffu);
    return e < 80u ? 0u : sign | code;
}

float decodeM16(uint code) {
    uint magnitude = code & 0x7fffu;
    uint bits = ((magnitude + (79u << 9u)) << 14u) | ((code & 0x8000u) << 16u);
    return magnitude == 0u ? 0.0 : uintBitsToFloat(bits);
}

// --- SH second-moment root: 8 bits -------------------------------------------
// 5-bit exponent (2^-27 .. 2^3) and 3-bit mantissa; codes below 8 are zero.
// `random` supplies 20 bits.  Values below the smallest level round to it
// with matching probability.
uint encodeRoot8(float x, uint random) {
    uint noise = random & 0xfffffu;
    uint bits = floatBitsToUint(x);
    uint code = min(((bits + noise) >> 20u) - (99u << 3u), 0xffu);
    // Compare in units of the noise (2^-27 times 2^-20).
    uint small = x * 140737488355328.0 > float(noise) ? 8u : 0u;
    return bits < (100u << 23u) ? small : code;
}

float decodeRoot8(uint code) {
    return code < 8u ? 0.0 : uintBitsToFloat((code + (99u << 3u)) << 20u);
}

// --- SH first moment: three signed 8-bit mantissas, one 8-bit exponent -------
uint encodeRgbe(vec3 m) {
    float peak = max(abs(m.x), max(abs(m.y), abs(m.z)));
    uint e = floatBitsToUint(peak) >> 23u;
    if (e < 40u) {
        return 0u;
    }
    e = min(e, 228u);
    // The peak maps into [64, 128).
    float inv_scale = uintBitsToFloat((260u - e) << 23u);
    ivec3 c = clamp(ivec3(floor(m * inv_scale + 0.5)), ivec3(-127),
                    ivec3(127));
    return (uint(c.x) & 0xffu) | ((uint(c.y) & 0xffu) << 8u) |
           ((uint(c.z) & 0xffu) << 16u) | ((e + 27u) << 24u);
}

vec3 decodeRgbe(uint word) {
    float scale = word == 0u ? 0.0
                             : uintBitsToFloat(((word >> 24u) - 33u) << 23u);
    return vec3(ivec3(int(word << 24u) >> 24, int(word << 16u) >> 24,
                      int(word << 8u) >> 24)) * scale;
}

// --- SH rest value: three signed 9-bit mantissas, one 5-bit exponent ---------
// value = code * 2^(E - 34).  `random` supplies 10 bits per channel.
uint encodeSh(vec3 value, uint random) {
    float peak = max(abs(value.x), max(abs(value.y), abs(value.z)));
    // The peak maps into [128, 256).
    uint E = uint(clamp(int(floatBitsToUint(peak) >> 23u) - 100, 0, 31));
    float inv_scale = uintBitsToFloat((161u - E) << 23u);
    vec3 u = vec3(uvec3(random, random >> 10u, random >> 20u) & 1023u) *
             (1.0 / 1024.0);
    ivec3 c = clamp(ivec3(floor(value * inv_scale + u)), ivec3(-255),
                    ivec3(255));
    return (uint(c.x) & 0x1ffu) | ((uint(c.y) & 0x1ffu) << 9u) |
           ((uint(c.z) & 0x1ffu) << 18u) | (E << 27u);
}

vec3 decodeSh(uint word) {
    float scale = uintBitsToFloat(((word >> 27u) + 93u) << 23u);
    return vec3(ivec3(int(word << 23u) >> 23, int(word << 14u) >> 23,
                      int(word << 5u) >> 23)) * scale;
}
