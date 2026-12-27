// Both directory formats use the same recurrence and 12-component
// reduction. The input arrays describe a contiguous column segment of
// the tile. Scale out the loss gain only after reducing across pixels.
void reduceBucket(const bool stats, const bool freq, uint base, uint lane,
                  uint count, uint column, uint row0, bool enabled, float factor,
                  float T[kRows], float rec[kRows], uint end[kRows], vec3 dlp[kRows]) {
#ifdef PAIRED_ROWS
    factor *= 1.0 / 128.0;
#else
    float gate = uintBitsToFloat(pc.aux2);
#endif
    float px = float(column);
    float py0 = float(row0);

    // Reduction tree: after the stages with xor masks 1, 2, 4, 8 and 16 a
    // lane holds the total of the component selected by its low four bits.
    bool b0 = (lane & 1u) != 0u;
    bool b1 = (lane & 2u) != 0u;
    bool b2 = (lane & 4u) != 0u;
    bool b3 = (lane & 8u) != 0u;
    uint component = (b0 ? 6u : 0u) + (b1 ? 3u : 0u) +
                     (b2 ? 2u : (b3 ? 1u : 0u));
    bool writer = enabled && lane < 16u && !(b2 && b3);
#ifdef MATRIX_BACKWARD
    bool compact_grad = !stats && compactGrads();
#else
    const bool compact_grad = false;
#endif
    bool opacity = compact_grad && component == 8u;
    uint shift = opacity ? 0u : 3u;
    uint offset = opacity ? opacityBase(GRAD_CAPACITY(v, GRAD_STRIDE))
                          : component;
    float scale = 1.0;
    if (component == 0u || component == 9u) {
        scale = kLn2 * float(pc.width);
    } else if (component == 1u || component == 10u) {
        scale = kLn2 * float(pc.height);
    } else if (component == 2u || component == 4u) {
        scale = -0.5;
    } else if (component == 3u) {
        scale = -1.0;
    }

    scale *= component == 11u ? 1.0 : factor;
#ifdef PAIRED_ROWS
#include "paired_state.glsl"
#endif
    // Count up even though the blend runs in reverse. Some Adreno
    // compilers miscompile the signed countdown around subgroup shuffles.
    for (int rev = 0; rev < int(count); ++rev) {
        int k = int(count) - 1 - rev;
        uint j = uint(k);
        vec4 a = s_geom[base + k];
        vec4 b = s_color[base + k];
        vec3 color = vec3(b.zw, s_blue[base + k]);
        float dx = px - a.x;
#ifdef PAIRED_ROWS
        vec2 ob = vec2(b.y, color.z);
        float qc = b.x;
        float dy = py0 + (freq ? 0.0 : kCentre) - a.y;
#include "paired_rows.glsl"
        float sA = float(sw.x) + float(sw.y);
        float m1 = float(sw1.x) + float(sw1.y);
        float m2 = float(sw2.x) + float(sw2.y);
        vec3 sC = vec3(sr.x, sg.x, sb.x) + vec3(sr.y, sg.y, sb.y);
        float sabs_x = float(sx.x) + float(sx.y);
        float sabs_y = float(sy.x) + float(sy.y);
        float dy0 = dy;
#else
        // The exponent down the lane's column by differences: at row p it is
        // power0 + p * step1 + p * (p - 1) / 2 * step2.
        float dy0 = py0 - a.y;
        // Q times the offset at the first row is also the linear term
        // needed by the mean and absolute-gradient reductions below.
        float vx = a.z * dx + a.w * dy0;
        float vy = a.w * dx + b.x * dy0;
        float power0 = b.y - (vx * dx + vy * dy0);
        float step1 = -2.0 * vy - b.x;
        float step2 = -2.0 * b.x;
        // Evaluate the column segment together. Zero alpha leaves both the
        // recovered transmittance and the colour recurrence unchanged.
        // Accumulate moments in small row indices, translate once below.
        float sA = 0.0, m1 = 0.0, m2 = 0.0;
        float sabs_x = 0.0, sabs_y = 0.0;
        vec3 sC = vec3(0.0);
        bool hit = false;
        [[unroll]] for (int p = 0; p < kRows; p++) {
            float power = power0 + float(p) * step1 +
                          float(p * (p - 1) / 2) * step2;
            bool live = power >= kMinAlphaLog2 && j < end[p];
            // The quadratic form is nonnegative. Guard against cancellation
            // for a long, thin footprint before recovering transmittance.
            float alpha = live ? exp2(min(power, b.y)) : 0.0;
            float Tb = min(T[p] / (1.0 - alpha), 1.0);
            T[p] = Tb;
            float w = alpha * Tb;
            sC += w * dlp[p];
            float delta = (color.x * dlp[p].x - rec[p]) +
                          color.y * dlp[p].y + color.z * dlp[p].z;
            rec[p] += alpha * delta;
            float A = w * delta;
            sA += A;
            m1 += A * float(p);
            m2 += A * float(p * p);
            if (stats) {
                sabs_x += abs(A * (vx + a.w * float(p)));
                sabs_y += abs(A * (vy + b.x * float(p)));
            }
            hit = hit || (live && Tb > gate);
        }

#endif
        float sAyy = m2 + dy0 * (sA * dy0 + 2.0 * m1);
        float sAy = m1 + dy0 * sA;
        float sAx = sA * dx;
        float q0 = vx * sA + a.w * m1;
        float q1 = vy * sA + b.x * m1;
        float q2 = sAx * dx;
        float q3 = sAy * dx;
        float q4 = sAyy;
        float q5 = sC.x;
        float q6 = sC.y;
        float q7 = sC.z;
        float q8 = sA;
        float q9 = sabs_x;
        float q10 = sabs_y;
        // The frequency pass tests for a nonzero hit count. Use the same
        // atomic path for this word, including when a splat spans tiles.
        float q11 = (freq && hit) ? 1.0 : 0.0;

        float r0 = (b0 ? q6 : q0) + subgroupShuffleXor(b0 ? q0 : q6, 1u);
        float r1 = (b0 ? q7 : q1) + subgroupShuffleXor(b0 ? q1 : q7, 1u);
        float r2 = (b0 ? q8 : q2) + subgroupShuffleXor(b0 ? q2 : q8, 1u);
        float r3 = (b0 ? q9 : q3) + subgroupShuffleXor(b0 ? q3 : q9, 1u);
        float r4 = (b0 ? q10 : q4) + subgroupShuffleXor(b0 ? q4 : q10, 1u);
        float r5 = (b0 ? q11 : q5) + subgroupShuffleXor(b0 ? q5 : q11, 1u);
        float s0 = (b1 ? r3 : r0) + subgroupShuffleXor(b1 ? r0 : r3, 2u);
        float s1 = (b1 ? r4 : r1) + subgroupShuffleXor(b1 ? r1 : r4, 2u);
        float s2 = (b1 ? r5 : r2) + subgroupShuffleXor(b1 ? r2 : r5, 2u);
        float u0 = (b2 ? s2 : s0) + subgroupShuffleXor(b2 ? s0 : s2, 4u);
        float u1 = s1 + subgroupShuffleXor(s1, 4u);
        float v = ((b2 || !b3) ? u0 : u1) +
                  subgroupShuffleXor((b2 || b3) ? u0 : u1, 8u);
#ifdef KERNEL_WIDTH
        float total = v;
#else
        float total = v + subgroupShuffleXor(v, 16u);
#endif

        float value = total * (component == 8u ? exp2(-b.y) * factor : scale);
        if (writer && value != 0.0) {
            uint id = s_id[base + k];
            uint record = compact_grad ? id << shift : id * GRAD_STRIDE;
            addGradient(record + offset, value);
        }
    }
}
