// Shared projection and pair emission. Both entry points assign one
// Gaussian to each invocation, in subgroup order.
#include "pack.glsl"
#define TILEWALK_EMIT
#include "tilewalk.glsl"

struct Footprint {
    bool valid;
    vec4 con_o;
    vec2 pix;
    float depth;
    TileWalk walk;
};

Footprint footprintOf(Camera cam, Gaussian g, vec2 size, ivec2 grid) {
    Footprint f;
    f.valid = false;
    f.con_o = vec4(0.0);
    f.pix = vec2(0.0);
    f.depth = 0.0;
    f.walk.valid = false;
    Projection pr = projectGaussian(cam, g, size);
    if (pr.front && pr.det != 0.0) {
        f.con_o = vec4(0.5 * kLog2e * pr.conic, pr.opacity);
        f.pix = pr.pix;
        f.depth = pr.tv.z;
        f.walk = prepareTileWalk(f.pix, f.con_o, grid, pc.compact_mult,
                                 size - vec2(1.0));
        f.valid = f.walk.valid;
    }
    return f;
}

// Decode four packed RGB coefficients per load. Literal basis indices keep
// the per-view colour sum in registers, including at degree three.
vec3 projectedColor(uint index, vec3 dc, vec3 direction) {
    vec3 c = kShC0 * dc;
    if (pc.sh_degree > 0u) {
        vec3 d = normalize(direction);
        uint base = 4u * index;
        uvec4 r0 = ROW_AT(rest_sh, base);
        c += shBasisAt(d, 0) * decodeSh(r0.x);
        c += shBasisAt(d, 1) * decodeSh(r0.y);
        c += shBasisAt(d, 2) * decodeSh(r0.z);
        if (pc.sh_degree >= 2u) {
            uvec4 r1 = ROW_AT(rest_sh, base + 1u);
            c += shBasisAt(d, 3) * decodeSh(r0.w);
            c += shBasisAt(d, 4) * decodeSh(r1.x);
            c += shBasisAt(d, 5) * decodeSh(r1.y);
            c += shBasisAt(d, 6) * decodeSh(r1.z);
            c += shBasisAt(d, 7) * decodeSh(r1.w);
            if (pc.sh_degree >= 3u) {
                uvec4 r2 = ROW_AT(rest_sh, base + 2u);
                uvec4 r3 = ROW_AT(rest_sh, base + 3u);
                c += shBasisAt(d, 8) * decodeSh(r2.x);
                c += shBasisAt(d, 9) * decodeSh(r2.y);
                c += shBasisAt(d, 10) * decodeSh(r2.z);
                c += shBasisAt(d, 11) * decodeSh(r2.w);
                c += shBasisAt(d, 12) * decodeSh(r3.x);
                c += shBasisAt(d, 13) * decodeSh(r3.y);
                c += shBasisAt(d, 14) * decodeSh(r3.z);
            }
        }
    }
    return c;
}

#ifndef SPLIT_TILE
// Emit the exact ranges saved by the count pass, in slice order. Each
// byte contains two four-bit column offsets relative to the clipped box.
void emitCached(TileWalk g, uint spans, uint view, uint depth_key,
                uint splat, uint offset) {
    uint du = g.along_y ? pc.tiles_x : 1u;
    uint dv = g.along_y ? 1u : pc.tiles_x;
    uint base = view * pc.tiles_x * pc.tiles_y + uint(g.cut_lo.x) * du +
                uint(g.cut_lo.y) * dv;
    for (int u = g.cut_lo.x; u < g.cut_hi.x; ++u) {
        uint lo = spans & 15u;
        uint hi = (spans >> 4u) & 15u;
        spans >>= 8u;
        for (uint v = lo; v < hi; ++v) {
            keys.v[offset] = ((base + v * dv) << pc.depth_bits) | depth_key;
            vals.v[offset] = splat;
            ++offset;
        }
        base += du;
    }
}
#endif

#ifndef STEP_PROJECT
#include "clear_gradient.glsl"
#endif

// Make consecutive bits consecutive Gaussian indices, even when the
// subgroup lanes differ from the workgroup's local invocation order.
uint projectionIndex() {
    return gl_WorkGroupID.x * gl_WorkGroupSize.x +
           WAVE_WIDTH * gl_SubgroupID + gl_SubgroupInvocationID;
}

void projectBatch(uint index) {
    uint n = state.v[ST_N];
    ivec2 grid = ivec2(pc.tiles_x, pc.tiles_y);
    vec2 size = vec2(float(pc.width), float(pc.height));
    Gaussian g = loadGaussian(index);
    vec3 dc = ROW_AT(geom, 4u * index + 3u).xyz;
    uint depth_max = (1u << pc.depth_bits) - 1u;

    // One word per Gaussian: visible view mask in bits 0..7, followed
    // by three colour clamp bits per view. On dense draws append one
    // visibility word per 32 Gaussians and view for loss to read.
    uint flags = 0u;
    for (uint view = 0u; view < pc.views; view++) {
        Camera cam = loadCamera(pc.view_ids[view]);
        Footprint f = footprintOf(cam, g, size, grid);
        uint count = 0u;
        bool visible = false;
        uint spans = 0u;
        if (f.valid) {
            count = processTiles(f.walk, f.con_o, f.pix, grid,
                                 TILEWALK_COUNT, 0u, 0u, 0u, 0u, 0u, 0u,
                                 spans);
            visible = count != 0u ||
                      processTiles(f.walk, f.con_o, f.pix, grid,
                                   TILEWALK_TEST, 0u, 0u, 0u, 0u, 0u,
                                   0u, spans) != 0u;
        }

        uint splat = view * n + index;
        uint clamp_bits = 0u;
        if (visible) {
            if (count != 0u) {
                uint sb = 2u * splat;
                vec3 c = projectedColor(index, dc, g.p - cam.pos);
                c += vec3(0.5);
                clamp_bits = (c.x < 0.0 ? 1u : 0u) |
                             (c.y < 0.0 ? 2u : 0u) | (c.z < 0.0 ? 4u : 0u);
                c = max(c, vec3(0.0));
                WRITE_ROW(splats, sb, floatBitsToUint(vec4(f.pix, f.con_o.xy)));
                WRITE_ROW(splats, sb + 1u, uvec4(floatBitsToUint(f.con_o.z),
                        floatBitsToUint(log2(min(f.con_o.w, kMaxAlpha))),
                        packPair(c.xy), packPair(vec2(c.z, 0.0))));
            }
#ifndef STEP_PROJECT
            if ((pc.flags & FRAME_TRAIN) != 0u && !clearGradientsInLoss(n)) {
                clearGradient(splat);
            }
#endif
        }
        flags |= (uint(visible) << view) | (clamp_bits << (8u + 3u * view));
        uvec4 mask = waveBallot(visible);
        if (useVisibilityMasks(n) && clearGradientsInLoss(n) &&
            (pc.flags & FRAME_TRAIN) != 0u && WORD_LANE == 0u) {
            uint row = n + view * visibilityWords(n);
            splat_flags.v[row + index / 32u] = mask[WAVE_WORD];
        }
#ifndef STEP_PROJECT
        // Only the entropy regularizer uses the number visible per camera.
        if ((pc.flags & FRAME_ENTROPY) != 0u) {
#ifdef WIDE_SUBGROUP
            uint n_visible = subgroupAdd(uint(visible));
#else
            uint n_visible = uint(bitCount(mask.x));
#endif
            if (subgroupElect() && n_visible != 0u) {
                atomicAdd(state.v[ST_VISIBLE + view], n_visible);
            }
        }
#endif
        uint prefix = subgroupExclusiveAdd(count);
        uint total = subgroupAdd(count);
        uint base = 0u;
        if (subgroupElect() && total != 0u) {
            base = atomicAdd(state.v[ST_PAIRS], total);
        }
        uint offset = subgroupBroadcastFirst(base) + prefix;
        if (count != 0u && offset < pc.pair_cap) {
            if (count > pc.pair_cap - offset) {
                // Not enough room: pad with sentinels that sort to the end.
                for (uint i = offset; i < pc.pair_cap; i++) {
                    keys.v[i] = 0xffffffffu;
                    vals.v[i] = 0u;
                }
            } else {
                float q = f.depth / (f.depth + pc.depth_scale);
                uint depth_key = min(uint(q * float(1u << pc.depth_bits)),
                                     depth_max);
#ifdef PAGED_STORAGE
                uint large_capacity = uint(large.v.length()) / LARGE_STRIDE;
#else
                uint large_capacity = pc.aux3;
#endif
                uint slot = large_capacity;
#ifndef SPLIT_TILE
                ivec2 size_tiles = f.walk.cut_hi - f.walk.cut_lo;
                bool cached = size_tiles.x <= 4 && size_tiles.y <= 15;
#endif
                if (count > LARGE_THRESHOLD) {
                    slot = atomicAdd(state.v[ST_LARGE], 1u);
                }
                if (slot < large_capacity) {
                    uint b = slot * LARGE_STRIDE;
                    large.v[b + 0u] = splat;
                    large.v[b + 1u] = offset;
                    large.v[b + 2u] = count;
                    large.v[b + 3u] = depth_key;
                    large.v[b + 4u] = view;
                    large.v[b + 5u] = floatBitsToUint(f.con_o.x);
                    large.v[b + 6u] = floatBitsToUint(f.con_o.y);
                    large.v[b + 7u] = floatBitsToUint(f.con_o.z);
                    large.v[b + 8u] = floatBitsToUint(f.pix.x);
                    large.v[b + 9u] = floatBitsToUint(f.pix.y);
                    large.v[b + 10u] = floatBitsToUint(f.walk.disc);
                    large.v[b + 11u] = floatBitsToUint(f.walk.t);
                    large.v[b + 12u] = floatBitsToUint(f.walk.inv_a_v);
                    large.v[b + 13u] = floatBitsToUint(f.walk.lo.x);
                    large.v[b + 14u] = floatBitsToUint(f.walk.lo.y);
                    large.v[b + 15u] = floatBitsToUint(f.walk.hi.x);
                    large.v[b + 16u] = floatBitsToUint(f.walk.hi.y);
                    large.v[b + 17u] = floatBitsToUint(f.walk.u_at_v_lo);
                    large.v[b + 18u] = floatBitsToUint(f.walk.u_at_v_hi);
                    large.v[b + 19u] = uint(f.walk.cut_lo.x);
                    large.v[b + 20u] = uint(f.walk.cut_lo.y);
                    large.v[b + 21u] = uint(f.walk.cut_hi.x);
                    large.v[b + 22u] = uint(f.walk.cut_hi.y);
                    large.v[b + 23u] = f.walk.along_y ? 1u : 0u;
#ifndef SPLIT_TILE
                } else if (cached) {
                    emitCached(f.walk, spans, view, depth_key, splat, offset);
#endif
                } else {
                    processTiles(f.walk, f.con_o, f.pix, grid, TILEWALK_WRITE,
                                 offset, count,
                                 view * pc.tiles_x * pc.tiles_y, depth_key,
                                 pc.depth_bits, splat, spans);
                }
            }
        }
    }
    if ((pc.flags & FRAME_TRAIN) != 0u) {
        splat_flags.v[index] = flags;
    }
}
