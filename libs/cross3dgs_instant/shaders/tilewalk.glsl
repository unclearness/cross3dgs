// Exact ellipse/tile walk of InstantGS (rasterizer/tile_walk.cuh).
// `con_o` is (Qa, Qb, Qc, opacity) with Q = 0.5*log2(e)*conic, so that
// alpha = opacity * 2^(-d^T Q d).  Tiles are assigned when they intersect
// d^T Q d <= compact_mult * log2(256 * opacity), clipped to the tiles holding
// a pixel centre inside the full alpha >= 1/256 box.
// Define TILEWALK_EMIT before including to get the emitting variant, which
// writes into buffers `keys { uint v[]; }` and `vals { uint v[]; }`.
// The slice arithmetic is `precise`, so the sequential walk and the per-slice
// evaluation of cutSliceTiles agree bit for bit, also across kernels.

struct TileWalk {
    bool valid;
    bool along_y;
#ifdef SPLIT_TILE
    int first_pixel, last_pixel;
#endif
    float disc;
    float t;
    float inv_a_v;
    vec2 lo;
    vec2 hi;
    float u_at_v_lo;
    float u_at_v_hi;
    ivec2 rect_lo;
    ivec2 rect_hi;
    ivec2 cut_lo;
    ivec2 cut_hi;
};

vec2 ellipseIntersection(vec4 con_o, TileWalk g, vec2 p, float u_line) {
    precise float h = u_line - (g.along_y ? p.y : p.x);
    float a_v = g.along_y ? con_o.x : con_o.z;
    // A tile edge at a rounded projection limit can lie just beyond tangency.
    precise float root = sqrt(max(0.0, g.disc * h * h + g.t * a_v));
    float p_v = g.along_y ? p.x : p.y;
    precise vec2 span = vec2((-con_o.y * h - root) * g.inv_a_v + p_v,
                             (-con_o.y * h + root) * g.inv_a_v + p_v);
    return span;
}

// Float-to-int conversion that stays defined for huge footprints.
int safeInt(float v) {
    return int(clamp(v, -1.0e6, 1.0e6));
}

ivec2 sliceTiles(TileWalk g, float u0, float u1, vec2 lower, vec2 upper,
                 float inv_tile_v, ivec2 rect_lo, ivec2 rect_hi) {
    bool holds_v_lo = u0 <= g.u_at_v_lo && g.u_at_v_lo < u1;
    bool holds_v_hi = u0 <= g.u_at_v_hi && g.u_at_v_hi < u1;
    float v_lo = holds_v_lo ? g.lo.y : min(lower.x, upper.x);
    float v_hi = holds_v_hi ? g.hi.y : max(lower.y, upper.y);
    precise float tile_lo = v_lo * inv_tile_v;
    precise float tile_hi = v_hi * inv_tile_v + 1.0;
    return ivec2(max(rect_lo.y, min(rect_hi.y, safeInt(tile_lo))),
                 min(rect_hi.y, max(rect_lo.y, safeInt(tile_hi))));
}

// What the sequential walk over the cut rectangle holds as `upper` once it
// has passed the slice boundary `boundary`.
vec2 cutBoundarySpan(TileWalk g, vec4 con_o, vec2 p, float boundary,
                     float tile_u) {
    if (boundary <= g.hi.x) {
        return ellipseIntersection(con_o, g, p, boundary);
    }
    float last = floor(g.hi.x / tile_u) * tile_u;
    if (last >= float(g.cut_lo.x + 1) * tile_u) {
        return ellipseIntersection(con_o, g, p, last);
    }
    return vec2(g.hi.y, g.lo.y);
}

// Tile interval of slice `u` of the cut rectangle, computed independently of
// the other slices: the COUNT / WRITE walk of processTiles, one slice at a
// time.
ivec2 cutSliceTiles(TileWalk g, vec4 con_o, vec2 p, int u) {
    float tile_u = g.along_y ? float(TILE_H) : float(TILE_W);
    float inv_tile_v = g.along_y ? 1.0 / float(TILE_W) : 1.0 / float(TILE_H);
    float u0 = float(u) * tile_u;
    float u1 = u0 + tile_u;
    vec2 lower;
    if (u == g.cut_lo.x) {
        lower = g.lo.x <= u0 ? ellipseIntersection(con_o, g, p, u0)
                             : vec2(g.hi.y, g.lo.y);
    } else {
        lower = cutBoundarySpan(g, con_o, p, u0, tile_u);
    }
    vec2 upper = cutBoundarySpan(g, con_o, p, u1, tile_u);
    return sliceTiles(g, u0, u1, lower, upper, inv_tile_v, g.cut_lo, g.cut_hi);
}

ivec2 swapIf(bool swap, ivec2 v) {
    return swap ? v.yx : v;
}

vec2 swapIf(bool swap, vec2 v) {
    return swap ? v.yx : v;
}

TileWalk prepareTileWalk(vec2 p, vec4 con_o, ivec2 grid, float compact_mult,
                         vec2 last_pixel) {
    TileWalk g;
    g.valid = false;
    g.along_y = false;
#ifdef SPLIT_TILE
    g.first_pixel = 0;
    g.last_pixel = 0;
#endif
    g.disc = 0.0;
    g.t = 0.0;
    g.inv_a_v = 0.0;
    g.lo = vec2(0.0);
    g.hi = vec2(0.0);
    g.u_at_v_lo = 0.0;
    g.u_at_v_hi = 0.0;
    g.rect_lo = ivec2(0);
    g.rect_hi = ivec2(0);
    g.cut_lo = ivec2(0);
    g.cut_hi = ivec2(0);

    float disc = con_o.y * con_o.y - con_o.x * con_o.z;
    float t_full = log2(con_o.w * 256.0);
    float t = compact_mult * t_full;
    bool finite_centre = !isnan(p.x) && !isnan(p.y) && abs(p.x) < 1.0e6 &&
                         abs(p.y) < 1.0e6;
    if (!(finite_centre && con_o.x > 0.0 && disc < 0.0 && !isinf(disc) &&
          !isnan(disc) && t >= 0.0 && !isinf(t) && !isnan(t))) {
        return g;
    }
    // For q^T Q q <= t the squared coordinate radii are the diagonal of
    // t * Q^-1.
    float inv_neg_disc = 1.0 / (-disc);
    float scale = t * inv_neg_disc;
    vec2 radius = vec2(sqrt(scale * con_o.z), sqrt(scale * con_o.x));
    vec2 lo = p - radius;
    vec2 hi = p + radius;
    ivec2 rect_lo =
            ivec2(clamp(safeInt(lo.x / float(TILE_W)), 0, grid.x),
                  clamp(safeInt(lo.y / float(TILE_H)), 0, grid.y));
    ivec2 rect_hi =
            ivec2(clamp(safeInt(hi.x / float(TILE_W) + 1.0), 0, grid.x),
                  clamp(safeInt(hi.y / float(TILE_H) + 1.0), 0, grid.y));
    int tiles_x = rect_hi.x - rect_lo.x;
    int tiles_y = rect_hi.y - rect_lo.y;
    if (tiles_x * tiles_y == 0) {
        return g;
    }
    const float kCutoffMarginBase = 0.0625;
    const float kCutoffMarginTerms = 1.0 / 262144.0;
    float cut_t = t_full + kCutoffMarginBase +
                  kCutoffMarginTerms *
                          (8.0 * con_o.x * con_o.z * inv_neg_disc * t_full +
                           256.0 * con_o.x + 64.0 * con_o.z);
    float half_x = sqrt(cut_t * con_o.z * inv_neg_disc);
    float half_y = sqrt(cut_t * con_o.x * inv_neg_disc);
    ivec2 pix_min = ivec2(safeInt(max(ceil(p.x - half_x), 0.0)),
                          safeInt(max(ceil(p.y - half_y), 0.0)));
    ivec2 pix_max = ivec2(safeInt(min(floor(p.x + half_x), last_pixel.x)),
                          safeInt(min(floor(p.y + half_y), last_pixel.y)));
    ivec2 cut_lo = ivec2(max(rect_lo.x, pix_min.x >> 4),
                         max(rect_lo.y, pix_min.y >> 3));
    ivec2 cut_hi = ivec2(min(rect_hi.x, (pix_max.x >> 4) + 1),
                         min(rect_hi.y, (pix_max.y >> 3) + 1));
    if (pix_min.x > pix_max.x || pix_min.y > pix_max.y) {
        cut_hi.x = cut_lo.x;
    }
#ifdef SPLIT_TILE
    // Retain the full alpha bounds, including the same numerical margin.
    // Only the small, serial pair emitter needs the extra information.
    g.first_pixel = pix_min.x;
    g.last_pixel = pix_max.x;
#endif
    bool along_y = tiles_y < tiles_x;
    // At each v extremum the u derivative vanishes: a_u*du + b*dv = 0.
    float u = along_y ? p.y : p.x;
    float radius_v = along_y ? radius.x : radius.y;
    float inv_a_u = 1.0 / (along_y ? con_o.z : con_o.x);
    float shift = con_o.y * radius_v * inv_a_u;
    g.along_y = along_y;
    g.disc = disc;
    g.t = t;
    g.inv_a_v = 1.0 / (along_y ? con_o.x : con_o.z);
    g.lo = swapIf(along_y, lo);
    g.hi = swapIf(along_y, hi);
    g.u_at_v_lo = u + shift;
    g.u_at_v_hi = u - shift;
    g.rect_lo = swapIf(along_y, rect_lo);
    g.rect_hi = swapIf(along_y, rect_hi);
    g.cut_lo = swapIf(along_y, cut_lo);
    g.cut_hi = swapIf(along_y, cut_hi);
    g.valid = true;
    return g;
}

#define TILEWALK_COUNT 0
#define TILEWALK_TEST 1
#define TILEWALK_WRITE 2

// Returns the number of tiles touched.  In WRITE mode it stores up to
// `max_emit` (key, value) pairs starting at `offset`.
uint processTiles(TileWalk g, vec4 con_o, vec2 p, ivec2 grid, int mode,
                  uint offset, uint max_emit, uint tile_base, uint depth_key,
                  uint depth_bits, uint value, inout uint spans) {
    ivec2 rect_lo = mode == TILEWALK_TEST ? g.rect_lo : g.cut_lo;
    ivec2 rect_hi = mode == TILEWALK_TEST ? g.rect_hi : g.cut_hi;
    float tile_u = g.along_y ? float(TILE_H) : float(TILE_W);
    float inv_tile_v = g.along_y ? 1.0 / float(TILE_W) : 1.0 / float(TILE_H);
    vec2 empty_span = vec2(g.hi.y, g.lo.y);
    float u0 = float(rect_lo.x) * tile_u;
    vec2 lower = g.lo.x <= u0 ? ellipseIntersection(con_o, g, p, u0)
                              : empty_span;
    vec2 upper = empty_span;
    uint touched = 0u;
    for (int u = rect_lo.x; u < rect_hi.x; ++u) {
        float u1 = u0 + tile_u;
        if (u1 <= g.hi.x) {
            upper = ellipseIntersection(con_o, g, p, u1);
        }
        ivec2 tiles = sliceTiles(g, u0, u1, lower, upper, inv_tile_v, rect_lo,
                                 rect_hi);
#ifdef TILEWALK_EMIT
        if (mode == TILEWALK_WRITE) {
            for (int v = tiles.x; v < tiles.y; ++v) {
                if (++touched <= max_emit) {
                    uint tile = g.along_y ? uint(u * grid.x + v)
                                          : uint(v * grid.x + u);
                    keys.v[offset] = ((tile_base + tile) << depth_bits) |
                                     depth_key;
#ifdef SPLIT_TILE
                    int mid = (g.along_y ? v : u) * TILE_W + TILE_W / 2;
                    vals.v[offset] = value | (g.first_pixel >= mid ? SKIP_LEFT : 0u) |
                                     (g.last_pixel < mid ? SKIP_RIGHT : 0u);
#else
                    vals.v[offset] = value;
#endif
                    offset++;
                }
            }
        } else
#endif
        {
#ifndef SPLIT_TILE
            // The emitter uses these offsets only if the entire box fits
            // in four slices of 15 columns. Bound the shift for larger boxes.
            if (mode == TILEWALK_COUNT) {
                uvec2 limits = uvec2(tiles - rect_lo.y);
                uint span = limits.x | (limits.y << 4u);
                spans |= span << (8u * (uint(u - rect_lo.x) & 3u));
            }
#endif
            touched += uint(max(0, tiles.y - tiles.x));
        }
        if (mode == TILEWALK_TEST && touched != 0u) {
            break;
        }
        lower = upper;
        u0 = u1;
    }
    return touched;
}
