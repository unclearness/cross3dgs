// Distribute the same two separable convolutions over a complete strip.
// Each subgroup owns one or two rows. Three shared vec4 fields
// hold the four RGB moments, then the derivatives for the reverse filter.
const uint kRows = uint(LOSS_ROWS) + 4u;
const uint kArea = LOSS_LANES * kRows;
shared vec4 firstField[kArea];
shared vec4 secondField[kArea];
shared vec4 thirdField[kArea];

vec3 across(vec3 v, uint left, uint right) {
    return (subgroupShuffle(v, left) + subgroupShuffle(v, right)) + kRatio * v;
}

vec4 vertical(vec4 a, vec4 b, vec4 c) {
    return (a + kRatio * b) + c;
}

void tileLoss(uint image_base, uint target_base, float lambda_dssim,
              float lambda_l2, float inv_count) {
    uint lane = gl_SubgroupInvocationID;
    #ifdef WIDE_SUBGROUP
    uint i = gl_SubgroupID * 64u + lane;
#else
    uint i = gl_SubgroupID * LOSS_LANES + lane;
#endif
    uint row = i / LOSS_LANES;
    const uint mask = LOSS_LANES - 1u;
    uint col = i & mask;
    uint left = (lane & ~mask) | ((col - 1u) & mask);
    uint right = (lane & ~mask) | ((col + 1u) & mask);
    uint x = gl_WorkGroupID.x * LOSS_COLUMNS + col - 2u;
    uint y = gl_WorkGroupID.y * uint(LOSS_ROWS) + row - 2u;
    bool inside = x < pc.width && y < pc.height;
    uint pos = min(y * pc.width + x, pc.width * pc.height - 1u);
    uvec2 im = inside ? image.q[image_base + pos] : uvec2(0u);
    uint gt = inside ? targets.v[target_base + pos] : 0u;
    vec3 a = rgb(subgroupShuffle(im, left));
    vec3 b = rgb(im);
    vec3 c = rgb(subgroupShuffle(im, right));
    vec3 d = unpackUnorm4x8(subgroupShuffle(gt, left)).xyz;
    vec3 e = unpackUnorm4x8(gt).xyz;
    vec3 f = unpackUnorm4x8(subgroupShuffle(gt, right)).xyz;
    vec3 rx = kRatio * b, ry = kRatio * e;
    vec3 ss = (a * a + d * d) + (c * c + f * f) + (rx * b + ry * e);
    vec3 sp = a * d + c * f + rx * e;
    firstField[i] = vec4(a + c + rx, sp.x);
    secondField[i] = vec4(d + f + ry, sp.y);
    thirdField[i] = vec4(ss, sp.z);
    barrier();

    // The outer halo rows do not supply any final derivatives. Keep
    // all shared accesses bounded and all invocations at each barrier.
    uint m = clamp(i, LOSS_LANES, kArea - LOSS_LANES - 1u);
    vec4 qx = kEdge2 * vertical(firstField[m - LOSS_LANES], firstField[m], firstField[m + LOSS_LANES]);
    vec4 qy = kEdge2 * vertical(secondField[m - LOSS_LANES], secondField[m], secondField[m + LOSS_LANES]);
    vec4 qs = kEdge2 * vertical(thirdField[m - LOSS_LANES], thirdField[m], thirdField[m + LOSS_LANES]);
    vec3 dmu, ds1, ds12;
    ssimDerivatives(qx.xyz, qy.xyz, qs.xyz, vec3(qx.w, qy.w, qs.w), inside,
                    dmu, ds1, ds12);
    barrier();
    firstField[i] = vec4(across(dmu, left, right), 0.0);
    secondField[i] = vec4(across(ds1, left, right), 0.0);
    thirdField[i] = vec4(across(ds12, left, right), 0.0);
    barrier();

    if (!inside || col < 2u || col + 2u >= LOSS_LANES || row < 2u || row + 2u >= kRows) return;
    vec3 fm = vertical(firstField[i - LOSS_LANES], firstField[i], firstField[i + LOSS_LANES]).xyz;
    vec3 fs1 = vertical(secondField[i - LOSS_LANES], secondField[i], secondField[i + LOSS_LANES]).xyz;
    vec3 fs12 = vertical(thirdField[i - LOSS_LANES], thirdField[i], thirdField[i + LOSS_LANES]).xyz;
    storeGradient(image_base + pos, b, e, fm, fs1, fs12, lambda_dssim, lambda_l2,
                  inv_count, im.y);
}
