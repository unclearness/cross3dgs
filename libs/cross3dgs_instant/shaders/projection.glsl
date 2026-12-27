// Camera / Gaussian loading and the InstantGS projection.
// Requires buffers `cams { float v[]; }` and `geom { float v[]; }`, or
// `geom { vec4 q[]; }` when GEOM_VEC4 is defined.

struct Camera {
    vec3 r0;
    vec3 r1;
    vec3 r2;
    vec3 t;
    vec3 pos;
    float tanx;
    float tany;
#ifdef OFFSET_PRINCIPAL_POINT
    vec2 principal_offset;
    vec2 guard_min;
    vec2 guard_max;
#endif
};

Camera loadCamera(uint id) {
    uint b = id * CAM_STRIDE;
    Camera c;
    c.r0 = vec3(cams.v[b + 0u], cams.v[b + 1u], cams.v[b + 2u]);
    c.r1 = vec3(cams.v[b + 4u], cams.v[b + 5u], cams.v[b + 6u]);
    c.r2 = vec3(cams.v[b + 8u], cams.v[b + 9u], cams.v[b + 10u]);
    c.t = vec3(cams.v[b + 3u], cams.v[b + 7u], cams.v[b + 11u]);
    c.pos = vec3(cams.v[b + 12u], cams.v[b + 13u], cams.v[b + 14u]);
    c.tanx = cams.v[b + 15u];
    c.tany = cams.v[b + 16u];
#ifdef OFFSET_PRINCIPAL_POINT
    c.principal_offset = vec2(cams.v[b + 17u], cams.v[b + 18u]);
    // Centre the covariance guard on the image, even when the optical
    // axis misses the centre. Use the same bounds for its derivative.
    vec2 tan_fov = vec2(c.tanx, c.tany);
    vec2 shift = -2.0 * c.principal_offset * tan_fov;
    c.guard_min = shift - kFrustumGuard * tan_fov;
    c.guard_max = shift + kFrustumGuard * tan_fov;
#endif
    return c;
}

struct Gaussian {
    vec3 p;
    float opacity_raw;
    vec3 log_scale;
    vec3 scale;
    vec4 q;          // normalized, w first
    float inv_norm;
    bool q_clamped;
    vec3 c0;         // rotation columns (principal axes)
    vec3 c1;
    vec3 c2;
};

void rotationColumns(vec4 q, out vec3 c0, out vec3 c1, out vec3 c2) {
    float w = q.x, x = q.y, y = q.z, z = q.w;
    c0 = vec3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z),
              2.0 * (x * z - w * y));
    c1 = vec3(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z),
              2.0 * (y * z + w * x));
    c2 = vec3(2.0 * (x * z + w * y), 2.0 * (y * z - w * x),
              1.0 - 2.0 * (x * x + y * y));
}

// Builds a Gaussian from the first three rows of its geometry record.
Gaussian makeGaussian(vec4 row0, vec4 row1, vec4 raw) {
    Gaussian g;
    g.p = row0.xyz;
    g.opacity_raw = row0.w;
    g.log_scale = row1.xyz;
    g.scale = exp(g.log_scale);
    float norm2 = dot(raw, raw);
    g.q_clamped = norm2 < 1e-24;
    g.inv_norm = inversesqrt(max(norm2, 1e-24));
    g.q = raw * g.inv_norm;
    rotationColumns(g.q, g.c0, g.c1, g.c2);
    return g;
}

Gaussian loadGaussian(uint index) {
#ifdef GEOM_VEC4
    return makeGaussian(ROW_AT(geom, 4u * index), ROW_AT(geom, 4u * index + 1u),
                        ROW_AT(geom, 4u * index + 2u));
#else
    uint b = index * GEOM_STRIDE;
    return makeGaussian(
            vec4(WORD_AT(geom, b + 0u), WORD_AT(geom, b + 1u), WORD_AT(geom, b + 2u),
                 WORD_AT(geom, b + 3u)),
            vec4(WORD_AT(geom, b + 4u), WORD_AT(geom, b + 5u), WORD_AT(geom, b + 6u), 0.0),
            vec4(WORD_AT(geom, b + 8u), WORD_AT(geom, b + 9u), WORD_AT(geom, b + 10u),
                 WORD_AT(geom, b + 11u)));
#endif
}

struct Projection {
    bool front;
    vec3 tv;
    float inv_z;
    vec2 ratio;
    vec2 focal;
    vec2 pix;
    vec3 T0;
    vec3 T1;
    vec3 u0;
    vec3 u1;
    vec3 cov;       // unfiltered xx, xy, yy
    float det_unf;  // floored unfiltered determinant
    float det;      // filtered determinant
    vec3 conic;
    float opacity;  // antialias-compensated opacity
};

vec3 scaledLocal(Gaussian g, vec3 v) {
    return g.scale * vec3(dot(g.c0, v), dot(g.c1, v), dot(g.c2, v));
}

Projection projectGaussian(Camera cam, Gaussian g, vec2 size) {
    Projection r;
    r.tv = vec3(dot(cam.r0, g.p), dot(cam.r1, g.p), dot(cam.r2, g.p)) + cam.t;
    r.front = r.tv.z > kNearPlane;
    r.inv_z = r.front ? 1.0 / r.tv.z : 0.0;
    r.focal = vec2(size.x / (2.0 * cam.tanx), size.y / (2.0 * cam.tany));
    r.ratio = r.tv.xy * r.inv_z;
    r.pix = r.focal * r.ratio + 0.5 * (size - vec2(1.0));
#ifdef OFFSET_PRINCIPAL_POINT
    r.pix += size * cam.principal_offset;
    vec2 cr = clamp(r.ratio, cam.guard_min, cam.guard_max);
#else
    vec2 lim = kFrustumGuard * vec2(cam.tanx, cam.tany);
    vec2 cr = clamp(r.ratio, -lim, lim);
#endif
    float J00 = r.focal.x * r.inv_z;
    float J02 = -r.focal.x * cr.x * r.inv_z;
    float J11 = r.focal.y * r.inv_z;
    float J12 = -r.focal.y * cr.y * r.inv_z;
    r.T0 = J00 * cam.r0 + J02 * cam.r2;
    r.T1 = J11 * cam.r1 + J12 * cam.r2;
    r.u0 = scaledLocal(g, r.T0);
    r.u1 = scaledLocal(g, r.T1);
    r.cov = vec3(dot(r.u0, r.u0), dot(r.u0, r.u1), dot(r.u1, r.u1));
    r.det_unf = max(1e-6, r.cov.x * r.cov.z - r.cov.y * r.cov.y);
    float a = r.cov.x + kFilterVariance;
    float c = r.cov.z + kFilterVariance;
    r.det = a * c - r.cov.y * r.cov.y;
    float inv_det = r.det != 0.0 ? 1.0 / r.det : 0.0;
    r.conic = vec3(c * inv_det, -r.cov.y * inv_det, a * inv_det);
    r.opacity = sigmoid(g.opacity_raw) * sqrt(r.det_unf * inv_det);
    return r;
}
