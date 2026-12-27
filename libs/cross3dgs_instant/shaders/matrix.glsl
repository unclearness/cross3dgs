// The KHR fragment component order is implementation-dependent. Enable this
// reduction only after matrix_check.comp verifies all outputs on this device.
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#pragma use_vulkan_memory_model

#define ACC coopmat<float, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>
#define A8 coopmat<float16_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseA>
#define A16 coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define B8 coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB>
#define B16 coopmat<float16_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseB>

// A lane from a four-lane group owns two adjacent elements of each
// 8-column block. The second row of fragments is eight rows below it.
vec4 multiply8(f16vec2 top, f16vec2 bottom, f16vec2 weight) {
    A8 a;
    B8 b;
    a[0] = top.x;    a[1] = top.y;
    a[2] = bottom.x; a[3] = bottom.y;
    b[0] = weight.x; b[1] = weight.y;
    ACC r = coopMatMulAdd(a, b, ACC(0.0));
    return vec4(r[0], r[1], r[2], r[3]);
}

vec4 multiply16(f16vec2 top_l, f16vec2 top_r, f16vec2 bottom_l,
                f16vec2 bottom_r, f16vec2 weight_l, f16vec2 weight_r) {
    A16 a;
    B16 b;
    a[0] = top_l.x;    a[1] = top_l.y;
    a[2] = top_r.x;    a[3] = top_r.y;
    a[4] = bottom_l.x; a[5] = bottom_l.y;
    a[6] = bottom_r.x; a[7] = bottom_r.y;
    b[0] = weight_l.x; b[1] = weight_l.y;
    b[2] = weight_r.x; b[3] = weight_r.y;
    ACC r = coopMatMulAdd(a, b, ACC(0.0));
    return vec4(r[0], r[1], r[2], r[3]);
}
