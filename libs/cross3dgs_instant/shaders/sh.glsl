// Real spherical-harmonic rest basis (degrees 1..3) and its direction
// gradient, in the 3DGS coefficient order.

const float kShC1 = 0.4886025119029199;
const float kShC2[5] = float[5](1.0925484305920792, -1.0925484305920792,
                                0.31539156525252005, -1.0925484305920792,
                                0.5462742152960396);
const float kShC3[7] = float[7](-0.5900435899266435, 2.890611442640554,
                                -0.4570457994644658, 0.3731763325901154,
                                -0.4570457994644658, 1.445305721320277,
                                -0.5900435899266435);

// Rest basis function k alone; k is a literal at the call sites.
float shBasisAt(vec3 d, int k) {
    float x = d.x, y = d.y, z = d.z;
    switch (k) {
        case 0: return -kShC1 * y;
        case 1: return kShC1 * z;
        case 2: return -kShC1 * x;
        case 3: return kShC2[0] * x * y;
        case 4: return kShC2[1] * y * z;
        case 5: return kShC2[2] * (2.0 * z * z - x * x - y * y);
        case 6: return kShC2[3] * x * z;
        case 7: return kShC2[4] * (x * x - y * y);
        case 8: return kShC3[0] * y * (3.0 * x * x - y * y);
        case 9: return kShC3[1] * x * y * z;
        case 10: return kShC3[2] * y * (4.0 * z * z - x * x - y * y);
        case 11:
            return kShC3[3] * z * (2.0 * z * z - 3.0 * x * x - 3.0 * y * y);
        case 12: return kShC3[4] * x * (4.0 * z * z - x * x - y * y);
        case 13: return kShC3[5] * z * (x * x - y * y);
        default: return kShC3[6] * x * (x * x - 3.0 * y * y);
    }
}

vec3 shBasisGrad(vec3 d, int k) {
    float x = d.x, y = d.y, z = d.z;
    switch (k) {
        case 0: return vec3(0.0, -kShC1, 0.0);
        case 1: return vec3(0.0, 0.0, kShC1);
        case 2: return vec3(-kShC1, 0.0, 0.0);
        case 3: return kShC2[0] * vec3(y, x, 0.0);
        case 4: return kShC2[1] * vec3(0.0, z, y);
        case 5: return kShC2[2] * vec3(-2.0 * x, -2.0 * y, 4.0 * z);
        case 6: return kShC2[3] * vec3(z, 0.0, x);
        case 7: return kShC2[4] * vec3(2.0 * x, -2.0 * y, 0.0);
        case 8: return kShC3[0] * vec3(6.0 * x * y, 3.0 * (x * x - y * y), 0.0);
        case 9: return kShC3[1] * vec3(y * z, x * z, x * y);
        case 10:
            return kShC3[2] * vec3(-2.0 * x * y,
                                   4.0 * z * z - x * x - 3.0 * y * y,
                                   8.0 * y * z);
        case 11:
            return kShC3[3] * vec3(-6.0 * x * z, -6.0 * y * z,
                                   6.0 * z * z - 3.0 * x * x - 3.0 * y * y);
        case 12:
            return kShC3[4] * vec3(4.0 * z * z - 3.0 * x * x - y * y,
                                   -2.0 * x * y, 8.0 * x * z);
        case 13:
            return kShC3[5] * vec3(2.0 * x * z, -2.0 * y * z, x * x - y * y);
        default:
            return kShC3[6] * vec3(3.0 * (x * x - y * y), -6.0 * x * y, 0.0);
    }
}
