// Included by projection and loss after the gradient buffer declaration.
// Four projections can share one vec4 in the opacity plane. Write only
// the component this invocation owns.
void clearGradient(uint splat) {
    uint row = gradRow(splat);
    WRITE_ROW(grads, row, vec4(0.0));
    WRITE_ROW(grads, row + 1u, vec4(0.0));
    if (compactGrads()) {
        uint a = opacityBase(GRAD_CAPACITY(q, 3u)) + splat;
#ifdef PAGED_STORAGE
        uint index = a >> 2u;
#define CLEAR_OPACITY(element) element[a & 3u] = 0.0
        PAGE_ACCESS(CLEAR_OPACITY, grads, q)
#undef CLEAR_OPACITY
#else
        grads.q[a >> 2u][a & 3u] = 0.0;
#endif
    } else {
        WRITE_ROW(grads, row + 2u, vec4(0.0));
    }
}
