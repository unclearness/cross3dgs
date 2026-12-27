#ifndef GRAD_BINDING
#define GRAD_BINDING 5
#endif
// Atomic float addition for devices without shaderBufferFloat32AtomicAdd.
// Start with the common freshly cleared value. On contention use the bits
// returned by CAS, including for signed zero and non-finite values.
#ifdef EMULATE_FLOAT_ADD
LARGE_RW(GRAD_BINDING, Grads, uint, v, grads)
void addGradient(uint dst, float delta) {
    uint current = 0u;
    for (;;) {
        uint expected = current;
        uint next = floatBitsToUint(uintBitsToFloat(expected) + delta);
#ifdef PAGED_STORAGE
        uint index = dst;
#define CAS_GRADIENT(element) current = atomicCompSwap(element, expected, next)
        PAGE_ACCESS(CAS_GRADIENT, grads, v)
#undef CAS_GRADIENT
#else
        current = atomicCompSwap(grads.v[dst], expected, next);
#endif
        if (current == expected) break;
    }
}
#else
LARGE_RW(GRAD_BINDING, Grads, float, v, grads)
void addGradient(uint dst, float delta) {
#ifdef PAGED_STORAGE
    uint index = dst;
#define ADD_GRADIENT(element) atomicAdd(element, delta)
    PAGE_ACCESS(ADD_GRADIENT, grads, v)
#undef ADD_GRADIENT
#else
    atomicAdd(grads.v[dst], delta);
#endif
}
#endif
