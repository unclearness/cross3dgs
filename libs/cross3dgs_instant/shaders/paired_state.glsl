// Shared by the cooperative-matrix and paired subgroup reductions.
// Initialize once per bucket from the reconstructed pixel state.
    float gate = 128.0 * uintBitsToFloat(pc.aux2);
    // Frequency probes compare T against a hard gate. Keep T in FP32 on
    // those iterations to reduce the error near the visibility threshold.
    vec2 probe_T[kPairs];
    f16vec2 dr[kPairs], dg[kPairs], db[kPairs];
    f16vec2 trans[kPairs], behind[kPairs], ends[kPairs];
    for (int p = 0; p < kPairs; p++) {
        // Mirror about the centre to share the even terms. Visibility
        // probes retain adjacent pairs and their previous accumulation order.
        int top = freq ? 2 * p : p;
        int other = freq ? top + 1 : kRows - 1 - p;
        dr[p] = f16vec2(dlp[top].r, dlp[other].r);
        dg[p] = f16vec2(dlp[top].g, dlp[other].g);
        db[p] = f16vec2(dlp[top].b, dlp[other].b);
        vec2 t = vec2(T[top], T[other]) * 128.0;
        if (freq) {
            probe_T[p] = t;
        } else {
            trans[p] = f16vec2(t);
        }
        behind[p] = f16vec2(vec2(rec[top], rec[other]));
        // All local end positions are integers in [0,64], exact in FP16.
        ends[p] = f16vec2(end[top], end[other]);
    }
