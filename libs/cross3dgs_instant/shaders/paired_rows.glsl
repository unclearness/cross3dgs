// The same reverse blend and row moments feed both reductions.
// Inputs are the current splat, row origin and live pixel pairs.
        float vx = a.z * dx + a.w * dy;
        float vy = a.w * dx + qc * dy;
        float power0 = (ob.x - vx * dx) - vy * dy;
        f16vec2 sr = f16vec2(0), sg = f16vec2(0), sb = f16vec2(0);
        f16vec2 sw = f16vec2(0), sw1 = f16vec2(0), sw2 = f16vec2(0);
        f16vec2 sx = f16vec2(0), sy = f16vec2(0);
        bool hit = false;
        for (int p = 0; p < kPairs; p++) {
            float dist = kCentre - float(p);
            vec2 i = vec2(-dist, dist);
            vec2 power;
            if (freq) {
                // Keep the original row-zero reference and operation order
                // at the hard visibility gate.
                i = vec2(2 * p, 2 * p + 1);
                float step1 = -2.0 * vy - qc;
                float step2 = -2.0 * qc;
                power = (power0 + i * step1) + 0.5 * i * (i - 1.0) * step2;
            } else {
                float pivot = power0 - (dist * dist) * qc;
                power = pivot - (2.0 * i) * vy;
            }
            bvec2 live = greaterThanEqual(power, vec2(kMinAlphaLog2));
            bvec2 in_range = greaterThan(ends[p], f16vec2(k));
            live = bvec2(live.x && in_range.x, live.y && in_range.y);
            vec2 a32 = mix(vec2(0.0), exp2(min(power, vec2(ob.x))), live);
            f16vec2 alpha = f16vec2(a32);
            f16vec2 w;
            if (freq) {
                probe_T[p] = min(probe_T[p] / (vec2(1.0) - a32), vec2(128.0));
                w = f16vec2(a32 * probe_T[p]);
                hit = hit || (live.x && probe_T[p].x > gate) ||
                            (live.y && probe_T[p].y > gate);
            } else {
                // T_before = T_after + T_after * alpha/(1-alpha). Rounding
                // the correction instead of a factor near one limits the
                // error accumulated over the 64 reverse steps.
                f16vec2 corr = alpha / (f16vec2(1.0) - alpha);
                trans[p] = min(fma(corr, trans[p], trans[p]), f16vec2(128.0));
                w = alpha * trans[p];
            }
            sr += w * dr[p];
            sg += w * dg[p];
            sb += w * db[p];
            f16vec2 delta = f16vec2(color.r) * dr[p] - behind[p];
            delta += f16vec2(color.g) * dg[p];
            delta += f16vec2(color.b) * db[p];
            behind[p] += alpha * delta;
            f16vec2 weight = w * delta;
            sw += weight;
            sw1 = fma(weight, f16vec2(i), sw1);
            sw2 = fma(weight, f16vec2(i * i), sw2);
            if (stats) {
                sx += abs(weight) * abs(f16vec2(vx) + f16vec2(a.w) * f16vec2(i));
                sy += abs(weight) * abs(f16vec2(vy) + f16vec2(qc) * f16vec2(i));
            }
        }
