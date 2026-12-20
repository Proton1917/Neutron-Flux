#pragma once
#include <algorithm>
#include <cmath>

namespace flux {

// Host-only policy. Keep the heuristic on ties and small timing differences.
struct Nvfp4Trial {
    static constexpr int MaxCandidates = 6;
    static constexpr int MinRows = 512;
    int measured = 0, selected = 0;
    float first_ms = 0, best_ms = 0;

    template <class Measure> void run(int found, Measure measure) {
        if (found < 2)
            return;
        for (int i = 0; i < found; ++i) {
            // One warmup followed by three timed launches. A rejected launch
            // or an invalid measurement disqualifies the whole candidate.
            float samples[3];
            bool ok = measure(i, nullptr);
            for (float &ms : samples)
                ok = ok && measure(i, &ms) && std::isfinite(ms) && ms > 0;
            if (!ok) {
                if (i == 0)
                    return; // No reliable comparison with the original choice.
                continue;
            }
            std::sort(samples, samples + 3);
            ++measured;
            float median = samples[1];
            if (i == 0) {
                first_ms = best_ms = median;
            } else if (median < best_ms && median < first_ms * 0.97f) {
                selected = i;
                best_ms = median;
            }
        }
    }
};

}
