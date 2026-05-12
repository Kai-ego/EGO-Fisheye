// Standalone reference test for shared_math.h
// No CUDA, no OFX. Pure CPU host code with known reference values.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "../../src/kernels/shared_math.h"

static int g_failures = 0;

static void check(const char* name, float actual, float expected, float tol = 1e-4f) {
    float diff = std::fabs(actual - expected);
    if (diff <= tol) {
        std::printf("[ OK ]  %-40s actual=%.6f expected=%.6f\n", name, actual, expected);
    } else {
        std::printf("[FAIL]  %-40s actual=%.6f expected=%.6f diff=%.6f\n",
                    name, actual, expected, diff);
        ++g_failures;
    }
}

int main() {
    check("fisheye_project(r=0, fov=170, peep=0)",
          fisheye_project(0.0f, 170.0f, 0.0f), 0.0f);

    check("fisheye_project(r=1, fov=170, peep=0)",
          fisheye_project(1.0f, 170.0f, 0.0f), 1.0f);

    check("fisheye_project(r=0.5, fov=170, peep=0)",
          fisheye_project(0.5f, 170.0f, 0.0f), std::pow(0.5f, 3.567901f), 1e-3f);

    check("compute_band_gate(r=0, w=0.05)",
          compute_band_gate(0.0f, 0.05f), 0.0f);

    check("compute_band_gate(r=1, w=0.05)",
          compute_band_gate(1.0f, 0.05f), 1.0f);

    check("compute_band_gate(r=0.975, w=0.05)",
          compute_band_gate(0.975f, 0.05f), 0.5f);

    check("soft_alpha(r=0, soft=0.02)",
          soft_alpha(0.0f, 0.02f), 1.0f);

    check("soft_alpha(r=1, soft=0.02)",
          soft_alpha(1.0f, 0.02f), 0.0f);

    check("soft_alpha(r=0.99, soft=0.02)",
          soft_alpha(0.99f, 0.02f), 0.5f);

    check("lanczos4_weight(0)",
          lanczos4_weight(0.0f), 1.0f);

    check("lanczos4_weight(1)",
          lanczos4_weight(1.0f), 0.0f, 1e-3f);

    check("lanczos4_weight(4)",
          lanczos4_weight(4.0f), 0.0f);

    check("lanczos4_weight(5)",
          lanczos4_weight(5.0f), 0.0f);

    if (g_failures == 0) {
        std::printf("\nAll math checks passed.\n");
        return 0;
    }
    std::printf("\n%d math check(s) FAILED.\n", g_failures);
    return 1;
}
