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

    // Lock in: fisheye_project clamps negative peephole to 0 (safe default behavior)
    check("fisheye_project(r=0.5, fov=170, peep=-1) == peep=0",
          fisheye_project(0.5f, 170.0f, -1.0f),
          fisheye_project(0.5f, 170.0f, 0.0f));

    // Lock in: sample_bicubic normalises at borders. Build a small synthetic
    // constant-value image; bicubic sample at the centre should reproduce the
    // constant exactly (no bias).
    {
        const int W = 8, H = 8;
        float img[W*H*4];
        for (int i = 0; i < W*H*4; ++i) img[i] = 0.42f;
        // Centre of frame, mode-1 bicubic, channel R
        float r = sample_bicubic(img, W, H, 4.0f, 4.0f, 0);
        check("sample_bicubic constant=0.42 at centre returns 0.42",
              r, 0.42f, 1e-3f);
        // Near corner where many taps would fall outside frame
        float rCorner = sample_bicubic(img, W, H, 0.5f, 0.5f, 0);
        check("sample_bicubic constant=0.42 near corner returns 0.42 (wsum norm)",
              rCorner, 0.42f, 1e-3f);
    }

    // Lock in: sample_lanczos4 already normalises (verify with same pattern)
    {
        const int W = 8, H = 8;
        float img[W*H*4];
        for (int i = 0; i < W*H*4; ++i) img[i] = 0.42f;
        float r = sample_lanczos4(img, W, H, 4.0f, 4.0f, 0);
        check("sample_lanczos4 constant=0.42 at centre returns 0.42",
              r, 0.42f, 1e-3f);
    }

    // gaussian_weight: peak at x=0
    check("gaussian_weight(0, 1.0)",
          gaussian_weight(0.0f, 1.0f), 1.0f);

    // gaussian_weight: 3-sigma tail
    check("gaussian_weight(3, 1.0)",
          gaussian_weight(3.0f, 1.0f), std::exp(-4.5f), 1e-4f);

    // gaussian_weight: symmetric in sign (function is even)
    check("gaussian_weight(-2, 1.5) == gaussian_weight(2, 1.5)",
          gaussian_weight(-2.0f, 1.5f), gaussian_weight(2.0f, 1.5f));

    // bloom_threshold_softknee: below threshold returns 0
    check("bloom_threshold_softknee(0.3, 0.7, 0.5) below",
          bloom_threshold_softknee(0.3f, 0.7f, 0.5f), 0.0f);

    // bloom_threshold_softknee: midpoint of knee zone (quadratic ramp)
    // threshold=0.7, knee=0.5 -> kneeWidth=0.35, lower=0.35, upper=1.05.
    // luma=0.7 (== threshold, midpoint of knee) -> t=0.5, result = 0.25 * 0.35 = 0.0875
    check("bloom_threshold_softknee(0.7, 0.7, 0.5) knee midpoint",
          bloom_threshold_softknee(0.7f, 0.7f, 0.5f), 0.0875f, 1e-4f);

    // bloom_threshold_softknee: well above threshold returns (luma - threshold)
    // upper = threshold + threshold*knee = 0.7 + 0.35 = 1.05; use luma=1.5 (above 1.05)
    check("bloom_threshold_softknee(1.5, 0.7, 0.5) above",
          bloom_threshold_softknee(1.5f, 0.7f, 0.5f), 0.8f, 1e-4f);

    // sphere_project: Fusion v1.13 Taylor 5th-order polynomial, capped at 1.0.
    // r' = r + s * (0.5708*r - 0.6460*r^3 + 0.0797*r^5), clamped to [0, 1].
    check("sphere_project center r=0 -> 0",            sphere_project(0.0f, 1.0f), 0.0f, 1e-6f);
    check("sphere_project r=1 strength=1 identity",    sphere_project(1.0f, 1.0f), 1.0f, 1e-6f);
    check("sphere_project r=0.5 strength=1",           sphere_project(0.5f, 1.0f), 0.5f + 1.0f * (0.5708f*0.5f - 0.6460f*0.125f + 0.0797f*0.03125f), 1e-5f);
    check("sphere_project r=0.5 strength=0 identity",  sphere_project(0.5f, 0.0f), 0.5f, 1e-6f);
    check("sphere_project r=0.9 strength=1",           sphere_project(0.9f, 1.0f), 0.9f + 1.0f * (0.5708f*0.9f - 0.6460f*0.729f + 0.0797f*0.59049f), 1e-5f);
    check("sphere_project r=0.99 strength=3 capped 1", sphere_project(0.99f, 3.0f), 1.0f, 1e-5f);

    // ---- Generative Fisheye helpers ----
    const float PI = 3.14159265358979323846f;
    check("equisolid_inverse(0) -> 0",        equisolid_inverse(0.0f), 0.0f, 1e-6f);
    check("equisolid_inverse(1) -> PI/2",     equisolid_inverse(1.0f), PI*0.5f, 1e-5f);
    check("equisolid_inverse(0.5)",           equisolid_inverse(0.5f),
          2.0f*std::asin(0.5f*0.70710678f), 1e-5f);
    check("equisolid_forward(PI/2) -> 1",     equisolid_forward(PI*0.5f), 1.0f, 1e-5f);
    check("equisolid round-trip rho=0.5",     equisolid_forward(equisolid_inverse(0.5f)), 0.5f, 1e-5f);

    check("source_halfW(16:9)",  source_halfW(16.0f/9.0f), 0.87158f, 1e-4f);
    check("source_halfH(16:9)",  source_halfH(16.0f/9.0f), 0.49026f, 1e-4f);
    check("source_halfW(4:3)",   source_halfW(4.0f/3.0f),  0.80000f, 1e-4f);
    check("source_halfH(4:3)",   source_halfH(4.0f/3.0f),  0.60000f, 1e-4f);
    check("source_halfW(3:2)",   source_halfW(3.0f/2.0f),  0.83205f, 1e-4f);
    check("source_halfH(3:2)",   source_halfH(3.0f/2.0f),  0.55470f, 1e-4f);

    check("genfish_r_src(60deg, tan60) -> 1", genfish_r_src(PI/3.0f, std::tan(PI/3.0f)), 1.0f, 1e-4f);

    check("ring_boundary axis +x",   ring_boundary(1.0f, 0.0f, 0.8f, 0.6f), 0.8f, 1e-5f);
    check("ring_boundary 45deg",     ring_boundary(0.70710678f, 0.70710678f, 0.8f, 0.6f), 0.84853f, 1e-4f);

    if (g_failures == 0) {
        std::printf("\nAll math checks passed.\n");
        return 0;
    }
    std::printf("\n%d math check(s) FAILED.\n", g_failures);
    return 1;
}
