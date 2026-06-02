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

    // Lock in: densified gauss_disk on a constant image returns the constant
    // (verifies the 17-tap weights normalise to /8.2). Centre of an 8x8 frame,
    // r=2 so all 16 ring taps stay in-bounds.
    {
        const int W = 8, H = 8;
        float img[W*H*4];
        for (int i = 0; i < W*H*4; ++i) img[i] = 0.42f;
        check("gauss_disk constant=0.42 (r=2) -> 0.42",
              gauss_disk(img, W, H, 4.0f, 4.0f, 0, 2.0f), 0.42f, 1e-3f);
        check("gauss_disk r<=0.01 -> sharp sample 0.42",
              gauss_disk(img, W, H, 4.0f, 4.0f, 0, 0.0f), 0.42f, 1e-3f);
    }

    // ---- Generative Fisheye helpers ----
    const float PI = 3.14159265358979323846f;
    check("equisolid_inverse(0) -> 0",        equisolid_inverse(0.0f, 0.70710678f), 0.0f, 1e-6f);
    check("equisolid_inverse(1) -> PI/2",     equisolid_inverse(1.0f, 0.70710678f), PI*0.5f, 1e-5f);
    check("equisolid_inverse(0.5)",           equisolid_inverse(0.5f, 0.70710678f),
          2.0f*std::asin(0.5f*0.70710678f), 1e-5f);
    check("equisolid_forward(PI/2) -> 1",     equisolid_forward(PI*0.5f, 0.70710678f), 1.0f, 1e-5f);
    check("equisolid round-trip rho=0.5",     equisolid_forward(equisolid_inverse(0.5f, 0.70710678f), 0.70710678f), 0.5f, 1e-5f);
    check("equisolid_forward(60deg, Fo=120) -> 1", equisolid_forward(PI/3.0f, 0.5f), 1.0f, 1e-5f);
    check("equisolid_inverse(1, Fo=120) -> 60deg", equisolid_inverse(1.0f, 0.5f), PI/3.0f, 1e-5f);

    check("source_halfW(16:9)",  source_halfW(16.0f/9.0f), 0.87158f, 1e-4f);
    check("source_halfH(16:9)",  source_halfH(16.0f/9.0f), 0.49026f, 1e-4f);
    check("source_halfW(4:3)",   source_halfW(4.0f/3.0f),  0.80000f, 1e-4f);
    check("source_halfH(4:3)",   source_halfH(4.0f/3.0f),  0.60000f, 1e-4f);
    check("source_halfW(3:2)",   source_halfW(3.0f/2.0f),  0.83205f, 1e-4f);
    check("source_halfH(3:2)",   source_halfH(3.0f/2.0f),  0.55470f, 1e-4f);

    check("genfish_r_src(60deg, tan60) -> 1", genfish_r_src(PI/3.0f, std::tan(PI/3.0f)), 1.0f, 1e-4f);

    check("ring_boundary axis +x",   ring_boundary(1.0f, 0.0f, 0.8f, 0.6f), 0.8f, 1e-5f);
    check("ring_boundary 45deg",     ring_boundary(0.70710678f, 0.70710678f, 0.8f, 0.6f), 0.84853f, 1e-4f);

    // ---- Optical post-FX helpers ----
    check("gaussian_weight(0,1) -> 1",        gaussian_weight(0.0f, 1.0f), 1.0f, 1e-6f);
    check("gaussian_weight(3,1) -> e^-4.5",   gaussian_weight(3.0f, 1.0f), std::exp(-4.5f), 1e-5f);
    check("vignette_factor(0,0.5) -> 1",      vignette_factor(0.0f, 0.5f), 1.0f, 1e-6f);
    check("vignette_factor(1,0.5) -> 0.5",    vignette_factor(1.0f, 0.5f), 0.5f, 1e-6f);
    check("vignette_factor(1,1) -> 0",        vignette_factor(1.0f, 1.0f), 0.0f, 1e-6f);
    check("fx_ramp(0,..) -> 0",               fx_ramp(0.0f, 0.5f, 10.0f), 0.0f, 1e-6f);
    check("fx_ramp(1,0.5,10) -> 5",           fx_ramp(1.0f, 0.5f, 10.0f), 5.0f, 1e-5f);
    check("fx_ramp(2,0.5,10) clamped -> 5",   fx_ramp(2.0f, 0.5f, 10.0f), 5.0f, 1e-5f);
    check("halo_rim_mask(0.85) -> 0",         halo_rim_mask(0.85f), 0.0f, 1e-6f);
    check("halo_rim_mask(1.0) -> 1",          halo_rim_mask(1.0f), 1.0f, 1e-6f);
    check("halo_rim_mask(0.925) -> 0.5",      halo_rim_mask(0.925f), 0.5f, 1e-5f);
    check("halo_bright(0.5,0.75) -> 0",       halo_bright(0.5f, 0.75f), 0.0f, 1e-6f);
    check("halo_bright(0.9,0.75) -> 0.15",    halo_bright(0.9f, 0.75f), 0.15f, 1e-5f);

    if (g_failures == 0) {
        std::printf("\nAll math checks passed.\n");
        return 0;
    }
    std::printf("\n%d math check(s) FAILED.\n", g_failures);
    return 1;
}
