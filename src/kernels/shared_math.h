#ifndef DOMELENS_SHARED_MATH_H
#define DOMELENS_SHARED_MATH_H

#include <math.h>

#ifdef __CUDACC__
  #define DLF_DEV_HOST __device__ __host__ inline
#else
  #define DLF_DEV_HOST static inline
#endif

DLF_DEV_HOST float compute_radial(float u, float v, float s1, float s2, float viewRadius) {
    float dx = (u - 0.5f) * 2.0f * s1;
    float dy = (v - 0.5f) * 2.0f * s2;
    float r = sqrtf(dx*dx + dy*dy);
    return r / fmaxf(viewRadius, 0.001f);
}

DLF_DEV_HOST float compute_theta(float u, float v) {
    return atan2f(v - 0.5f, u - 0.5f);
}

DLF_DEV_HOST float fisheye_project(float radial, float fov, float peephole) {
    if (radial <= 0.0f) return 0.0f;
    float p = fmaxf(peephole, 0.0f);
    float exponent = 1.0f + (fov*fov/8100.0f - 1.0f) * powf(radial, p * 8.0f);
    return powf(radial, exponent);
}

// Convenience overload: no peephole (v1.1+ removed Center Compensation).
DLF_DEV_HOST float fisheye_project(float radial, float fov) {
    return fisheye_project(radial, fov, 0.0f);
}

// Glass-ball projection (Fusion v1.13 macro's Taylor 5th-order polynomial).
// strength=0 -> identity. strength=1.0 -> classic glass ball (mild bulge,
// strong only near sphere edge). Capped at 1.0 (sphere edge in unit-sphere
// coords) so caller can sample from up to ~frame edge without OOB.
// vrad is intentionally NOT used here — vrad only controls screen sphere size
// in compute_radial. The sample formula uses a fixed 0.99 inset, decoupled
// from vrad. This matches Fusion's design.
DLF_DEV_HOST float sphere_project(float radial, float strength) {
    if (radial <= 0.0f) return 0.0f;
    if (radial >= 1.0f) return radial;
    float r3 = radial * radial * radial;
    float r5 = r3 * radial * radial;
    float proj = radial + strength * (0.5708f * radial - 0.6460f * r3 + 0.0797f * r5);
    return fminf(proj, 1.0f);
}

DLF_DEV_HOST float compute_band_gate(float radial, float edgeWidth) {
    float w = fmaxf(edgeWidth, 0.001f);
    float t = (radial + w - 1.0f) / w;
    if (t < 0.0f) return 0.0f;
    if (t > 1.0f) return 1.0f;
    return t;
}

DLF_DEV_HOST float soft_alpha(float radial, float softness) {
    float s = fmaxf(softness, 0.001f);
    float a = (1.0f - radial) / s;
    if (a < 0.0f) return 0.0f;
    if (a > 1.0f) return 1.0f;
    return a;
}

DLF_DEV_HOST float sample_bilinear(const float* img, int W, int H, float fx, float fy, int c) {
    fx -= 0.5f; fy -= 0.5f;
    int x0 = (int)floorf(fx); int x1 = x0 + 1;
    int y0 = (int)floorf(fy); int y1 = y0 + 1;
    if (x0 < 0 || x1 >= W || y0 < 0 || y1 >= H) return 0.0f;
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;
    int i00 = (y0*W + x0)*4 + c;
    int i10 = (y0*W + x1)*4 + c;
    int i01 = (y1*W + x0)*4 + c;
    int i11 = (y1*W + x1)*4 + c;
    return img[i00]*(1.f-tx)*(1.f-ty) + img[i10]*tx*(1.f-ty)
         + img[i01]*(1.f-tx)*ty       + img[i11]*tx*ty;
}

DLF_DEV_HOST float mitchell_weight(float x) {
    x = fabsf(x);
    const float B = 1.0f/3.0f;
    const float C = 1.0f/3.0f;
    float x2 = x*x, x3 = x2*x;
    if (x < 1.0f)
        return ((12.0f - 9.0f*B - 6.0f*C)*x3
              + (-18.0f + 12.0f*B + 6.0f*C)*x2
              + (6.0f - 2.0f*B)) / 6.0f;
    if (x < 2.0f)
        return ((-B - 6.0f*C)*x3
              + (6.0f*B + 30.0f*C)*x2
              + (-12.0f*B - 48.0f*C)*x
              + (8.0f*B + 24.0f*C)) / 6.0f;
    return 0.0f;
}

DLF_DEV_HOST float sample_bicubic(const float* img, int W, int H, float fx, float fy, int c) {
    fx -= 0.5f; fy -= 0.5f;
    int ix = (int)floorf(fx);
    int iy = (int)floorf(fy);
    float dx = fx - (float)ix;
    float dy = fy - (float)iy;
    float sum = 0.0f;
    float wsum = 0.0f;
    for (int j = -1; j <= 2; ++j) {
        int yy = iy + j;
        if (yy < 0 || yy >= H) continue;
        float wy = mitchell_weight((float)j - dy);
        for (int i = -1; i <= 2; ++i) {
            int xx = ix + i;
            if (xx < 0 || xx >= W) continue;
            float wx = mitchell_weight((float)i - dx);
            float w = wx * wy;
            sum  += img[(yy*W + xx)*4 + c] * w;
            wsum += w;
        }
    }
    return (wsum > 1e-6f) ? sum / wsum : 0.0f;
}

DLF_DEV_HOST float lanczos4_weight(float x) {
    x = fabsf(x);
    if (x >= 4.0f) return 0.0f;
    if (x < 1e-6f) return 1.0f;
    const float PI = 3.14159265358979323846f;
    float a = PI * x;
    float b = a * 0.25f;
    return (sinf(a) / a) * (sinf(b) / b);
}

DLF_DEV_HOST float sample_lanczos4(const float* img, int W, int H, float fx, float fy, int c) {
    fx -= 0.5f; fy -= 0.5f;
    int ix = (int)floorf(fx);
    int iy = (int)floorf(fy);
    float dx = fx - (float)ix;
    float dy = fy - (float)iy;
    float sum = 0.0f;
    float wsum = 0.0f;
    for (int j = -3; j <= 4; ++j) {
        int yy = iy + j;
        if (yy < 0 || yy >= H) continue;
        float wy = lanczos4_weight((float)j - dy);
        for (int i = -3; i <= 4; ++i) {
            int xx = ix + i;
            if (xx < 0 || xx >= W) continue;
            float wx = lanczos4_weight((float)i - dx);
            float w = wx * wy;
            sum  += img[(yy*W + xx)*4 + c] * w;
            wsum += w;
        }
    }
    return (wsum > 1e-6f) ? sum / wsum : 0.0f;
}

DLF_DEV_HOST float sample_channel(const float* img, int W, int H,
                                  float fx, float fy, int c, int mode) {
    if (mode == 0) return sample_bilinear(img, W, H, fx, fy, c);
    if (mode == 1) return sample_bicubic (img, W, H, fx, fy, c);
    return sample_lanczos4(img, W, H, fx, fy, c);
}

// Gaussian kernel weight at distance x with std deviation sigma.
// Note: not normalised; caller divides by accumulated weight.
DLF_DEV_HOST float gaussian_weight(float x, float sigma) {
    float s = fmaxf(sigma, 1e-6f);
    float t = x / s;
    return expf(-0.5f * t * t);
}

// Soft-knee bloom threshold (Unity HDRP style).
// Returns 0 below `threshold - knee*threshold`, ramps quadratically through
// the knee zone, and returns (luma - threshold) above it.
DLF_DEV_HOST float bloom_threshold_softknee(float luma, float threshold, float knee) {
    float kneeWidth = threshold * knee;
    float lower = threshold - kneeWidth;
    float upper = threshold + kneeWidth;
    if (luma <= lower) return 0.0f;
    if (luma >= upper) return luma - threshold;
    float t = (luma - lower) / (2.0f * kneeWidth);
    return t * t * kneeWidth;
}

// ============================================================================
// Generative Fisheye (rectilinear source -> equisolid 180° output) helpers.
// ============================================================================

// Inverse equisolid for a 180° output: normalised circle radius rho in [0,1]
// -> world ray angle theta in [0, PI/2]. rho=1 -> 90°.
DLF_DEV_HOST float equisolid_inverse(float rho) {
    if (rho <= 0.0f) return 0.0f;
    if (rho >= 1.0f) rho = 1.0f;
    const float SIN45 = 0.70710678118654752440f;
    float s = rho * SIN45;
    if (s > 1.0f) s = 1.0f;
    return 2.0f * asinf(s);
}

// Forward equisolid for a 180° output: world ray angle theta -> normalised
// circle radius rho. Inverse of equisolid_inverse on [0, PI/2].
DLF_DEV_HOST float equisolid_forward(float theta) {
    const float SIN45 = 0.70710678118654752440f;
    return sinf(theta * 0.5f) / SIN45;
}

// Source rect half-extents with the half-diagonal normalised to 1, from the
// display aspect a = (W * par) / H.
DLF_DEV_HOST float source_halfW(float a) { return a / sqrtf(a*a + 1.0f); }
DLF_DEV_HOST float source_halfH(float a) { return 1.0f / sqrtf(a*a + 1.0f); }

// Source-plane radius for a world ray angle theta_out, given the rectilinear
// diagonal scale K = tan(theta_s). Clamps theta to 89.5° to avoid tan blow-up.
DLF_DEV_HOST float genfish_r_src(float theta_out, float K) {
    const float TMAX = 1.56207f; // 89.5° in radians
    float t = (theta_out > TMAX) ? TMAX : theta_out;
    return tanf(t) / fmaxf(K, 1e-6f);
}

// Radius along azimuth (cosp,sinp) at which a ray exits the source rect
// [-halfW,halfW] x [-halfH,halfH].
DLF_DEV_HOST float ring_boundary(float cosp, float sinp, float halfW, float halfH) {
    float ac = fabsf(cosp), as = fabsf(sinp);
    float bx = (ac > 1e-6f) ? halfW / ac : 1e30f;
    float by = (as > 1e-6f) ? halfH / as : 1e30f;
    return fminf(bx, by);
}

#endif // DOMELENS_SHARED_MATH_H
