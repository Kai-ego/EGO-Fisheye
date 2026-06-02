#ifndef DOMELENS_SHARED_MATH_H
#define DOMELENS_SHARED_MATH_H

#include <math.h>

#ifdef __CUDACC__
  #define DLF_DEV_HOST __device__ __host__ inline
#else
  #define DLF_DEV_HOST static inline
#endif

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

// ============================================================================
// Generative Fisheye (rectilinear source -> equisolid 180° output) helpers.
// ============================================================================

// Inverse equisolid: normalised circle radius rho in [0,1] -> world ray angle
// theta. sinQuarterFov = sin(OutputFOV/4). rho=1 -> theta = OutputFOV/2.
DLF_DEV_HOST float equisolid_inverse(float rho, float sinQuarterFov) {
    if (rho <= 0.0f) return 0.0f;
    if (rho >= 1.0f) rho = 1.0f;
    float s = rho * sinQuarterFov;
    if (s > 1.0f) s = 1.0f;
    return 2.0f * asinf(s);
}

// Forward equisolid: world ray angle theta -> normalised circle radius rho.
DLF_DEV_HOST float equisolid_forward(float theta, float sinQuarterFov) {
    return sinf(theta * 0.5f) / fmaxf(sinQuarterFov, 1e-6f);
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

// ============================================================================
// Optical post-FX helpers (v2.1.0).
// ============================================================================

// Gaussian weight (un-normalised; caller divides by accumulated weight).
// Re-added for the halo bloom (was removed in v2.0).
DLF_DEV_HOST float gaussian_weight(float x, float sigma) {
    float s = fmaxf(sigma, 1e-6f);
    float t = x / s;
    return expf(-0.5f * t * t);
}

// Vignette multiplier: 1 at rho=0, (1-amount) at rho=1, clamped >= 0.
DLF_DEV_HOST float vignette_factor(float rho, float amount) {
    float v = 1.0f - amount * rho * rho;
    return (v < 0.0f) ? 0.0f : v;
}

// rho^2 ramp scaled by `scale`: 0 at centre, amount*scale at rho>=1 (clamped).
// Clamping at the rim stops caPx/blurPx exploding by rho^2 in the frame corners
// (outside the circle), which flung the optics smear far past the rim.
DLF_DEV_HOST float fx_ramp(float rho, float amount, float scale) {
    float r = (rho > 1.0f) ? 1.0f : rho;
    return amount * r * r * scale;
}

// Halo rim gate: smoothstep(0.85, 1.0, rho). 0 below 0.85, 1 at 1.0. This band
// is the DOMINANT halo-width control (radiusPx is only the outer feather);
// narrower band [0.85,1.0] (was [0.7,1.0]) ~halves the visible halo width.
DLF_DEV_HOST float halo_rim_mask(float rho) {
    float t = (rho - 0.85f) / 0.15f;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    return t * t * (3.0f - 2.0f * t);
}

// Halo bright extraction: max(luma - threshold, 0).
DLF_DEV_HOST float halo_bright(float luma, float threshold) {
    float b = luma - threshold;
    return (b < 0.0f) ? 0.0f : b;
}

// 17-tap gaussian-weighted disk blur of `img` at (fx,fy), channel c, pixel
// radius r (bilinear taps): centre (w=1) + inner ring 8 @ 0.5r (w=0.6)
// + outer ring 8 @ r (w=0.3), normalised by 8.2. r<=0.01 -> sharp.
DLF_DEV_HOST float gauss_disk(const float* img, int W, int H,
                              float fx, float fy, int c, float r) {
    if (r <= 0.01f) return sample_channel(img, W, H, fx, fy, c, 0);
    const float k = 0.70710678f;          // diagonal unit
    const float ri = 0.5f * r;            // inner ring radius
    float acc = sample_channel(img, W, H, fx, fy, c, 0);          // centre, w=1
    acc += 0.6f*sample_channel(img, W, H, fx + ri,   fy,      c, 0);
    acc += 0.6f*sample_channel(img, W, H, fx - ri,   fy,      c, 0);
    acc += 0.6f*sample_channel(img, W, H, fx,        fy + ri, c, 0);
    acc += 0.6f*sample_channel(img, W, H, fx,        fy - ri, c, 0);
    acc += 0.6f*sample_channel(img, W, H, fx + ri*k, fy + ri*k, c, 0);
    acc += 0.6f*sample_channel(img, W, H, fx - ri*k, fy + ri*k, c, 0);
    acc += 0.6f*sample_channel(img, W, H, fx + ri*k, fy - ri*k, c, 0);
    acc += 0.6f*sample_channel(img, W, H, fx - ri*k, fy - ri*k, c, 0);
    acc += 0.3f*sample_channel(img, W, H, fx + r,   fy,     c, 0);
    acc += 0.3f*sample_channel(img, W, H, fx - r,   fy,     c, 0);
    acc += 0.3f*sample_channel(img, W, H, fx,       fy + r, c, 0);
    acc += 0.3f*sample_channel(img, W, H, fx,       fy - r, c, 0);
    acc += 0.3f*sample_channel(img, W, H, fx + r*k, fy + r*k, c, 0);
    acc += 0.3f*sample_channel(img, W, H, fx - r*k, fy + r*k, c, 0);
    acc += 0.3f*sample_channel(img, W, H, fx + r*k, fy - r*k, c, 0);
    acc += 0.3f*sample_channel(img, W, H, fx - r*k, fy - r*k, c, 0);
    return acc / 8.2f;                     // 1 + 8*0.6 + 8*0.3
}

#endif // DOMELENS_SHARED_MATH_H
