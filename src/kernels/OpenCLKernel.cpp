#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif
#include <map>
#include <mutex>
#include <string>

const char* kDomeLensOpenCLSource = R"CLC(
inline float soft_alpha(float radial, float es) {
    float s = max(es, 0.001f);
    return clamp((1.0f - radial) / s, 0.0f, 1.0f);
}

inline float equisolid_inverse(float rho, float sinQuarterFov) {
    if (rho <= 0.0f) return 0.0f;
    if (rho >= 1.0f) rho = 1.0f;
    float s = rho * sinQuarterFov;
    if (s > 1.0f) s = 1.0f;
    return 2.0f * asin(s);
}

inline float equisolid_forward(float theta, float sinQuarterFov) {
    return sin(theta * 0.5f) / fmax(sinQuarterFov, 1e-6f);
}

inline float source_halfW(float a) { return a / sqrt(a*a + 1.0f); }
inline float source_halfH(float a) { return 1.0f / sqrt(a*a + 1.0f); }

inline float genfish_r_src(float theta_out, float K) {
    float TMAX = 1.56207f;
    float t = (theta_out > TMAX) ? TMAX : theta_out;
    return tan(t) / max(K, 1e-6f);
}

inline float ring_boundary(float cosp, float sinp, float halfW, float halfH) {
    float ac = fabs(cosp), as = fabs(sinp);
    float bx = (ac > 1e-6f) ? halfW / ac : 1e30f;
    float by = (as > 1e-6f) ? halfH / as : 1e30f;
    return min(bx, by);
}

inline float sample_bilinear(__global const float* img, int W, int H, float fx, float fy, int c) {
    fx -= 0.5f; fy -= 0.5f;
    int x0 = (int)floor(fx); int x1 = x0 + 1;
    int y0 = (int)floor(fy); int y1 = y0 + 1;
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

inline float mitchell_weight(float x) {
    x = fabs(x);
    float B = 1.0f/3.0f;
    float C = 1.0f/3.0f;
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

inline float sample_bicubic(__global const float* img, int W, int H, float fx, float fy, int c) {
    fx -= 0.5f; fy -= 0.5f;
    int ix = (int)floor(fx);
    int iy = (int)floor(fy);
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

inline float lanczos4_weight(float x) {
    x = fabs(x);
    if (x >= 4.0f) return 0.0f;
    if (x < 1e-6f) return 1.0f;
    float PI = 3.14159265358979323846f;
    float a = PI * x;
    float b = a * 0.25f;
    return (sin(a) / a) * (sin(b) / b);
}

inline float sample_lanczos4(__global const float* img, int W, int H, float fx, float fy, int c) {
    fx -= 0.5f; fy -= 0.5f;
    int ix = (int)floor(fx);
    int iy = (int)floor(fy);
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

inline float sample_channel(__global const float* img, int W, int H,
                            float fx, float fy, int c, int mode) {
    if (mode == 0) return sample_bilinear(img, W, H, fx, fy, c);
    if (mode == 1) return sample_bicubic (img, W, H, fx, fy, c);
    return sample_lanczos4(img, W, H, fx, fy, c);
}

inline float gauss_disk(__global const float* img, int W, int H,
                        float fx, float fy, int c, float r) {
    if (r <= 0.01f) return sample_channel(img, W, H, fx, fy, c, 0);
    float k = 0.70710678f;                // diagonal unit
    float ri = 0.5f * r;                  // inner ring radius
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

inline float vignette_factor(float rho, float amount) {
    float v = 1.0f - amount * rho * rho;
    return (v < 0.0f) ? 0.0f : v;
}

inline float fx_ramp(float rho, float amount, float scale) {
    float r = (rho > 1.0f) ? 1.0f : rho;
    return amount * r * r * scale;
}
)CLC"
// Split into two adjacent literals: MSVC caps a single string literal at
// 16380 bytes (C2026). The compiler concatenates adjacent literals.
R"CLC(
__kernel void GenFisheyeKernel(
    int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample,
    float vignette,
    float par,
    __global const float* input, __global float* output)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    float PI = 3.14159265358979323846f;
    float adisp  = ((float)W * par) / (float)H;
    float thetaS = sourceFovDeg * 0.5f * (PI / 180.0f);
    float K      = tan(thetaS);
    float sinQ   = sin(outputFovDeg * 0.25f * (PI / 180.0f));
    float halfW  = source_halfW(adisp);
    float halfH  = source_halfH(adisp);
    float Rc     = max(circleScale * adisp * 0.5f, 1e-4f);

    int jitterN = (superSample == 0) ? 1 : (superSample == 1 ? 2 : 4);
    float jStep = 1.0f / (float)jitterN;
    float jHalf = jStep * 0.5f;

    float R = 0.f, G = 0.f, B = 0.f, A = 0.f;
    int samples = 0;

    for (int jy = 0; jy < jitterN; ++jy) {
        float py = ((float)y + jHalf + (float)jy * jStep) / (float)H;
        for (int jx = 0; jx < jitterN; ++jx) {
            float px = ((float)x + jHalf + (float)jx * jStep) / (float)W;

            float hx = (px - 0.5f) * adisp;
            float hy = (py - 0.5f);
            float rho = sqrt(hx*hx + hy*hy) / Rc;
            float aC = soft_alpha(rho, circleEdgeSoftness);
            ++samples;
            if (aC <= 0.0f) continue;

            float phi = atan2(hy, hx);
            float cosp = cos(phi), sinp = sin(phi);
            float theta = equisolid_inverse(rho, sinQ);
            float r_src = genfish_r_src(theta, K);
            float u = r_src * cosp, v = r_src * sinp;

            float rr, gg, bb, br = 1.0f;
            bool inside = (fabs(u) <= halfW && fabs(v) <= halfH && theta < (PI*0.5f - 1e-3f));
            if (inside) {
                float sx = (u/halfW * 0.5f + 0.5f) * (float)W;
                float sy = (v/halfH * 0.5f + 0.5f) * (float)H;
                rr = sample_channel(input, W, H, sx, sy, 0, samplingMode);
                gg = sample_channel(input, W, H, sx, sy, 1, samplingMode);
                bb = sample_channel(input, W, H, sx, sy, 2, samplingMode);
            } else if (ringStyle == 1) {
                float r_bnd = ring_boundary(cosp, sinp, halfW, halfH);
                float ue = r_bnd * cosp, ve = r_bnd * sinp;
                float sxe = (ue/halfW * 0.5f + 0.5f) * (float)W;
                float sye = (ve/halfH * 0.5f + 0.5f) * (float)H;
                rr = sample_channel(input, W, H, sxe, sye, 0, samplingMode);
                gg = sample_channel(input, W, H, sxe, sye, 1, samplingMode);
                bb = sample_channel(input, W, H, sxe, sye, 2, samplingMode);
            } else {
                float r_bnd = ring_boundary(cosp, sinp, halfW, halfH);
                float theta_bnd = atan(r_bnd * K);
                float rho_bnd = equisolid_forward(theta_bnd, sinQ);
                float rho_mir = 2.0f * rho_bnd - rho;
                rho_mir = clamp(rho_mir, 0.0f, rho_bnd);
                float theta_m = equisolid_inverse(rho_mir, sinQ);
                float r_m = genfish_r_src(theta_m, K);
                float p = (rho - rho_bnd) / max(1.0f - rho_bnd, 1e-4f);
                p = clamp(p, 0.0f, 1.0f);
                float spreadPx = ringFalloff * p * 8.0f;
                float um = r_m * cosp, vm = r_m * sinp;
                float sxm = (um/halfW * 0.5f + 0.5f) * (float)W;
                float sym = (vm/halfH * 0.5f + 0.5f) * (float)H;
                float rs = 0.f, gs = 0.f, bs = 0.f; int n = 0;
                for (int k = -2; k <= 2; ++k) {
                    float ox = (float)k * spreadPx * cosp;
                    float oy = (float)k * spreadPx * sinp;
                    rs += sample_channel(input, W, H, sxm + ox, sym + oy, 0, samplingMode);
                    gs += sample_channel(input, W, H, sxm + ox, sym + oy, 1, samplingMode);
                    bs += sample_channel(input, W, H, sxm + ox, sym + oy, 2, samplingMode);
                    ++n;
                }
                float invn = 1.0f / (float)n;
                rr = rs * invn; gg = gs * invn; bb = bs * invn;
                br = 1.0f - ringFalloff * p;
            }

            R += rr * br; G += gg * br; B += bb * br; A += aC;
        }
    }

    float inv = (samples > 0) ? 1.0f / (float)samples : 0.0f;
    R *= inv; G *= inv; B *= inv; A *= inv;

    // Vignette uses pixel-centre rho (independent of jitter).
    float pxc = ((float)x + 0.5f) / (float)W;
    float pyc = ((float)y + 0.5f) / (float)H;
    float hxc = (pxc - 0.5f) * adisp;
    float hyc = (pyc - 0.5f);
    float rhoC = sqrt(hxc*hxc + hyc*hyc) / Rc;
    float vig = vignette_factor(rhoC, vignette);
    R *= vig; G *= vig; B *= vig;

    int outIdx = (y * W + x) * 4;
    output[outIdx + 0] = R * A;
    output[outIdx + 1] = G * A;
    output[outIdx + 2] = B * A;
    output[outIdx + 3] = A;
}

// Optics: screen-space CA + radial edge blur post pass.
__kernel void GenFisheyeOpticsKernel(
    int W, int H, float caAmount, int caMode, float edgeBlur, float circleScale, float par,
    __global const float* base, __global float* out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x>=W||y>=H) return;
    float adisp=((float)W*par)/(float)H;
    float Rc=max(circleScale*adisp*0.5f,1e-4f);
    float minWH=min((float)W,(float)H);
    float px=((float)x+0.5f)/(float)W, py=((float)y+0.5f)/(float)H;
    float hx=(px-0.5f)*adisp, hy=(py-0.5f);
    float rho=sqrt(hx*hx+hy*hy)/Rc;
    float phi=atan2(hy,hx); float cosp=cos(phi), sinp=sin(phi);
    float caPx   = fx_ramp(rho, caAmount, 0.02f*minWH);
    float blurPx = fx_ramp(rho, edgeBlur, 0.01f*minWH);
    float fx=(float)x+0.5f, fy=(float)y+0.5f;
    float rr, gg, bb;
    if (caMode == 0) {
        // Simple: per-channel gaussian-disk at the CA radial offset
        rr = gauss_disk(base,W,H, fx+caPx*cosp, fy+caPx*sinp, 0, blurPx);
        gg = gauss_disk(base,W,H, fx,           fy,           1, blurPx);
        bb = gauss_disk(base,W,H, fx-caPx*cosp, fy-caPx*sinp, 2, blurPx);
    } else {
        // Spectral: 9 wavelength taps along the radius. Chromatic spread comes
        // from CA only; edge blur is applied achromatically per tap (gauss_disk).
        const int N = 9;
        float spread = caPx;
        float sR=0.f,sG=0.f,sB=0.f,swR=0.f,swG=0.f,swB=0.f;
        for (int i=0;i<N;++i){
            float s = (float)i/(float)(N-1);
            float off = (s-0.5f)*2.0f*spread;        // blue inner .. red outer
            float wR = 1.0f-3.0f*fabs(s-1.0f); if(wR<0.f)wR=0.f;
            float wG = 1.0f-3.0f*fabs(s-0.5f); if(wG<0.f)wG=0.f;
            float wB = 1.0f-3.0f*fabs(s-0.0f); if(wB<0.f)wB=0.f;
            float sx2=fx+off*cosp, sy2=fy+off*sinp;
            sR+=wR*gauss_disk(base,W,H,sx2,sy2,0,blurPx); swR+=wR;
            sG+=wG*gauss_disk(base,W,H,sx2,sy2,1,blurPx); swG+=wG;
            sB+=wB*gauss_disk(base,W,H,sx2,sy2,2,blurPx); swB+=wB;
        }
        rr=(swR>1e-6f)?sR/swR:0.f; gg=(swG>1e-6f)?sG/swG:0.f; bb=(swB>1e-6f)?sB/swB:0.f;
    }
    float aa = sample_channel(base,W,H,fx,fy,3,0);
    // Premult-clean coverage gate: zero rgb outside the circle (aa==0) -> no
    // rgb-without-alpha -> no 0/0 NaN under HDR/CM unpremult, and no leaked
    // content (incl. negative HDR values). Inside (aa>0) rgb passes through
    // UNCLAMPED so HDR highlights >1 are preserved.
    float gate = (aa > 0.0f) ? 1.0f : 0.0f;
    rr *= gate; gg *= gate; bb *= gate;
    int o=(y*W+x)*4;
    out[o]=rr; out[o+1]=gg; out[o+2]=bb; out[o+3]=aa;
}

inline float gaussian_weight(float x, float sigma) {
    float s = max(sigma, 1e-6f);
    float t = x / s;
    return exp(-0.5f * t * t);
}

inline float halo_rim_mask(float rho) {
    // Band [0.85,1.0] (was [0.7,1.0]) — dominant halo-width control; ~half width.
    float t = (rho - 0.85f) / 0.15f;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    return t * t * (3.0f - 2.0f * t);
}

inline float halo_bright(float luma, float threshold) {
    float b = luma - threshold;
    return (b < 0.0f) ? 0.0f : b;
}

// Extract: rim-gated bright pixels (samples base at the pixel centre).
__kernel void GenFisheyeHaloExtractKernel(
    int W, int H, float threshold, float circleScale, float par,
    __global const float* base, __global float* halo_src)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;
    float adisp = ((float)W * par) / (float)H;
    float Rc = max(circleScale * adisp * 0.5f, 1e-4f);
    float px = ((float)x + 0.5f) / (float)W;
    float py = ((float)y + 0.5f) / (float)H;
    float hx = (px - 0.5f) * adisp;
    float hy = (py - 0.5f);
    float rho = sqrt(hx*hx + hy*hy) / Rc;
    int idx = (y * W + x) * 4;
    float luma = 0.299f*base[idx] + 0.587f*base[idx+1] + 0.114f*base[idx+2];
    float factor = halo_bright(luma, threshold) * halo_rim_mask(rho);
    halo_src[idx+0] = base[idx+0] * factor;
    halo_src[idx+1] = base[idx+1] * factor;
    halo_src[idx+2] = base[idx+2] * factor;
    halo_src[idx+3] = factor;
}

// Separable Gaussian, horizontal, RGB(+factor in A).
__kernel void GenFisheyeHaloBlurHKernel(
    int W, int H, float radius, __global const float* in, __global float* out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;
    int R = (int)ceil(radius);
    float sigma = radius / 3.0f;
    float sR=0,sG=0,sB=0,sA=0,wsum=0;
    for (int i = -R; i <= R; ++i) {
        int xx = x + i; if (xx < 0 || xx >= W) continue;
        float w = gaussian_weight((float)i, sigma);
        int idx = (y*W + xx)*4;
        sR+=in[idx]*w; sG+=in[idx+1]*w; sB+=in[idx+2]*w; sA+=in[idx+3]*w; wsum+=w;
    }
    float iw = (wsum>1e-6f)?1.0f/wsum:0.0f;
    int o=(y*W+x)*4;
    out[o]=sR*iw; out[o+1]=sG*iw; out[o+2]=sB*iw; out[o+3]=sA*iw;
}

// Separable Gaussian, vertical, with a per-channel radial spectral offset so the
// blurred halo gets rainbow edges, then additive composite over base.
__kernel void GenFisheyeHaloBlurVCompositeKernel(
    int W, int H, float radius, float strength, float spectral, float circleScale, float par,
    __global const float* halo_h, __global const float* base, __global float* out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;
    float adisp = ((float)W * par) / (float)H;
    float Rc = max(circleScale * adisp * 0.5f, 1e-4f);
    float px = ((float)x + 0.5f) / (float)W, py = ((float)y + 0.5f) / (float)H;
    float hx = (px - 0.5f) * adisp, hy = (py - 0.5f);
    float rho = sqrt(hx*hx + hy*hy) / Rc;
    float phi = atan2(hy, hx); float cosp = cos(phi), sinp = sin(phi);
    float specPx = spectral * radius * 0.5f;  // post-blur, scales with halo size -> visible
    int R = (int)ceil(radius);
    float sigma = radius / 3.0f;
    float sR=0,sG=0,sB=0,wsum=0;
    for (int j = -R; j <= R; ++j) {
        float w = gaussian_weight((float)j, sigma);
        sR += sample_channel(halo_h, W, H, (float)x+0.5f + specPx*cosp, (float)y+0.5f + (float)j + specPx*sinp, 0, 0)*w;
        sG += sample_channel(halo_h, W, H, (float)x+0.5f,               (float)y+0.5f + (float)j,               1, 0)*w;
        sB += sample_channel(halo_h, W, H, (float)x+0.5f - specPx*cosp, (float)y+0.5f + (float)j - specPx*sinp, 2, 0)*w;
        wsum += w;
    }
    float iw = (wsum>1e-6f)?1.0f/wsum:0.0f;
    float hR=sR*iw*strength, hG=sG*iw*strength, hB=sB*iw*strength;
    hR = fmax(hR,0.0f); hG = fmax(hG,0.0f); hB = fmax(hB,0.0f);
    float hMax = fmax(hR, fmax(hG, hB));
    int o=(y*W+x)*4;
    out[o+0]=base[o+0]+hR; out[o+1]=base[o+1]+hG; out[o+2]=base[o+2]+hB;
    float ba=base[o+3];
    out[o+3]=fmax(ba, hMax);
}
)CLC";

namespace {
    struct KernelCache {
        cl_program program;
        cl_kernel  kernel;
        cl_kernel  optics_kernel;
        cl_kernel  halo_extract_kernel;
        cl_kernel  halo_blur_h_kernel;
        cl_kernel  halo_blur_v_kernel;
    };
    std::map<cl_command_queue, KernelCache> g_cache;
    std::mutex g_cacheMutex;
}

static bool checkErr(cl_int err, const char* op) {
    (void)op;
    return err == CL_SUCCESS;
}

static KernelCache* getOrBuildKernelCache(cl_command_queue cmdQ) {
    std::lock_guard<std::mutex> lock(g_cacheMutex);
    auto it = g_cache.find(cmdQ);
    if (it != g_cache.end()) return &it->second;

    cl_context ctx = nullptr;
    clGetCommandQueueInfo(cmdQ, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr);
    cl_device_id dev = nullptr;
    clGetCommandQueueInfo(cmdQ, CL_QUEUE_DEVICE, sizeof(dev), &dev, nullptr);

    cl_int err = 0;
    const char* src = kDomeLensOpenCLSource;
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, nullptr, &err);
    if (!checkErr(err, "clCreateProgramWithSource")) return nullptr;

    err = clBuildProgram(prog, 1, &dev, "-cl-fast-relaxed-math -cl-mad-enable", nullptr, nullptr);
    if (!checkErr(err, "clBuildProgram")) { clReleaseProgram(prog); return nullptr; }

    cl_kernel k = clCreateKernel(prog, "GenFisheyeKernel", &err);
    if (!checkErr(err, "clCreateKernel")) { clReleaseProgram(prog); return nullptr; }

    cl_kernel opt_k = clCreateKernel(prog, "GenFisheyeOpticsKernel", &err);
    if (!checkErr(err, "clCreateKernel optics")) {
        clReleaseKernel(k); clReleaseProgram(prog); return nullptr;
    }
    cl_kernel he_k = clCreateKernel(prog, "GenFisheyeHaloExtractKernel", &err);
    if (!checkErr(err, "clCreateKernel halo_extract")) {
        clReleaseKernel(opt_k); clReleaseKernel(k); clReleaseProgram(prog); return nullptr;
    }
    cl_kernel hbh_k = clCreateKernel(prog, "GenFisheyeHaloBlurHKernel", &err);
    if (!checkErr(err, "clCreateKernel halo_blur_h")) {
        clReleaseKernel(he_k); clReleaseKernel(opt_k); clReleaseKernel(k); clReleaseProgram(prog); return nullptr;
    }
    cl_kernel hbv_k = clCreateKernel(prog, "GenFisheyeHaloBlurVCompositeKernel", &err);
    if (!checkErr(err, "clCreateKernel halo_blur_v")) {
        clReleaseKernel(hbh_k); clReleaseKernel(he_k); clReleaseKernel(opt_k); clReleaseKernel(k); clReleaseProgram(prog); return nullptr;
    }

    KernelCache kc { prog, k, opt_k, he_k, hbh_k, hbv_k };
    auto inserted = g_cache.emplace(cmdQ, kc);
    return &inserted.first->second;
}

extern "C" void RunGenFisheyeKernel_CL(
    void* p_CmdQ, int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample,
    float vignette,
    float par,
    const float* input, float* output)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem inBuf  = (cl_mem)input;
    cl_mem outBuf = (cl_mem)output;

    cl_int err = 0;
    int i = 0;
    err |= clSetKernelArg(kc->kernel, i++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &sourceFovDeg);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &outputFovDeg);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &circleScale);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &circleEdgeSoftness);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(int),    &ringStyle);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &ringFalloff);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(int),    &samplingMode);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(int),    &superSample);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &vignette);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &par);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(cl_mem), &inBuf);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}

extern "C" void RunGenFisheyeOptics_CL(
    void* p_CmdQ, int W, int H, float caAmount, int caMode, float edgeBlur,
    float circleScale, float par, const float* base, float* out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem baseBuf = (cl_mem)base;
    cl_mem outBuf  = (cl_mem)out;

    cl_int err = 0;
    int i = 0;
    err |= clSetKernelArg(kc->optics_kernel, i++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->optics_kernel, i++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->optics_kernel, i++, sizeof(float),  &caAmount);
    err |= clSetKernelArg(kc->optics_kernel, i++, sizeof(int),    &caMode);
    err |= clSetKernelArg(kc->optics_kernel, i++, sizeof(float),  &edgeBlur);
    err |= clSetKernelArg(kc->optics_kernel, i++, sizeof(float),  &circleScale);
    err |= clSetKernelArg(kc->optics_kernel, i++, sizeof(float),  &par);
    err |= clSetKernelArg(kc->optics_kernel, i++, sizeof(cl_mem), &baseBuf);
    err |= clSetKernelArg(kc->optics_kernel, i++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg optics")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->optics_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}

extern "C" void RunGenFisheyeHaloExtract_CL(
    void* p_CmdQ, int W, int H, float threshold,
    float circleScale, float par, const float* base, float* halo_src)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem baseBuf = (cl_mem)base;
    cl_mem outBuf  = (cl_mem)halo_src;

    cl_int err = 0;
    int i = 0;
    err |= clSetKernelArg(kc->halo_extract_kernel, i++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->halo_extract_kernel, i++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->halo_extract_kernel, i++, sizeof(float),  &threshold);
    err |= clSetKernelArg(kc->halo_extract_kernel, i++, sizeof(float),  &circleScale);
    err |= clSetKernelArg(kc->halo_extract_kernel, i++, sizeof(float),  &par);
    err |= clSetKernelArg(kc->halo_extract_kernel, i++, sizeof(cl_mem), &baseBuf);
    err |= clSetKernelArg(kc->halo_extract_kernel, i++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg halo_extract")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->halo_extract_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}

extern "C" void RunGenFisheyeHaloBlurH_CL(
    void* p_CmdQ, int W, int H, float radius, const float* in, float* out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem inBuf  = (cl_mem)in;
    cl_mem outBuf = (cl_mem)out;

    cl_int err = 0;
    int i = 0;
    err |= clSetKernelArg(kc->halo_blur_h_kernel, i++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->halo_blur_h_kernel, i++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->halo_blur_h_kernel, i++, sizeof(float),  &radius);
    err |= clSetKernelArg(kc->halo_blur_h_kernel, i++, sizeof(cl_mem), &inBuf);
    err |= clSetKernelArg(kc->halo_blur_h_kernel, i++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg halo_blur_h")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->halo_blur_h_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}

extern "C" void RunGenFisheyeHaloBlurVComposite_CL(
    void* p_CmdQ, int W, int H, float radius, float strength,
    float spectral, float circleScale, float par,
    const float* halo_h, const float* base, float* out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem hhBuf   = (cl_mem)halo_h;
    cl_mem baseBuf = (cl_mem)base;
    cl_mem outBuf  = (cl_mem)out;

    cl_int err = 0;
    int i = 0;
    err |= clSetKernelArg(kc->halo_blur_v_kernel, i++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->halo_blur_v_kernel, i++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->halo_blur_v_kernel, i++, sizeof(float),  &radius);
    err |= clSetKernelArg(kc->halo_blur_v_kernel, i++, sizeof(float),  &strength);
    err |= clSetKernelArg(kc->halo_blur_v_kernel, i++, sizeof(float),  &spectral);
    err |= clSetKernelArg(kc->halo_blur_v_kernel, i++, sizeof(float),  &circleScale);
    err |= clSetKernelArg(kc->halo_blur_v_kernel, i++, sizeof(float),  &par);
    err |= clSetKernelArg(kc->halo_blur_v_kernel, i++, sizeof(cl_mem), &hhBuf);
    err |= clSetKernelArg(kc->halo_blur_v_kernel, i++, sizeof(cl_mem), &baseBuf);
    err |= clSetKernelArg(kc->halo_blur_v_kernel, i++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg halo_blur_v")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->halo_blur_v_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}
