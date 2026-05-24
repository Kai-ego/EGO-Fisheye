#include <cuda_runtime.h>
#include "shared_math.h"

__global__ void GenFisheyeKernel(
    int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample,
    float caAmount, float edgeSoft, float vignette,
    float par,
    const float* input, float* output)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    const float PI = 3.14159265358979323846f;
    const float adisp  = ((float)W * par) / (float)H;
    const float thetaS = sourceFovDeg * 0.5f * (PI / 180.0f);
    const float K      = tanf(thetaS);
    const float sinQ   = sinf(outputFovDeg * 0.25f * (PI / 180.0f));
    const float MAX_CA_NORM = 0.03f;
    const float MAX_SOFT_PX = 6.0f;
    const float halfW  = source_halfW(adisp);
    const float halfH  = source_halfH(adisp);
    const float Rc     = fmaxf(circleScale * adisp * 0.5f, 1e-4f);

    const int jitterN = (superSample == 0) ? 1 : (superSample == 1 ? 2 : 4);
    const float jStep = 1.0f / (float)jitterN;
    const float jHalf = jStep * 0.5f;

    float R = 0.f, G = 0.f, B = 0.f, A = 0.f;
    int samples = 0;

    for (int jy = 0; jy < jitterN; ++jy) {
        float py = ((float)y + jHalf + (float)jy * jStep) / (float)H;
        for (int jx = 0; jx < jitterN; ++jx) {
            float px = ((float)x + jHalf + (float)jx * jStep) / (float)W;

            float hx = (px - 0.5f) * adisp;
            float hy = (py - 0.5f);
            float rho = sqrtf(hx*hx + hy*hy) / Rc;
            float aC = soft_alpha(rho, circleEdgeSoftness);  // 1 inside, 0 outside
            ++samples;
            if (aC <= 0.0f) continue;

            float phi = atan2f(hy, hx);
            float cosp = cosf(phi), sinp = sinf(phi);
            float theta = equisolid_inverse(rho, sinQ);
            float r_src = genfish_r_src(theta, K);
            float u = r_src * cosp, v = r_src * sinp;

            float rr, gg, bb, br = 1.0f;
            bool inside = (fabsf(u) <= halfW && fabsf(v) <= halfH && theta < (PI*0.5f - 1e-3f));
            if (inside) {
                float caN   = fx_ramp(rho, caAmount, MAX_CA_NORM);  // normalised radial offset
                float softPx= fx_ramp(rho, edgeSoft, MAX_SOFT_PX);
                rr = sample_soft(input, W, H, u + caN*cosp, v + caN*sinp, halfW, halfH, 0, softPx, samplingMode);
                gg = sample_soft(input, W, H, u,            v,            halfW, halfH, 1, softPx, samplingMode);
                bb = sample_soft(input, W, H, u - caN*cosp, v - caN*sinp, halfW, halfH, 2, softPx, samplingMode);
            } else if (ringStyle == 1) {
                rr = gg = bb = 0.0f;
            } else {
                float r_bnd = ring_boundary(cosp, sinp, halfW, halfH);
                float theta_bnd = atanf(r_bnd * K);
                float rho_bnd = equisolid_forward(theta_bnd, sinQ);
                // Reflect the ring across the barrel boundary in screen (rho)
                // space — bounded, so the whole ring maps back onto real source
                // content (edge -> inward) instead of collapsing to the centre.
                float rho_mir = 2.0f * rho_bnd - rho;
                if (rho_mir < 0.0f) rho_mir = 0.0f;
                if (rho_mir > rho_bnd) rho_mir = rho_bnd;
                float theta_m = equisolid_inverse(rho_mir, sinQ);
                float r_m = genfish_r_src(theta_m, K);
                float p = (rho - rho_bnd) / fmaxf(1.0f - rho_bnd, 1e-4f);
                if (p < 0.0f) p = 0.0f;
                if (p > 1.0f) p = 1.0f;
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
    float rhoC = sqrtf(hxc*hxc + hyc*hyc) / Rc;
    float vig = vignette_factor(rhoC, vignette);
    R *= vig; G *= vig; B *= vig;

    const int outIdx = (y * W + x) * 4;
    output[outIdx + 0] = R * A;
    output[outIdx + 1] = G * A;
    output[outIdx + 2] = B * A;
    output[outIdx + 3] = A;
}

extern "C" void RunGenFisheyeKernel(
    void* p_Stream, int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample,
    float caAmount, float edgeSoft, float vignette,
    float par,
    const float* input, float* output)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    GenFisheyeKernel<<<blocks, threads, 0, stream>>>(
        W, H, sourceFovDeg, outputFovDeg, circleScale,
        circleEdgeSoftness, ringStyle, ringFalloff,
        samplingMode, superSample,
        caAmount, edgeSoft, vignette,
        par, input, output);
}

// ============================================================================
// Halo — spectral rim bloom (separable-gaussian multi-pass). v2.1.0.
// ============================================================================

// Extract: rim-gated bright pixels, with per-channel radial spectral offset.
__global__ void GenFisheyeHaloExtractKernel(
    int W, int H, float threshold, float spectral, float circleScale, float par,
    const float* base, float* halo_src)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float adisp = ((float)W * par) / (float)H;
    const float Rc = fmaxf(circleScale * adisp * 0.5f, 1e-4f);
    float px = ((float)x + 0.5f) / (float)W;
    float py = ((float)y + 0.5f) / (float)H;
    float hx = (px - 0.5f) * adisp;
    float hy = (py - 0.5f);
    float rho = sqrtf(hx*hx + hy*hy) / Rc;
    float phi = atan2f(hy, hx);
    float cosp = cosf(phi), sinp = sinf(phi);
    float rim = halo_rim_mask(rho);
    int idx = (y * W + x) * 4;
    float luma = 0.299f*base[idx] + 0.587f*base[idx+1] + 0.114f*base[idx+2];
    float factor = halo_bright(luma, threshold) * rim;
    float specPx = fx_ramp(rho, spectral, 8.0f);  // MAX_SPEC_PX
    float rC = sample_channel(base, W, H, ((float)x+0.5f) + specPx*cosp, ((float)y+0.5f) + specPx*sinp, 0, 0);
    float gC = base[idx+1];
    float bC = sample_channel(base, W, H, ((float)x+0.5f) - specPx*cosp, ((float)y+0.5f) - specPx*sinp, 2, 0);
    halo_src[idx+0] = rC * factor;
    halo_src[idx+1] = gC * factor;
    halo_src[idx+2] = bC * factor;
    halo_src[idx+3] = factor;
}

// Separable Gaussian, horizontal, RGB(+factor in A) — adapted from e00a338 BloomH.
__global__ void GenFisheyeHaloBlurHKernel(
    int W, int H, float radius, const float* in, float* out)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int R = (int)ceilf(radius);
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

// Separable Gaussian, vertical, then additive composite over base with alpha raise.
__global__ void GenFisheyeHaloBlurVCompositeKernel(
    int W, int H, float radius, float strength,
    const float* halo_h, const float* base, float* out)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sR=0,sG=0,sB=0,wsum=0;
    for (int j = -R; j <= R; ++j) {
        int yy = y + j; if (yy < 0 || yy >= H) continue;
        float w = gaussian_weight((float)j, sigma);
        int idx = (yy*W + x)*4;
        sR+=halo_h[idx]*w; sG+=halo_h[idx+1]*w; sB+=halo_h[idx+2]*w; wsum+=w;
    }
    float iw = (wsum>1e-6f)?1.0f/wsum:0.0f;
    float hR=sR*iw*strength, hG=sG*iw*strength, hB=sB*iw*strength;
    float hLum = 0.299f*hR + 0.587f*hG + 0.114f*hB;
    int o=(y*W+x)*4;
    out[o+0] = base[o+0] + hR;
    out[o+1] = base[o+1] + hG;
    out[o+2] = base[o+2] + hB;
    float ba = base[o+3];
    out[o+3] = (hLum > ba) ? hLum : ba;
}

extern "C" void RunGenFisheyeHaloExtract(
    void* p_Stream, int W, int H, float threshold, float spectral,
    float circleScale, float par, const float* base, float* halo_src)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    GenFisheyeHaloExtractKernel<<<blocks, threads, 0, stream>>>(
        W, H, threshold, spectral, circleScale, par, base, halo_src);
}

extern "C" void RunGenFisheyeHaloBlurH(
    void* p_Stream, int W, int H, float radius, const float* in, float* out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    GenFisheyeHaloBlurHKernel<<<blocks, threads, 0, stream>>>(
        W, H, radius, in, out);
}

extern "C" void RunGenFisheyeHaloBlurVComposite(
    void* p_Stream, int W, int H, float radius, float strength,
    const float* halo_h, const float* base, float* out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    GenFisheyeHaloBlurVCompositeKernel<<<blocks, threads, 0, stream>>>(
        W, H, radius, strength, halo_h, base, out);
}
