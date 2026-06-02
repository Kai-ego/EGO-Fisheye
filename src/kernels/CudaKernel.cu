#include <cuda_runtime.h>
#include "shared_math.h"

__global__ void GenFisheyeKernel(
    int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample,
    float vignette,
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
                float sx = (u/halfW * 0.5f + 0.5f) * (float)W;
                float sy = (v/halfH * 0.5f + 0.5f) * (float)H;
                rr = sample_channel(input, W, H, sx, sy, 0, samplingMode);
                gg = sample_channel(input, W, H, sx, sy, 1, samplingMode);
                bb = sample_channel(input, W, H, sx, sy, 2, samplingMode);
            } else if (ringStyle == 1) {
                // Edge fill = Edge Stretch: clamp to the nearest source-edge
                // pixel along this azimuth (radial streaks).
                float r_bnd = ring_boundary(cosp, sinp, halfW, halfH);
                float ue = r_bnd * cosp, ve = r_bnd * sinp;
                float sxe = (ue/halfW * 0.5f + 0.5f) * (float)W;
                float sye = (ve/halfH * 0.5f + 0.5f) * (float)H;
                rr = sample_channel(input, W, H, sxe, sye, 0, samplingMode);
                gg = sample_channel(input, W, H, sxe, sye, 1, samplingMode);
                bb = sample_channel(input, W, H, sxe, sye, 2, samplingMode);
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
    float vignette,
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
        vignette,
        par, input, output);
}

// ============================================================================
// Optics — screen-space CA + radial edge blur post pass. v2.1.0.
// ============================================================================
__global__ void GenFisheyeOpticsKernel(
    int W, int H, float caAmount, int caMode, float edgeBlur, float circleScale, float par,
    const float* base, float* out)
{
    const int x = blockIdx.x*blockDim.x+threadIdx.x;
    const int y = blockIdx.y*blockDim.y+threadIdx.y;
    if (x>=W||y>=H) return;
    const float adisp=((float)W*par)/(float)H;
    const float Rc=fmaxf(circleScale*adisp*0.5f,1e-4f);
    const float minWH=fminf((float)W,(float)H);
    float px=((float)x+0.5f)/(float)W, py=((float)y+0.5f)/(float)H;
    float hx=(px-0.5f)*adisp, hy=(py-0.5f);
    float rho=sqrtf(hx*hx+hy*hy)/Rc;
    float phi=atan2f(hy,hx); float cosp=cosf(phi), sinp=sinf(phi);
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
            float wR = 1.0f-3.0f*fabsf(s-1.0f); if(wR<0.f)wR=0.f;
            float wG = 1.0f-3.0f*fabsf(s-0.5f); if(wG<0.f)wG=0.f;
            float wB = 1.0f-3.0f*fabsf(s-0.0f); if(wB<0.f)wB=0.f;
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

extern "C" void RunGenFisheyeOptics(
    void* p_Stream, int W, int H, float caAmount, int caMode, float edgeBlur,
    float circleScale, float par, const float* base, float* out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    GenFisheyeOpticsKernel<<<blocks, threads, 0, stream>>>(
        W, H, caAmount, caMode, edgeBlur, circleScale, par, base, out);
}

// ============================================================================
// Halo — spectral rim bloom (separable-gaussian multi-pass). v2.1.0.
// ============================================================================

// Extract: rim-gated bright pixels (samples base at the pixel centre).
__global__ void GenFisheyeHaloExtractKernel(
    int W, int H, float threshold, float circleScale, float par,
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
    int idx = (y * W + x) * 4;
    float luma = 0.299f*base[idx] + 0.587f*base[idx+1] + 0.114f*base[idx+2];
    float factor = halo_bright(luma, threshold) * halo_rim_mask(rho);
    halo_src[idx+0] = base[idx+0] * factor;
    halo_src[idx+1] = base[idx+1] * factor;
    halo_src[idx+2] = base[idx+2] * factor;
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

// Separable Gaussian, vertical, with a per-channel radial spectral offset so the
// blurred halo gets rainbow edges, then additive composite over base.
__global__ void GenFisheyeHaloBlurVCompositeKernel(
    int W, int H, float radius, float strength, float spectral, float circleScale, float par,
    const float* halo_h, const float* base, float* out)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float adisp = ((float)W * par) / (float)H;
    const float Rc = fmaxf(circleScale * adisp * 0.5f, 1e-4f);
    float px = ((float)x + 0.5f) / (float)W, py = ((float)y + 0.5f) / (float)H;
    float hx = (px - 0.5f) * adisp, hy = (py - 0.5f);
    float rho = sqrtf(hx*hx + hy*hy) / Rc;
    float phi = atan2f(hy, hx); float cosp = cosf(phi), sinp = sinf(phi);
    float specPx = spectral * radius * 0.5f;  // post-blur, scales with halo size -> visible
    int R = (int)ceilf(radius);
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
    hR = fmaxf(hR,0.0f); hG = fmaxf(hG,0.0f); hB = fmaxf(hB,0.0f);
    // Channel-max (not luma) so a >= every rgb channel -> premult-clean. Outside
    // the circle base=0, so out.rgb = halo spill, out.a = max channel >= rgb.
    float hMax = fmaxf(hR, fmaxf(hG, hB));
    int o=(y*W+x)*4;
    out[o+0] = base[o+0] + hR;
    out[o+1] = base[o+1] + hG;
    out[o+2] = base[o+2] + hB;
    float ba = base[o+3];
    out[o+3] = fmaxf(ba, hMax);
}

extern "C" void RunGenFisheyeHaloExtract(
    void* p_Stream, int W, int H, float threshold,
    float circleScale, float par, const float* base, float* halo_src)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    GenFisheyeHaloExtractKernel<<<blocks, threads, 0, stream>>>(
        W, H, threshold, circleScale, par, base, halo_src);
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
    float spectral, float circleScale, float par,
    const float* halo_h, const float* base, float* out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    GenFisheyeHaloBlurVCompositeKernel<<<blocks, threads, 0, stream>>>(
        W, H, radius, strength, spectral, circleScale, par, halo_h, base, out);
}
