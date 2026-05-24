#include <cuda_runtime.h>
#include "shared_math.h"

__global__ void GenFisheyeKernel(
    int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale, float centerX, float centerY,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample, float par,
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

            float hx = (px - (0.5f + centerX)) * adisp;
            float hy = (py - (0.5f + centerY));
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

    const int outIdx = (y * W + x) * 4;
    output[outIdx + 0] = R * A;
    output[outIdx + 1] = G * A;
    output[outIdx + 2] = B * A;
    output[outIdx + 3] = A;
}

extern "C" void RunGenFisheyeKernel(
    void* p_Stream, int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale, float centerX, float centerY,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample, float par,
    const float* input, float* output)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    GenFisheyeKernel<<<blocks, threads, 0, stream>>>(
        W, H, sourceFovDeg, outputFovDeg, circleScale, centerX, centerY,
        circleEdgeSoftness, ringStyle, ringFalloff,
        samplingMode, superSample, par, input, output);
}
