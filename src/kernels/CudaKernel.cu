#include <cuda_runtime.h>
#include "shared_math.h"

__global__ void DomeLensFisheyeKernel(
    int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur,
    int samplingMode, int superSample,
    const float* input, float* output)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    const float s1 = fmaxf((float)W / (float)H, 1.0f);
    const float s2 = fmaxf((float)H / (float)W, 1.0f);

    const int jitterN = (superSample == 0) ? 1 : (superSample == 1 ? 2 : 4);
    const float jStep = 1.0f / (float)jitterN;
    const float jHalf = jStep * 0.5f;

    float R = 0.f, G = 0.f, B = 0.f, A = 0.f;
    int samples = 0;

    for (int jy = 0; jy < jitterN; ++jy) {
        float subY = (float)y + jHalf + (float)jy * jStep;
        float v = subY / (float)H;

        for (int jx = 0; jx < jitterN; ++jx) {
            float subX = (float)x + jHalf + (float)jx * jStep;
            float u = subX / (float)W;

            float radial = compute_radial(u, v, s1, s2, vrad);
            float theta  = compute_theta(u, v);

            float projR = fisheye_project(radial, fov);
            float bandT = compute_band_gate(radial, ew);
            float refrR = projR + bandT * er * 0.05f;

            float rOff = -bandT * ed * 0.01f;
            float bOff = +bandT * ed * 0.01f;

            // 3-tap spectral CA + optional 3x3 box blur weighted by edge band gate.
            float cosT = cosf(theta), sinT = sinf(theta);
            float sxR = (0.5f + (refrR + rOff) * 0.495f * cosT / (2.f * s1)) * (float)W;
            float syR = (0.5f + (refrR + rOff) * 0.495f * sinT / (2.f * s2)) * (float)H;
            float sxG = (0.5f + refrR          * 0.495f * cosT / (2.f * s1)) * (float)W;
            float syG = (0.5f + refrR          * 0.495f * sinT / (2.f * s2)) * (float)H;
            float sxB = (0.5f + (refrR + bOff) * 0.495f * cosT / (2.f * s1)) * (float)W;
            float syB = (0.5f + (refrR + bOff) * 0.495f * sinT / (2.f * s2)) * (float)H;

            float rCenter = sample_channel(input, W, H, sxR, syR, 0, samplingMode);
            float gCenter = sample_channel(input, W, H, sxG, syG, 1, samplingMode);
            float bCenter = sample_channel(input, W, H, sxB, syB, 2, samplingMode);

            if (bandT > 0.0f && edgeBlur > 0.0f) {
                float dx = edgeBlur * bandT * 2.0f;  // pixel offset
                float rSum = 0.f, gSum = 0.f, bSum = 0.f;
                for (int oy = -1; oy <= 1; ++oy) {
                    float ofy = (float)oy * dx;
                    for (int ox = -1; ox <= 1; ++ox) {
                        float ofx = (float)ox * dx;
                        rSum += sample_channel(input, W, H, sxR + ofx, syR + ofy, 0, samplingMode);
                        gSum += sample_channel(input, W, H, sxG + ofx, syG + ofy, 1, samplingMode);
                        bSum += sample_channel(input, W, H, sxB + ofx, syB + ofy, 2, samplingMode);
                    }
                }
                float invCount = 1.0f / 9.0f;
                float rBox = rSum * invCount;
                float gBox = gSum * invCount;
                float bBox = bSum * invCount;
                // Blend by bandT: full blur at sphere edge, no blur at centre.
                R += rCenter * (1.0f - bandT) + rBox * bandT;
                G += gCenter * (1.0f - bandT) + gBox * bandT;
                B += bCenter * (1.0f - bandT) + bBox * bandT;
            } else {
                R += rCenter;
                G += gCenter;
                B += bCenter;
            }
            A += soft_alpha(radial, es);
            ++samples;
        }
    }

    float inv = 1.0f / (float)samples;
    R *= inv; G *= inv; B *= inv; A *= inv;

    const int outIdx = (y * W + x) * 4;
    output[outIdx + 0] = R * A;
    output[outIdx + 1] = G * A;
    output[outIdx + 2] = B * A;
    output[outIdx + 3] = A;
}

extern "C" void RunDomeLensFisheyeCudaKernel(
    void* p_Stream, int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur,
    int samplingMode, int superSample,
    const float* input, float* output)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensFisheyeKernel<<<blocks, threads, 0, stream>>>(
        W, H, fov, vrad, ew, es, er, ed, edgeBlur,
        samplingMode, superSample, input, output);
}
