#include <cuda_runtime.h>
#include "shared_math.h"

__global__ void DomeLensFisheyeKernel(
    int W, int H,
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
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

            float projR = fisheye_project(radial, fov, peep);
            float bandT = compute_band_gate(radial, ew);
            float refrR = projR + bandT * er * 0.05f;

            float rOff = -bandT * ed * 0.01f;
            float bOff = +bandT * ed * 0.01f;

            float fxR = 0.5f + (refrR + rOff) * 0.495f * cosf(theta) / (2.f * s1);
            float fyR = 0.5f + (refrR + rOff) * 0.495f * sinf(theta) / (2.f * s2);
            float fxG = 0.5f + refrR          * 0.495f * cosf(theta) / (2.f * s1);
            float fyG = 0.5f + refrR          * 0.495f * sinf(theta) / (2.f * s2);
            float fxB = 0.5f + (refrR + bOff) * 0.495f * cosf(theta) / (2.f * s1);
            float fyB = 0.5f + (refrR + bOff) * 0.495f * sinf(theta) / (2.f * s2);

            R += sample_channel(input, W, H, fxR * (float)W, fyR * (float)H, 0, samplingMode);
            G += sample_channel(input, W, H, fxG * (float)W, fyG * (float)H, 1, samplingMode);
            B += sample_channel(input, W, H, fxB * (float)W, fyB * (float)H, 2, samplingMode);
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
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    const float* input, float* output)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensFisheyeKernel<<<blocks, threads, 0, stream>>>(
        W, H, fov, vrad, peep, ew, es, er, ed,
        samplingMode, superSample, input, output);
}
