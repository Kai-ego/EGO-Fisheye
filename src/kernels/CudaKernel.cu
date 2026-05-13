#include <cuda_runtime.h>
#include "shared_math.h"

__global__ void DomeLensMainKernel(
    int W, int H,
    int projectionMode,      // 0 = Fisheye, 1 = Sphere
    float projAmount,        // FOV for mode=0, SphereStrength for mode=1
    float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out)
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

            float projR = (projectionMode == 0)
                ? fisheye_project(radial, projAmount)
                : sphere_project(radial, projAmount);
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
    R *= inv; G *= inv; B *= inv;
    float A_sphere = A * inv;  // sphere mask alpha (0 outside, 1 inside, soft at edge)

    // Porter-Duff "over": refracted (premult by A_sphere) over original input
    // (input is already premultiplied). Outside sphere -> original pixel passes through.
    const int outIdx = (y * W + x) * 4;
    const float origR = input[outIdx + 0];
    const float origG = input[outIdx + 1];
    const float origB = input[outIdx + 2];
    const float origA = input[outIdx + 3];
    const float invSphere = 1.0f - A_sphere;
    output[outIdx + 0] = R * A_sphere + invSphere * origR;
    output[outIdx + 1] = G * A_sphere + invSphere * origG;
    output[outIdx + 2] = B * A_sphere + invSphere * origB;
    output[outIdx + 3] = A_sphere   + invSphere * origA;

    // Highlight extraction: luma above soft-knee threshold, weighted by edgeMask^2.
    // luma *= A_sphere so outside-sphere pixels (A=0) contribute zero highlight.
    // Glow stays sphere-local even though output is now composited over original.
    float luma = (0.299f * R + 0.587f * G + 0.114f * B) * A_sphere;
    float soft = bloom_threshold_softknee(luma, bloomThreshold, 0.5f);
    float u_center = ((float)x + 0.5f) / (float)W;
    float v_center = ((float)y + 0.5f) / (float)H;
    float r_center = compute_radial(u_center, v_center, s1, s2, vrad);
    float edgeMask = compute_band_gate(r_center, ew);
    float hl = soft * edgeMask * edgeMask * edgeHighlight;
    highlight_out[(size_t)y * W + x] = hl;
}

extern "C" void RunDomeLensMainKernel(
    void* p_Stream, int W, int H,
    int projectionMode, float projAmount, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensMainKernel<<<blocks, threads, 0, stream>>>(
        W, H, projectionMode, projAmount, vrad, ew, es, er, ed,
        edgeBlur, edgeHighlight, bloomThreshold,
        samplingMode, superSample, input, output, highlight_out);
}

__global__ void DomeLensBloomHKernel(
    int W, int H, float radius,
    const float* highlight_in, float* h_out)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sum = 0.0f, wsum = 0.0f;
    for (int i = -R; i <= R; ++i) {
        int xx = x + i;
        if (xx < 0 || xx >= W) continue;
        float w = gaussian_weight((float)i, sigma);
        sum += highlight_in[(size_t)y * W + xx] * w;
        wsum += w;
    }
    h_out[(size_t)y * W + x] = (wsum > 1e-6f) ? sum / wsum : 0.0f;
}

extern "C" void RunDomeLensBloomHKernel(
    void* p_Stream, int W, int H, float radius,
    const float* highlight_in, float* h_out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensBloomHKernel<<<blocks, threads, 0, stream>>>(
        W, H, radius, highlight_in, h_out);
}

__global__ void DomeLensBloomVKernel(
    int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sum = 0.0f, wsum = 0.0f;
    for (int j = -R; j <= R; ++j) {
        int yy = y + j;
        if (yy < 0 || yy >= H) continue;
        float w = gaussian_weight((float)j, sigma);
        sum += bloom_h_in[(size_t)yy * W + x] * w;
        wsum += w;
    }
    float bloom_v = (wsum > 1e-6f) ? sum / wsum : 0.0f;

    size_t idx = ((size_t)y * W + x) * 4;
    bloomed_out[idx + 0] = main_in[idx + 0] + bloom_v;
    bloomed_out[idx + 1] = main_in[idx + 1] + bloom_v;
    bloomed_out[idx + 2] = main_in[idx + 2] + bloom_v;
    bloomed_out[idx + 3] = main_in[idx + 3];
}

extern "C" void RunDomeLensBloomVKernel(
    void* p_Stream, int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensBloomVKernel<<<blocks, threads, 0, stream>>>(
        W, H, radius, bloom_h_in, main_in, bloomed_out);
}

__global__ void DomeLensSpreadHKernel(
    int W, int H, float radius,
    const float* bloomed_in, float* spread_h_out)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, sumA = 0.0f, wsum = 0.0f;
    for (int i = -R; i <= R; ++i) {
        int xx = x + i;
        if (xx < 0 || xx >= W) continue;
        float w = gaussian_weight((float)i, sigma);
        size_t idx = ((size_t)y * W + xx) * 4;
        sumR += bloomed_in[idx + 0] * w;
        sumG += bloomed_in[idx + 1] * w;
        sumB += bloomed_in[idx + 2] * w;
        sumA += bloomed_in[idx + 3] * w;
        wsum += w;
    }
    float invW = (wsum > 1e-6f) ? 1.0f / wsum : 0.0f;
    size_t oIdx = ((size_t)y * W + x) * 4;
    spread_h_out[oIdx + 0] = sumR * invW;
    spread_h_out[oIdx + 1] = sumG * invW;
    spread_h_out[oIdx + 2] = sumB * invW;
    spread_h_out[oIdx + 3] = sumA * invW;
}

extern "C" void RunDomeLensSpreadHKernel(
    void* p_Stream, int W, int H, float radius,
    const float* bloomed_in, float* spread_h_out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensSpreadHKernel<<<blocks, threads, 0, stream>>>(
        W, H, radius, bloomed_in, spread_h_out);
}

__global__ void DomeLensSpreadVKernel(
    int W, int H, float radius, float vrad, float edgeSpread,
    const float* spread_h_in, const float* bloomed_in, float* dst_out)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, sumA = 0.0f, wsum = 0.0f;
    for (int j = -R; j <= R; ++j) {
        int yy = y + j;
        if (yy < 0 || yy >= H) continue;
        float w = gaussian_weight((float)j, sigma);
        size_t idx = ((size_t)yy * W + x) * 4;
        sumR += spread_h_in[idx + 0] * w;
        sumG += spread_h_in[idx + 1] * w;
        sumB += spread_h_in[idx + 2] * w;
        sumA += spread_h_in[idx + 3] * w;
        wsum += w;
    }
    float invW = (wsum > 1e-6f) ? 1.0f / wsum : 0.0f;
    float spR = sumR * invW;
    float spG = sumG * invW;
    float spB = sumB * invW;
    float spA = sumA * invW;

    // Re-derive sphere alpha for outer-mask composite.
    float s1 = fmaxf((float)W / (float)H, 1.0f);
    float s2 = fmaxf((float)H / (float)W, 1.0f);
    float u = ((float)x + 0.5f) / (float)W;
    float v = ((float)y + 0.5f) / (float)H;
    float radial = compute_radial(u, v, s1, s2, vrad);
    float outerMask = (radial >= 1.0f) ? 1.0f : 0.0f;
    float t = outerMask * edgeSpread;

    size_t idx = ((size_t)y * W + x) * 4;
    dst_out[idx + 0] = bloomed_in[idx + 0] * (1.0f - t) + spR * t;
    dst_out[idx + 1] = bloomed_in[idx + 1] * (1.0f - t) + spG * t;
    dst_out[idx + 2] = bloomed_in[idx + 2] * (1.0f - t) + spB * t;
    dst_out[idx + 3] = bloomed_in[idx + 3] * (1.0f - t) + spA * t;
}

extern "C" void RunDomeLensSpreadVKernel(
    void* p_Stream, int W, int H, float radius, float vrad, float edgeSpread,
    const float* spread_h_in, const float* bloomed_in, float* dst_out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensSpreadVKernel<<<blocks, threads, 0, stream>>>(
        W, H, radius, vrad, edgeSpread, spread_h_in, bloomed_in, dst_out);
}
