// DomeLensFisheye - CUDA kernel
// Single pass: projection (Fisheye Pade[4/4] OR Sphere Taylor sin) +
// folded edge refraction + source-space chromatic aberration + alpha falloff.

#include <cuda_runtime.h>

#define PI_F 3.14159265358979323846f

__device__ inline float projectionMap(int mode, float i, float fov, float sphereStrength)
{
    if (mode == 0) {
        // Fisheye Pade[4/4]:  r_src = i * N(B)*D(A) / (N(A)*D(B))
        const float alpha = fov * (PI_F / 360.0f);
        const float A = alpha * alpha;
        const float B = i * i * A;
        const float NB = 945.0f - 105.0f * B + B * B;
        const float DA = 945.0f - 420.0f * A + 15.0f * A * A;
        const float NA = 945.0f - 105.0f * A + A * A;
        const float DB = 945.0f - 420.0f * B + 15.0f * B * B;
        return i * NB * DA / (NA * DB);
    } else {
        // Sphere Taylor sin: r = i + strength * (sin(i*pi/2) - i)  with min(.,1) clamp
        const float taylor_extra = 0.5708f * i - 0.6460f * i*i*i + 0.0797f * i*i*i*i*i;
        const float r = i + sphereStrength * taylor_extra;
        return r > 1.0f ? 1.0f : r;
    }
}

__device__ inline float sample_bilinear_channel(const float* img, int W, int H, float u, float v, int c)
{
    float fx = u * (float)W - 0.5f;
    float fy = v * (float)H - 0.5f;
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    if (x0 < 0 || x1 >= W || y0 < 0 || y1 >= H) return 0.0f;
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;
    const int i00 = (y0 * W + x0) * 4 + c;
    const int i10 = (y0 * W + x1) * 4 + c;
    const int i01 = (y1 * W + x0) * 4 + c;
    const int i11 = (y1 * W + x1) * 4 + c;
    return img[i00] * (1.0f - tx) * (1.0f - ty)
         + img[i10] * tx * (1.0f - ty)
         + img[i01] * (1.0f - tx) * ty
         + img[i11] * tx * ty;
}

__global__ void DomeLensKernel(
    int p_Width, int p_Height,
    int p_ProjectionMode,
    float p_FOV,
    float p_SphereStrength,
    float p_SphereScale,
    float p_EdgeWidth,
    float p_EdgeRefraction,
    float p_EdgeDispersion,
    float p_EdgeSoftness,
    const float* p_Input,
    float* p_Output)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p_Width || y >= p_Height) return;

    const int outIdx = (y * p_Width + x) * 4;

    const float Wf = (float)p_Width;
    const float Hf = (float)p_Height;
    const float s1 = (Wf > Hf) ? (Wf / Hf) : 1.0f;
    const float s2 = (Hf > Wf) ? (Hf / Wf) : 1.0f;

    const float u = ((float)x + 0.5f) / Wf;
    const float v = ((float)y + 0.5f) / Hf;
    const float cu = (u - 0.5f) * 2.0f * s1;
    const float cv = (v - 0.5f) * 2.0f * s2;

    const float i_norm = sqrtf(cu * cu + cv * cv);
    const float i_sphere = i_norm / fmaxf(p_SphereScale, 0.0001f);

    if (i_sphere > 1.0f) {
        p_Output[outIdx + 0] = 0.0f;
        p_Output[outIdx + 1] = 0.0f;
        p_Output[outIdx + 2] = 0.0f;
        p_Output[outIdx + 3] = 0.0f;
        return;
    }

    const float theta = atan2f(cv, cu);

    // Edge band detection
    const float ew = fmaxf(p_EdgeWidth, 0.0001f);
    const float band_t = fmaxf(0.0f, fminf(1.0f, (i_sphere + p_EdgeWidth - 1.0f) / ew));

    // EdgeFX fold: pull radius inward in the edge band
    const float i_eff = i_sphere - band_t * p_EdgeRefraction * 0.05f;

    // Project
    const float r_src = projectionMap(p_ProjectionMode, i_eff, p_FOV, p_SphereStrength);

    // Source-space CA: R outward, G center, B inward
    const float ca_scale = p_EdgeDispersion * 0.01f * i_sphere;
    const float r_R = r_src * (1.0f + ca_scale);
    const float r_G = r_src;
    const float r_B = r_src * (1.0f - ca_scale);

    const float ct = cosf(theta);
    const float st = sinf(theta);

    const float uR = 0.5f + r_R * ct * 0.495f / s1;
    const float vR = 0.5f + r_R * st * 0.495f / s2;
    const float uG = 0.5f + r_G * ct * 0.495f / s1;
    const float vG = 0.5f + r_G * st * 0.495f / s2;
    const float uB = 0.5f + r_B * ct * 0.495f / s1;
    const float vB = 0.5f + r_B * st * 0.495f / s2;

    const float R = sample_bilinear_channel(p_Input, p_Width, p_Height, uR, vR, 0);
    const float G = sample_bilinear_channel(p_Input, p_Width, p_Height, uG, vG, 1);
    const float B = sample_bilinear_channel(p_Input, p_Width, p_Height, uB, vB, 2);

    // Sphere boundary alpha fade (pre-multiplied output)
    const float es = fmaxf(p_EdgeSoftness, 0.0001f);
    const float alpha = fmaxf(0.0f, fminf(1.0f, (1.0f - i_sphere) / es));

    p_Output[outIdx + 0] = R * alpha;
    p_Output[outIdx + 1] = G * alpha;
    p_Output[outIdx + 2] = B * alpha;
    p_Output[outIdx + 3] = alpha;
}

void RunCudaKernel(void* p_Stream, int p_Width, int p_Height,
                   int p_ProjectionMode, float p_FOV, float p_SphereStrength,
                   float p_SphereScale, float p_EdgeWidth, float p_EdgeRefraction,
                   float p_EdgeDispersion, float p_EdgeSoftness,
                   const float* p_Input, float* p_Output)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((p_Width + threads.x - 1) / threads.x,
                (p_Height + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensKernel<<<blocks, threads, 0, stream>>>(
        p_Width, p_Height, p_ProjectionMode, p_FOV, p_SphereStrength,
        p_SphereScale, p_EdgeWidth, p_EdgeRefraction, p_EdgeDispersion, p_EdgeSoftness,
        p_Input, p_Output);
}
