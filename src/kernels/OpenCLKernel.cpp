#include <CL/cl.h>
#include <map>
#include <mutex>
#include <string>

const char* kDomeLensOpenCLSource = R"CLC(
inline float compute_radial(float u, float v, float s1, float s2, float vrad) {
    float dx = (u - 0.5f) * 2.0f * s1;
    float dy = (v - 0.5f) * 2.0f * s2;
    float r = sqrt(dx*dx + dy*dy);
    return r / max(vrad, 0.001f);
}

inline float compute_theta(float u, float v) {
    return atan2(v - 0.5f, u - 0.5f);
}

inline float fisheye_project(float radial, float fov) {
    if (radial <= 0.0f) return 0.0f;
    // OpenCL has no overloading; peephole hardcoded 0 to mirror shared_math.h 2-arg overload.
    float peephole = 0.0f;
    float p = max(peephole, 0.0f);
    float exponent = 1.0f + (fov*fov/8100.0f - 1.0f) * pow(radial, p * 8.0f);
    return pow(radial, exponent);
}

inline float sphere_project(float radial, float strength) {
    if (radial <= 0.0f) return 0.0f;
    float r  = radial;
    float r3 = r * r * r;
    float r5 = r3 * r * r;
    float proj = r + strength * (0.5708f * r - 0.6460f * r3 + 0.0797f * r5);
    return fmin(proj, 1.0f);
}

inline float compute_band_gate(float radial, float ew) {
    float w = max(ew, 0.001f);
    float t = (radial + w - 1.0f) / w;
    return clamp(t, 0.0f, 1.0f);
}

inline float soft_alpha(float radial, float es) {
    float s = max(es, 0.001f);
    return clamp((1.0f - radial) / s, 0.0f, 1.0f);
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

inline float gaussian_weight(float x, float sigma) {
    float s = max(sigma, 1e-6f);
    float t = x / s;
    return exp(-0.5f * t * t);
}

inline float bloom_threshold_softknee(float luma, float threshold, float knee) {
    float kneeWidth = threshold * knee;
    float lower = threshold - kneeWidth;
    float upper = threshold + kneeWidth;
    if (luma <= lower) return 0.0f;
    if (luma >= upper) return luma - threshold;
    float t = (luma - lower) / (2.0f * kneeWidth);
    return t * t * kneeWidth;
}

__kernel void DomeLensMainKernel(
    int W, int H,
    int projectionMode,      // 0 = Fisheye, 1 = Sphere
    float projAmount,        // FOV for mode=0, SphereStrength for mode=1
    float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    __global const float* input, __global float* output, __global float* highlight_out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    float s1 = max((float)W / (float)H, 1.0f);
    float s2 = max((float)H / (float)W, 1.0f);

    int jitterN = (superSample == 0) ? 1 : (superSample == 1 ? 2 : 4);
    float jStep = 1.0f / (float)jitterN;
    float jHalf = jStep * 0.5f;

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

            float cosT = cos(theta), sinT = sin(theta);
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
                float dx = edgeBlur * bandT * 2.0f;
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
                R += rCenter * (1.0f - bandT) + rSum * invCount * bandT;
                G += gCenter * (1.0f - bandT) + gSum * invCount * bandT;
                B += bCenter * (1.0f - bandT) + bSum * invCount * bandT;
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
    float A_sphere = A * inv;

    // Porter-Duff "over": refracted (premult by A_sphere) over original input
    // (input is already premultiplied). Outside sphere -> original pixel passes through.
    int outIdx = (y * W + x) * 4;
    float origR = input[outIdx + 0];
    float origG = input[outIdx + 1];
    float origB = input[outIdx + 2];
    float origA = input[outIdx + 3];
    float invSphere = 1.0f - A_sphere;
    output[outIdx + 0] = R * A_sphere + invSphere * origR;
    output[outIdx + 1] = G * A_sphere + invSphere * origG;
    output[outIdx + 2] = B * A_sphere + invSphere * origB;
    output[outIdx + 3] = A_sphere   + invSphere * origA;

    // luma *= A_sphere so outside-sphere pixels (A_sphere=0) contribute zero highlight.
    float luma = (0.299f * R + 0.587f * G + 0.114f * B) * A_sphere;
    float soft = bloom_threshold_softknee(luma, bloomThreshold, 0.5f);
    float u_center = ((float)x + 0.5f) / (float)W;
    float v_center = ((float)y + 0.5f) / (float)H;
    float r_center = compute_radial(u_center, v_center, s1, s2, vrad);
    float edgeMask = compute_band_gate(r_center, ew);
    float hl = soft * edgeMask * edgeMask * edgeHighlight;
    highlight_out[y * W + x] = hl;
}

__kernel void DomeLensBloomHKernel(
    int W, int H, float radius,
    __global const float* highlight_in, __global float* h_out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    int R = (int)ceil(radius);
    float sigma = radius / 3.0f;
    float sum = 0.0f, wsum = 0.0f;
    for (int i = -R; i <= R; ++i) {
        int xx = x + i;
        if (xx < 0 || xx >= W) continue;
        float w = gaussian_weight((float)i, sigma);
        sum += highlight_in[y * W + xx] * w;
        wsum += w;
    }
    h_out[y * W + x] = (wsum > 1e-6f) ? sum / wsum : 0.0f;
}

__kernel void DomeLensBloomVKernel(
    int W, int H, float radius,
    __global const float* bloom_h_in,
    __global const float* main_in,
    __global float* bloomed_out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    int R = (int)ceil(radius);
    float sigma = radius / 3.0f;
    float sum = 0.0f, wsum = 0.0f;
    for (int j = -R; j <= R; ++j) {
        int yy = y + j;
        if (yy < 0 || yy >= H) continue;
        float w = gaussian_weight((float)j, sigma);
        sum += bloom_h_in[yy * W + x] * w;
        wsum += w;
    }
    float bloom_v = (wsum > 1e-6f) ? sum / wsum : 0.0f;

    int idx = (y * W + x) * 4;
    bloomed_out[idx + 0] = main_in[idx + 0] + bloom_v;
    bloomed_out[idx + 1] = main_in[idx + 1] + bloom_v;
    bloomed_out[idx + 2] = main_in[idx + 2] + bloom_v;
    bloomed_out[idx + 3] = main_in[idx + 3];
}

__kernel void DomeLensSpreadHKernel(
    int W, int H, float radius,
    __global const float* bloomed_in, __global float* spread_h_out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    int R = (int)ceil(radius);
    float sigma = radius / 3.0f;
    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, sumA = 0.0f, wsum = 0.0f;
    for (int i = -R; i <= R; ++i) {
        int xx = x + i;
        if (xx < 0 || xx >= W) continue;
        float w = gaussian_weight((float)i, sigma);
        int idx = (y * W + xx) * 4;
        sumR += bloomed_in[idx + 0] * w;
        sumG += bloomed_in[idx + 1] * w;
        sumB += bloomed_in[idx + 2] * w;
        sumA += bloomed_in[idx + 3] * w;
        wsum += w;
    }
    float invW = (wsum > 1e-6f) ? 1.0f / wsum : 0.0f;
    int oIdx = (y * W + x) * 4;
    spread_h_out[oIdx + 0] = sumR * invW;
    spread_h_out[oIdx + 1] = sumG * invW;
    spread_h_out[oIdx + 2] = sumB * invW;
    spread_h_out[oIdx + 3] = sumA * invW;
}

__kernel void DomeLensSpreadVKernel(
    int W, int H, float radius, float vrad, float edgeSpread,
    __global const float* spread_h_in,
    __global const float* bloomed_in,
    __global float* dst_out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    int R = (int)ceil(radius);
    float sigma = radius / 3.0f;
    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, sumA = 0.0f, wsum = 0.0f;
    for (int j = -R; j <= R; ++j) {
        int yy = y + j;
        if (yy < 0 || yy >= H) continue;
        float w = gaussian_weight((float)j, sigma);
        int idx = (yy * W + x) * 4;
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

    float s1 = max((float)W / (float)H, 1.0f);
    float s2 = max((float)H / (float)W, 1.0f);
    float u = ((float)x + 0.5f) / (float)W;
    float v = ((float)y + 0.5f) / (float)H;
    float radial = compute_radial(u, v, s1, s2, vrad);
    float outerMask = (radial >= 1.0f) ? 1.0f : 0.0f;
    float t = outerMask * edgeSpread;

    int idx = (y * W + x) * 4;
    dst_out[idx + 0] = bloomed_in[idx + 0] * (1.0f - t) + spR * t;
    dst_out[idx + 1] = bloomed_in[idx + 1] * (1.0f - t) + spG * t;
    dst_out[idx + 2] = bloomed_in[idx + 2] * (1.0f - t) + spB * t;
    dst_out[idx + 3] = bloomed_in[idx + 3] * (1.0f - t) + spA * t;
}
)CLC";

// v1.0 assumes Resolve serialises renders per cl_command_queue. The cached
// cl_kernel handles have mutable arg state (clSetKernelArg). If a future
// Resolve version dispatches two renders on the same queue concurrently,
// arg-set / enqueue would race. Mitigate then via clCloneKernel (OpenCL 2.1+)
// or per-dispatch kernel creation.
namespace {
    struct KernelCache {
        cl_program program;
        cl_kernel  main_kernel;
        cl_kernel  bloom_h_kernel;
        cl_kernel  bloom_v_kernel;
        cl_kernel  spread_h_kernel;
        cl_kernel  spread_v_kernel;
    };
    std::map<cl_command_queue, KernelCache> g_cache;
    std::mutex g_cacheMutex;
}

static bool checkErr(cl_int err, const char* op) {
    if (err == CL_SUCCESS) return true;
    (void)op;  // could log via ofxsLog in v1.1
    return false;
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
    if (!checkErr(err, "clBuildProgram")) {
        clReleaseProgram(prog);
        return nullptr;
    }

    cl_kernel main_k = clCreateKernel(prog, "DomeLensMainKernel", &err);
    if (!checkErr(err, "clCreateKernel main")) {
        clReleaseProgram(prog);
        return nullptr;
    }
    cl_kernel bh_k = clCreateKernel(prog, "DomeLensBloomHKernel", &err);
    if (!checkErr(err, "clCreateKernel bloom_h")) {
        clReleaseKernel(main_k);
        clReleaseProgram(prog);
        return nullptr;
    }
    cl_kernel bv_k = clCreateKernel(prog, "DomeLensBloomVKernel", &err);
    if (!checkErr(err, "clCreateKernel bloom_v")) {
        clReleaseKernel(bh_k);
        clReleaseKernel(main_k);
        clReleaseProgram(prog);
        return nullptr;
    }
    cl_kernel sh_k = clCreateKernel(prog, "DomeLensSpreadHKernel", &err);
    if (!checkErr(err, "clCreateKernel spread_h")) {
        clReleaseKernel(bv_k);
        clReleaseKernel(bh_k);
        clReleaseKernel(main_k);
        clReleaseProgram(prog);
        return nullptr;
    }
    cl_kernel sv_k = clCreateKernel(prog, "DomeLensSpreadVKernel", &err);
    if (!checkErr(err, "clCreateKernel spread_v")) {
        clReleaseKernel(sh_k);
        clReleaseKernel(bv_k);
        clReleaseKernel(bh_k);
        clReleaseKernel(main_k);
        clReleaseProgram(prog);
        return nullptr;
    }

    KernelCache kc { prog, main_k, bh_k, bv_k, sh_k, sv_k };
    auto inserted = g_cache.emplace(cmdQ, kc);
    return &inserted.first->second;
}

extern "C" void RunDomeLensMainKernel_CL(
    void* p_CmdQ, int W, int H,
    int projectionMode, float projAmount, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem inBuf  = (cl_mem)input;
    cl_mem outBuf = (cl_mem)output;
    cl_mem hlBuf  = (cl_mem)highlight_out;

    cl_int err = 0;
    int argIdx = 0;
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(int),   &W);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(int),   &H);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(int),   &projectionMode);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &projAmount);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &vrad);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &ew);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &es);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &er);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &ed);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &edgeBlur);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &edgeHighlight);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &bloomThreshold);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(int),   &samplingMode);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(int),   &superSample);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(cl_mem), &inBuf);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(cl_mem), &outBuf);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(cl_mem), &hlBuf);
    if (!checkErr(err, "clSetKernelArg main")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->main_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}

extern "C" void RunDomeLensBloomHKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* highlight_in, float* h_out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem inBuf  = (cl_mem)highlight_in;
    cl_mem outBuf = (cl_mem)h_out;

    cl_int err = 0;
    int argIdx = 0;
    err |= clSetKernelArg(kc->bloom_h_kernel, argIdx++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->bloom_h_kernel, argIdx++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->bloom_h_kernel, argIdx++, sizeof(float),  &radius);
    err |= clSetKernelArg(kc->bloom_h_kernel, argIdx++, sizeof(cl_mem), &inBuf);
    err |= clSetKernelArg(kc->bloom_h_kernel, argIdx++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg bloom_h")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->bloom_h_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}

extern "C" void RunDomeLensBloomVKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem bhBuf   = (cl_mem)bloom_h_in;
    cl_mem mainBuf = (cl_mem)main_in;
    cl_mem outBuf  = (cl_mem)bloomed_out;

    cl_int err = 0;
    int argIdx = 0;
    err |= clSetKernelArg(kc->bloom_v_kernel, argIdx++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->bloom_v_kernel, argIdx++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->bloom_v_kernel, argIdx++, sizeof(float),  &radius);
    err |= clSetKernelArg(kc->bloom_v_kernel, argIdx++, sizeof(cl_mem), &bhBuf);
    err |= clSetKernelArg(kc->bloom_v_kernel, argIdx++, sizeof(cl_mem), &mainBuf);
    err |= clSetKernelArg(kc->bloom_v_kernel, argIdx++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg bloom_v")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->bloom_v_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}

extern "C" void RunDomeLensSpreadHKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* bloomed_in, float* spread_h_out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem inBuf  = (cl_mem)bloomed_in;
    cl_mem outBuf = (cl_mem)spread_h_out;

    cl_int err = 0;
    int argIdx = 0;
    err |= clSetKernelArg(kc->spread_h_kernel, argIdx++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->spread_h_kernel, argIdx++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->spread_h_kernel, argIdx++, sizeof(float),  &radius);
    err |= clSetKernelArg(kc->spread_h_kernel, argIdx++, sizeof(cl_mem), &inBuf);
    err |= clSetKernelArg(kc->spread_h_kernel, argIdx++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg spread_h")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->spread_h_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}

extern "C" void RunDomeLensSpreadVKernel_CL(
    void* p_CmdQ, int W, int H, float radius, float vrad, float edgeSpread,
    const float* spread_h_in, const float* bloomed_in, float* dst_out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem shBuf  = (cl_mem)spread_h_in;
    cl_mem bBuf   = (cl_mem)bloomed_in;
    cl_mem outBuf = (cl_mem)dst_out;

    cl_int err = 0;
    int argIdx = 0;
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(float),  &radius);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(float),  &vrad);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(float),  &edgeSpread);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(cl_mem), &shBuf);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(cl_mem), &bBuf);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg spread_v")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->spread_v_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}
