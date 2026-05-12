#ifdef _WIN64
#include <Windows.h>
#else
#include <pthread.h>
#endif
#include <map>
#include <stdio.h>

#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

// DomeLensFisheye - OpenCL kernel
// Same math as the CUDA version.
const char *KernelSource = "\n" \
"float projectionMap(int mode, float i, float fov, float sphereStrength)              \n" \
"{                                                                                    \n" \
"    if (mode == 0) {                                                                 \n" \
"        float alpha = fov * (3.14159265358979323846f / 360.0f);                      \n" \
"        float A = alpha * alpha;                                                     \n" \
"        float B = i * i * A;                                                         \n" \
"        float NB = 945.0f - 105.0f * B + B * B;                                      \n" \
"        float DA = 945.0f - 420.0f * A + 15.0f * A * A;                              \n" \
"        float NA = 945.0f - 105.0f * A + A * A;                                      \n" \
"        float DB = 945.0f - 420.0f * B + 15.0f * B * B;                              \n" \
"        return i * NB * DA / (NA * DB);                                              \n" \
"    } else {                                                                         \n" \
"        float taylor = 0.5708f * i - 0.6460f * i*i*i + 0.0797f * i*i*i*i*i;          \n" \
"        float r = i + sphereStrength * taylor;                                       \n" \
"        return r > 1.0f ? 1.0f : r;                                                  \n" \
"    }                                                                                \n" \
"}                                                                                    \n" \
"                                                                                     \n" \
"float sample_bilinear_channel(__global const float* img, int W, int H,               \n" \
"                              float u, float v, int c)                               \n" \
"{                                                                                    \n" \
"    float fx = u * (float)W - 0.5f;                                                  \n" \
"    float fy = v * (float)H - 0.5f;                                                  \n" \
"    int x0 = (int)floor(fx);                                                         \n" \
"    int y0 = (int)floor(fy);                                                         \n" \
"    int x1 = x0 + 1;                                                                 \n" \
"    int y1 = y0 + 1;                                                                 \n" \
"    if (x0 < 0 || x1 >= W || y0 < 0 || y1 >= H) return 0.0f;                         \n" \
"    float tx = fx - (float)x0;                                                       \n" \
"    float ty = fy - (float)y0;                                                       \n" \
"    int i00 = (y0 * W + x0) * 4 + c;                                                 \n" \
"    int i10 = (y0 * W + x1) * 4 + c;                                                 \n" \
"    int i01 = (y1 * W + x0) * 4 + c;                                                 \n" \
"    int i11 = (y1 * W + x1) * 4 + c;                                                 \n" \
"    return img[i00] * (1.0f - tx) * (1.0f - ty)                                      \n" \
"         + img[i10] * tx * (1.0f - ty)                                               \n" \
"         + img[i01] * (1.0f - tx) * ty                                               \n" \
"         + img[i11] * tx * ty;                                                       \n" \
"}                                                                                    \n" \
"                                                                                     \n" \
"__kernel void DomeLensKernel(                                                        \n" \
"   int p_Width,                                                                      \n" \
"   int p_Height,                                                                     \n" \
"   int p_ProjectionMode,                                                             \n" \
"   float p_FOV,                                                                      \n" \
"   float p_SphereStrength,                                                           \n" \
"   float p_SphereScale,                                                              \n" \
"   float p_EdgeWidth,                                                                \n" \
"   float p_EdgeRefraction,                                                           \n" \
"   float p_EdgeDispersion,                                                           \n" \
"   float p_EdgeSoftness,                                                             \n" \
"   __global const float* p_Input,                                                    \n" \
"   __global float* p_Output)                                                         \n" \
"{                                                                                    \n" \
"    int x = get_global_id(0);                                                        \n" \
"    int y = get_global_id(1);                                                        \n" \
"    if (x >= p_Width || y >= p_Height) return;                                       \n" \
"                                                                                     \n" \
"    int outIdx = (y * p_Width + x) * 4;                                              \n" \
"                                                                                     \n" \
"    float Wf = (float)p_Width;                                                       \n" \
"    float Hf = (float)p_Height;                                                      \n" \
"    float s1 = (Wf > Hf) ? (Wf / Hf) : 1.0f;                                         \n" \
"    float s2 = (Hf > Wf) ? (Hf / Wf) : 1.0f;                                         \n" \
"                                                                                     \n" \
"    float u = ((float)x + 0.5f) / Wf;                                                \n" \
"    float v = ((float)y + 0.5f) / Hf;                                                \n" \
"    float cu = (u - 0.5f) * 2.0f * s1;                                               \n" \
"    float cv = (v - 0.5f) * 2.0f * s2;                                               \n" \
"                                                                                     \n" \
"    float i_norm = sqrt(cu * cu + cv * cv);                                          \n" \
"    float i_sphere = i_norm / fmax(p_SphereScale, 0.0001f);                          \n" \
"                                                                                     \n" \
"    if (i_sphere > 1.0f) {                                                           \n" \
"        p_Output[outIdx + 0] = 0.0f;                                                 \n" \
"        p_Output[outIdx + 1] = 0.0f;                                                 \n" \
"        p_Output[outIdx + 2] = 0.0f;                                                 \n" \
"        p_Output[outIdx + 3] = 0.0f;                                                 \n" \
"        return;                                                                      \n" \
"    }                                                                                \n" \
"                                                                                     \n" \
"    float theta = atan2(cv, cu);                                                     \n" \
"                                                                                     \n" \
"    float ew = fmax(p_EdgeWidth, 0.0001f);                                           \n" \
"    float band_t = fmax(0.0f, fmin(1.0f, (i_sphere + p_EdgeWidth - 1.0f) / ew));     \n" \
"    float i_eff = i_sphere - band_t * p_EdgeRefraction * 0.05f;                      \n" \
"                                                                                     \n" \
"    float r_src = projectionMap(p_ProjectionMode, i_eff, p_FOV, p_SphereStrength);   \n" \
"                                                                                     \n" \
"    float ca_scale = p_EdgeDispersion * 0.01f * i_sphere;                            \n" \
"    float r_R = r_src * (1.0f + ca_scale);                                           \n" \
"    float r_G = r_src;                                                               \n" \
"    float r_B = r_src * (1.0f - ca_scale);                                           \n" \
"                                                                                     \n" \
"    float ct = cos(theta);                                                           \n" \
"    float st = sin(theta);                                                           \n" \
"                                                                                     \n" \
"    float uR = 0.5f + r_R * ct * 0.495f / s1;                                        \n" \
"    float vR = 0.5f + r_R * st * 0.495f / s2;                                        \n" \
"    float uG = 0.5f + r_G * ct * 0.495f / s1;                                        \n" \
"    float vG = 0.5f + r_G * st * 0.495f / s2;                                        \n" \
"    float uB = 0.5f + r_B * ct * 0.495f / s1;                                        \n" \
"    float vB = 0.5f + r_B * st * 0.495f / s2;                                        \n" \
"                                                                                     \n" \
"    float R = sample_bilinear_channel(p_Input, p_Width, p_Height, uR, vR, 0);        \n" \
"    float G = sample_bilinear_channel(p_Input, p_Width, p_Height, uG, vG, 1);        \n" \
"    float B = sample_bilinear_channel(p_Input, p_Width, p_Height, uB, vB, 2);        \n" \
"                                                                                     \n" \
"    float es = fmax(p_EdgeSoftness, 0.0001f);                                        \n" \
"    float alpha = fmax(0.0f, fmin(1.0f, (1.0f - i_sphere) / es));                    \n" \
"                                                                                     \n" \
"    p_Output[outIdx + 0] = R * alpha;                                                \n" \
"    p_Output[outIdx + 1] = G * alpha;                                                \n" \
"    p_Output[outIdx + 2] = B * alpha;                                                \n" \
"    p_Output[outIdx + 3] = alpha;                                                    \n" \
"}                                                                                    \n" \
"\n";

void CheckError(cl_int p_Error, const char* p_Msg)
{
    if (p_Error != CL_SUCCESS)
    {
        fprintf(stderr, "%s [%d]\n", p_Msg, p_Error);
    }
}

class Locker
{
public:
    Locker()
    {
#ifdef _WIN64
        InitializeCriticalSection(&mutex);
#else
        pthread_mutex_init(&mutex, NULL);
#endif
    }

    ~Locker()
    {
#ifdef _WIN64
        DeleteCriticalSection(&mutex);
#else
        pthread_mutex_destroy(&mutex);
#endif
    }

    void Lock()
    {
#ifdef _WIN64
        EnterCriticalSection(&mutex);
#else
        pthread_mutex_lock(&mutex);
#endif
    }

    void Unlock()
    {
#ifdef _WIN64
        LeaveCriticalSection(&mutex);
#else
        pthread_mutex_unlock(&mutex);
#endif
    }

private:
#ifdef _WIN64
    CRITICAL_SECTION mutex;
#else
    pthread_mutex_t mutex;
#endif
};

void RunOpenCLKernel(void* p_CmdQ, int p_Width, int p_Height,
                     int p_ProjectionMode, float p_FOV, float p_SphereStrength,
                     float p_SphereScale, float p_EdgeWidth, float p_EdgeRefraction,
                     float p_EdgeDispersion, float p_EdgeSoftness,
                     const float* p_Input, float* p_Output)
{
    cl_int error;
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);

    static std::map<cl_command_queue, cl_device_id> deviceIdMap;
    static std::map<cl_command_queue, cl_kernel> kernelMap;
    static Locker locker;

    locker.Lock();

    cl_device_id deviceId = NULL;
    if (deviceIdMap.find(cmdQ) == deviceIdMap.end())
    {
        error = clGetCommandQueueInfo(cmdQ, CL_QUEUE_DEVICE, sizeof(cl_device_id), &deviceId, NULL);
        CheckError(error, "Unable to get the device");
        deviceIdMap[cmdQ] = deviceId;
    }
    else
    {
        deviceId = deviceIdMap[cmdQ];
    }

    cl_kernel kernel = NULL;
    if (kernelMap.find(cmdQ) == kernelMap.end())
    {
        cl_context clContext = NULL;
        error = clGetCommandQueueInfo(cmdQ, CL_QUEUE_CONTEXT, sizeof(cl_context), &clContext, NULL);
        CheckError(error, "Unable to get the context");

        cl_program program = clCreateProgramWithSource(clContext, 1, (const char **)&KernelSource, NULL, &error);
        CheckError(error, "Unable to create program");

        error = clBuildProgram(program, 0, NULL, NULL, NULL, NULL);
        CheckError(error, "Unable to build program");

        kernel = clCreateKernel(program, "DomeLensKernel", &error);
        CheckError(error, "Unable to create kernel");

        kernelMap[cmdQ] = kernel;
    }
    else
    {
        kernel = kernelMap[cmdQ];
    }

    locker.Unlock();

    int count = 0;
    error  = clSetKernelArg(kernel, count++, sizeof(int),   &p_Width);
    error |= clSetKernelArg(kernel, count++, sizeof(int),   &p_Height);
    error |= clSetKernelArg(kernel, count++, sizeof(int),   &p_ProjectionMode);
    error |= clSetKernelArg(kernel, count++, sizeof(float), &p_FOV);
    error |= clSetKernelArg(kernel, count++, sizeof(float), &p_SphereStrength);
    error |= clSetKernelArg(kernel, count++, sizeof(float), &p_SphereScale);
    error |= clSetKernelArg(kernel, count++, sizeof(float), &p_EdgeWidth);
    error |= clSetKernelArg(kernel, count++, sizeof(float), &p_EdgeRefraction);
    error |= clSetKernelArg(kernel, count++, sizeof(float), &p_EdgeDispersion);
    error |= clSetKernelArg(kernel, count++, sizeof(float), &p_EdgeSoftness);
    error |= clSetKernelArg(kernel, count++, sizeof(cl_mem), &p_Input);
    error |= clSetKernelArg(kernel, count++, sizeof(cl_mem), &p_Output);
    CheckError(error, "Unable to set kernel arguments");

    size_t localWorkSize[2], globalWorkSize[2];
    clGetKernelWorkGroupInfo(kernel, deviceId, CL_KERNEL_WORK_GROUP_SIZE, sizeof(size_t), localWorkSize, NULL);
    localWorkSize[1] = 1;
    globalWorkSize[0] = ((p_Width + localWorkSize[0] - 1) / localWorkSize[0]) * localWorkSize[0];
    globalWorkSize[1] = p_Height;

    clEnqueueNDRangeKernel(cmdQ, kernel, 2, NULL, globalWorkSize, localWorkSize, 0, NULL, NULL);
}
