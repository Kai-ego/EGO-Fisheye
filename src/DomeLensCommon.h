#pragma once

#include "ofxsImageEffect.h"
#include "ofxsProcessing.h"

// Shared parameter identifiers (used by both Fisheye and Sphere plugins).
// First-param identifiers (kParamFov, kParamSphereStrength) live in the
// per-plugin .cpp file since they are NOT shared.
#define kParamViewRadius     "viewRadius"
#define kParamEdgeWidth      "edgeWidth"
#define kParamEdgeSoftness   "edgeSoftness"
#define kParamEdgeRefraction "edgeRefraction"
#define kParamEdgeDispersion "edgeDispersion"
#define kParamEdgeBlur       "edgeBlur"
#define kParamEdgeSpread     "edgeSpread"
#define kParamSpreadRadius   "spreadRadius"
#define kParamEdgeHighlight  "edgeHighlight"
#define kParamBloomThreshold "bloomThreshold"
#define kParamSamplingMode   "samplingMode"
#define kParamSuperSample    "superSample"

////////////////////////////////////////////////////////////////////////////////
// CUDA / OpenCL kernel forward declarations (shared by all per-plugin .cpps).
////////////////////////////////////////////////////////////////////////////////

// CUDA backend
extern "C" void RunDomeLensMainKernel(
    void* p_Stream, int W, int H,
    int projectionMode, float projAmount, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out);

extern "C" void RunDomeLensBloomHKernel(
    void* p_Stream, int W, int H, float radius,
    const float* highlight_in, float* h_out);

extern "C" void RunDomeLensBloomVKernel(
    void* p_Stream, int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out);

// OpenCL backend
extern "C" void RunDomeLensMainKernel_CL(
    void* p_CmdQ, int W, int H,
    int projectionMode, float projAmount, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out);

extern "C" void RunDomeLensBloomHKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* highlight_in, float* h_out);

extern "C" void RunDomeLensBloomVKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out);

// Spread kernels (CUDA)
extern "C" void RunDomeLensSpreadHKernel(
    void* p_Stream, int W, int H, float radius,
    const float* bloomed_in, float* spread_h_out);

extern "C" void RunDomeLensSpreadVKernel(
    void* p_Stream, int W, int H, float radius, float vrad, float edgeSpread,
    const float* spread_h_in, const float* bloomed_in, float* dst_out);

// Spread kernels (OpenCL)
extern "C" void RunDomeLensSpreadHKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* bloomed_in, float* spread_h_out);

extern "C" void RunDomeLensSpreadVKernel_CL(
    void* p_CmdQ, int W, int H, float radius, float vrad, float edgeSpread,
    const float* spread_h_in, const float* bloomed_in, float* dst_out);

////////////////////////////////////////////////////////////////////////////////
// Shared processor. Handles both fisheye (mode=0) and sphere (mode=1) projections.
////////////////////////////////////////////////////////////////////////////////

class DomeLensProcessor : public OFX::ImageProcessor {
public:
    explicit DomeLensProcessor(OFX::ImageEffect& p_Instance);
    virtual void processImagesCUDA() override;
    virtual void processImagesOpenCL() override;
    virtual void multiThreadProcessImages(OfxRectI p_ProcWindow) override;

    void setSrcImg(OFX::Image* p_SrcImg);
    void setParams(int projectionMode, float projAmount, float viewRadius,
                   float edgeWidth, float edgeSoft, float edgeRefr, float edgeDisp,
                   float edgeBlur, float edgeSpread, float spreadRadius,
                   float edgeHighlight, float bloomThreshold,
                   int samplingMode, int superSample);
private:
    OFX::Image* _srcImg;
    int   _projectionMode;
    float _projAmount;
    float _vrad;
    float _ew, _es, _er, _ed;
    float _eblur, _espread, _sradius, _ehl, _bthresh;
    int   _samplingMode, _superSample;

    void cpuMainPass(OfxRectI win, int W, int H, float s1, float s2,
                     const float* src, float* hl_out, bool write_main, float* main_out = nullptr);
    void cpuBloomH(int W, int H, float radius, const float* hl_in, float* h_out);
    void cpuBloomVComposite(OfxRectI win, int W, int H, float radius,
                            const float* bloom_h_in, const float* main_in);
    void cpuSpreadH(int W, int H, float radius, const float* bloomed_in, float* spread_h_out);
    void cpuSpreadVComposite(OfxRectI win, int W, int H, float radius, float vrad,
                             const float* spread_h_in, const float* bloomed_in);
};

////////////////////////////////////////////////////////////////////////////////
// Adds 12 shared param descriptors to p_Desc. Caller (Fisheye/Sphere factory) is
// responsible for defining the first param + creating the "Lens" page first.
////////////////////////////////////////////////////////////////////////////////
void describeCommonParams(OFX::ImageEffectDescriptor& p_Desc, OFX::PageParamDescriptor* lensPage);

////////////////////////////////////////////////////////////////////////////////
// Per-plugin factory class declarations (instantiated by OFX::Plugin::getPluginIDs
// in DomeLensCommon.cpp; implementations live in per-plugin .cpp files).
////////////////////////////////////////////////////////////////////////////////

class DomeLensFisheyeFactory : public OFX::PluginFactoryHelper<DomeLensFisheyeFactory>
{
public:
    DomeLensFisheyeFactory();
    virtual void load() {}
    virtual void unload() {}
    virtual void describe(OFX::ImageEffectDescriptor& p_Desc);
    virtual void describeInContext(OFX::ImageEffectDescriptor& p_Desc, OFX::ContextEnum p_Context);
    virtual OFX::ImageEffect* createInstance(OfxImageEffectHandle p_Handle, OFX::ContextEnum p_Context);
};

class DomeLensSphereFactory : public OFX::PluginFactoryHelper<DomeLensSphereFactory>
{
public:
    DomeLensSphereFactory();
    virtual void load() {}
    virtual void unload() {}
    virtual void describe(OFX::ImageEffectDescriptor& p_Desc);
    virtual void describeInContext(OFX::ImageEffectDescriptor& p_Desc, OFX::ContextEnum p_Context);
    virtual OFX::ImageEffect* createInstance(OfxImageEffectHandle p_Handle, OFX::ContextEnum p_Context);
};
