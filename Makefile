# macOS universal build for EGO Fisheye OFX (Metal + OpenCL + CPU).
# Windows builds via projects/DomeLens.vcxproj (MSVC); this Makefile is macOS-only.
UNAME_SYSTEM := $(shell uname -s)

SDK = vendor/openfx-sdk
# NOTE: do NOT add -fvisibility=hidden. The OFX entry points (OfxGetNumberOfPlugins,
# OfxGetPlugin, OfxSetHost) are declared `extern` with NO visibility("default")
# attribute on non-Windows (see ofxCore.h). With -fvisibility=hidden they get
# hidden -> the host dlopen()s the bundle but can't find the entry points ->
# "Failed to load". Default visibility keeps them exported.
CXXFLAGS = -std=c++14 -O2 -DNDEBUG \
           -DCL_SILENCE_DEPRECATION -Wno-deprecated-declarations \
           -I$(SDK)/OpenFX-1.4/include -I$(SDK)/Support/include

ifeq ($(UNAME_SYSTEM), Darwin)
    ARCH_FLAGS = -arch arm64 -arch x86_64
    CXXFLAGS  += $(ARCH_FLAGS)
    LDFLAGS = -bundle -F/Library/Frameworks \
              -framework OpenCL -framework Metal -framework Foundation -framework AppKit \
              $(ARCH_FLAGS)
    BUNDLE = EgoFX.Fisheye.ofx.bundle
    BUNDLE_DIR = $(BUNDLE)/Contents/MacOS
else
    $(error This Makefile is macOS-only; build Windows via projects/DomeLens.vcxproj)
endif

SUPPORT_OBJS = ofxsCore.o ofxsImageEffect.o ofxsInteract.o ofxsLog.o \
               ofxsMultiThread.o ofxsParams.o ofxsProperty.o ofxsPropertyValidation.o
PLUGIN_OBJS  = GenerativeFisheyePlugin.o OpenCLKernel.o MetalKernel.o

EgoFX.Fisheye.ofx: $(PLUGIN_OBJS) $(SUPPORT_OBJS)
	$(CXX) $^ -o $@ $(LDFLAGS)
	mkdir -p $(BUNDLE_DIR) $(BUNDLE)/Contents/Resources
	cp EgoFX.Fisheye.ofx $(BUNDLE_DIR)/
	cp publish/mac/Info.plist $(BUNDLE)/Contents/Info.plist
	cp resources/com.egotv.fisheye.png $(BUNDLE)/Contents/Resources/ 2>/dev/null || true

GenerativeFisheyePlugin.o: src/GenerativeFisheyePlugin.cpp
	$(CXX) -c $< $(CXXFLAGS) -o $@
OpenCLKernel.o: src/kernels/OpenCLKernel.cpp
	$(CXX) -c $< $(CXXFLAGS) -o $@
MetalKernel.o: src/kernels/MetalKernel.mm
	$(CXX) -c $< $(CXXFLAGS) -o $@
%.o: $(SDK)/Support/Library/%.cpp
	$(CXX) -c $< $(CXXFLAGS) -o $@

clean:
	rm -f *.o EgoFX.Fisheye.ofx
	rm -rf $(BUNDLE)

install: EgoFX.Fisheye.ofx
	cp -fr $(BUNDLE) /Library/OFX/Plugins
