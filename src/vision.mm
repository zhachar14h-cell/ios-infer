#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#include "q4ios/vision.h"
#include "q4ios/kernels.h"
#include "posix_io.h"
#include <cmath>
#include <cstring>

namespace q4ios {
using detail::check;
namespace {
struct ProfileSpec {
    uint32_t patch, side, width, heads, depth, intermediate, hidden, minPixels, maxPixels;
    uint32_t patchCols() const { return 6*patch*patch; }
    uint32_t dim() const { return width/heads; }
};
ProfileSpec profile(const ModelFiles& files) {
    if (!files.hasVisual())
        throw std::runtime_error("visual_encoder.q4moe unavailable "+std::string(files.visualIssue()));
    if (files.header(Role::Visual).hidden==256) return {2,4,32,4,2,64,256,16,4096};
    return {16,48,1152,16,27,4304,2048,65536,589824};
}

template<class T> auto own(T object) {
    check(object!=nullptr,"ImageIO or CoreGraphics could not decode or render the image");
    return std::unique_ptr<std::remove_pointer_t<T>,decltype(&CFRelease)>(object,CFRelease);
}

struct Bitmap {
    uint32_t height, width;
    std::vector<uint8_t> rgba;
};
std::pair<uint32_t,uint32_t> resize(double h, double w, ProfileSpec p, VisionOptions options) {
    const double factor=2*p.patch;
    const double lo=options.minPixels ? options.minPixels : p.minPixels;
    const double hi=options.maxPixels ? options.maxPixels : p.maxPixels;
    check(h>0 && w>0 && lo<=hi && hi>=factor*factor,"invalid image size or pixel limits");
    double height=std::max(factor,std::round(h/factor)*factor);
    double width=std::max(factor,std::round(w/factor)*factor);
    if (height*width>hi) {
        double beta=std::sqrt(h*w/hi);
        height=std::max(factor,std::floor(h/beta/factor)*factor);
        width=std::max(factor,std::floor(w/beta/factor)*factor);
    } else if (height*width<lo) {
        double beta=std::sqrt(lo/(h*w));
        height=std::ceil(h*beta/factor)*factor;
        width=std::ceil(w*beta/factor)*factor;
    }
    check(height*width<=UINT32_MAX/6,"resized image too large");
    return {uint32_t(height),uint32_t(width)};
}

Bitmap render(CGImageSourceRef source, ProfileSpec p, VisionOptions options,
              const std::function<void(uint64_t)>& reserve) {
    NSDictionary* props=CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source,0,nullptr));
    unsigned o=[props[(__bridge NSString*)kCGImagePropertyOrientation] unsignedIntValue];
    if (o<1 || o>8) o=1;
    NSDictionary* decode=@{(__bridge NSString*)kCGImageSourceShouldCache:@NO};
    auto image=own(CGImageSourceCreateImageAtIndex(source,0,(__bridge CFDictionaryRef)decode));
    auto h=CGImageGetHeight(image.get()), w=CGImageGetWidth(image.get());
    if (o>=5) std::swap(h,w);
    auto [height,width]=resize(h,w,p,options);
    // A full-resolution decode can temporarily cost more than the tower.
    // This phase completes before the weights are loaded.
    if (reserve) {
        auto bytes=(static_cast<__int128>(h)*w+size_t(height)*width)*4;
        check(bytes<=UINT64_MAX,"decoded image too large");
        reserve(uint64_t(bytes));
    }
    Bitmap bitmap{height,width,std::vector<uint8_t>(size_t(height)*width*4)};
    auto color=own(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    auto ctx=own(CGBitmapContextCreate(bitmap.rgba.data(),width,height,8,4*size_t(width),color.get(),
                                     kCGImageAlphaNoneSkipLast | CGBitmapInfo(kCGBitmapByteOrder32Big)));
    // CoreGraphics uses a bottom-left drawing origin. Bitmap memory starts
    // with the top scanline. Use signed permutations for all eight EXIF cases.
    const CGFloat x=width, y=height;
    const CGAffineTransform transforms[]={
        { 1, 0, 0, 1,0,0}, {-1, 0, 0, 1,x,0}, {-1, 0, 0,-1,x,y}, { 1, 0, 0,-1,0,y},
        { 0,-1,-1, 0,x,y}, { 0,-1, 1, 0,0,y}, { 0, 1, 1, 0,0,0}, { 0, 1,-1, 0,x,0}
    };
    CGContextConcatCTM(ctx.get(),transforms[o-1]);
    CGContextSetInterpolationQuality(ctx.get(),kCGInterpolationHigh);
    CGContextDrawImage(ctx.get(),CGRectMake(0,0,o>=5 ? y : x,o>=5 ? x : y),image.get());
    return bitmap;
}

// Write directly into the reusable Metal input range, without a second
// full-sized host patch array. Duplicate each channel plane in temporal order.
void pack(const Bitmap& bitmap, uint32_t patch, float* dst) {
    for (uint32_t y=0;y<bitmap.height;y+=2*patch)
        for (uint32_t x=0;x<bitmap.width;x+=2*patch)
            for (uint32_t r=0;r<2;++r) for (uint32_t c=0;c<2;++c)
                for (uint32_t channel=0;channel<3;++channel) {
                    for (uint32_t i=0;i<patch;++i) for (uint32_t j=0;j<patch;++j) {
                        auto at=(y+r*patch+i)*bitmap.width+x+c*patch+j;
                        *dst++=(bitmap.rgba[4*at+channel]/255.f-0.5f)/0.5f;
                    }
                    std::copy_n(dst-patch*patch,patch*patch,dst);
                    dst+=patch*patch;
                }
}

void require(id object,NSError* error,const char* name) {
    if (!object) throw std::runtime_error(std::string(name)+" "+
                                         (error ? error.localizedDescription.UTF8String : "failed"));
}
id<MTLLibrary> visionLibrary(id<MTLDevice> device,id<MTLLibrary> lib) {
    // MetalContext already tried the bundle's default.metallib.
    if ([lib newFunctionWithName:@"q4v_linear"]) return lib;
    NSString* path=[NSBundle.mainBundle pathForResource:@"qwen4_vision" ofType:@"metal"];
    if (!path) path=@"src/shaders/qwen4_vision.metal";
    NSError* error=nil;
    auto source=[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
    require(source,error,"read vision MSL");
    auto options=[MTLCompileOptions new];
    if (@available(macOS 15.0,iOS 18.0,*)) {
        options.mathMode=MTLMathModeFast;
        options.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsFast;
    }
    lib=[device newLibraryWithSource:source options:options error:&error];
    require(lib,error,"compile vision MSL");
    return lib;
}

using Pipeline=id<MTLComputePipelineState>;
enum Mode : uint32_t { Linear, Residual, TanhGelu, ErfGelu };
} // namespace

struct VisionEncoder::Impl {
    const ModelFiles& files;
    const MetalContext& metal;
    const ProfileSpec p;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    Pipeline pipeline(NSString* name) {
        auto fn=[library newFunctionWithName:name];
        require(fn,nil,name.UTF8String);
        NSError* error=nil;
        auto state=[device newComputePipelineStateWithFunction:fn error:&error];
        require(state,error,name.UTF8String);
        check(state.threadExecutionWidth==32,"vision requires 32-lane simdgroups");
        return state;
    }
    Pipeline mat=pipeline(@"q4v_linear"), position=pipeline(@"q4v_position"),
             ln=pipeline(@"q4v_norm"), rotate=pipeline(@"q4v_rope"), attend=pipeline(@"q4v_attention");
    id<MTLCommandBuffer> cmd=nil;
    id<MTLComputeCommandEncoder> enc=nil;
    std::shared_ptr<ModelFiles::VisualCharge> charge;
    MetalBuffer weights, scratch;
    static constexpr uint32_t queryTile=128, mlpTile=512;

    Impl(const ModelFiles& f,const MetalContext& m)
        : files(f),metal(m),p(profile(f)),device((__bridge id<MTLDevice>)m.device()),
          queue((__bridge id<MTLCommandQueue>)Kernels::queue(m)),
          library(visionLibrary(device,(__bridge id<MTLLibrary>)Kernels::library(m))) {}

    static uint64_t scratchBytes(ProfileSpec spec,uint32_t n) {
        const size_t width=spec.width, grid=n*width;
        // Keep only X and the frame's K,V across query tiles. Reuse the same
        // range for input, feed-forward activations, and compact merger output.
        size_t work=std::max({size_t(n)*spec.patchCols(),2*grid+2*width*std::min(n,queryTile),
                              (width+spec.intermediate)*std::min(n,mlpTile),size_t(n/4)*spec.hidden});
        return detail::up((grid+work)*sizeof(float),page);
    }
    void load(uint32_t n) {
        const auto bytes=files.header(Role::Visual).fileBytes;
        const auto temporary=scratchBytes(p,n);
        check(bytes<=metal.maxBufferLength() && temporary<=metal.maxBufferLength(),"vision buffer too large");
        detail::Fd fd(files.openReader(Role::Visual,true));
        charge=files.chargeVisual(bytes+temporary);
        weights=metal.resident(bytes);
        scratch=metal.resident(temporary);
        detail::preadAll(fd.value,weights.contents(),bytes,0);
    }
    void begin() {
        // All bindings are owned here until the synchronous completion fence.
        cmd=[queue commandBufferWithUnretainedReferences];
        enc=[cmd computeCommandEncoder];
        require(enc,nil,"vision command encoder");
    }
    void finish() {
        [enc endEncoding];
        enc=nil;
        Kernels::commitCommand(metal,(__bridge void*)cmd);
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) require(nil,cmd.error,"vision GPU command");
        cmd=nil;
    }

    void dispatch(Pipeline state, std::initializer_list<View> views, std::initializer_list<uint32_t> args,
                  uint32_t x, uint32_t y=1, uint32_t threads=32, bool groups=true) {
        [enc setComputePipelineState:state];
        NSUInteger i=0;
        for (const auto& v:views)
            [enc setBuffer:(__bridge id<MTLBuffer>)v.buffer.native() offset:v.offset atIndex:i++];
        [enc setBytes:args.begin() length:args.size()*sizeof(uint32_t) atIndex:i];
        auto size=MTLSizeMake(x,y,1), block=MTLSizeMake(threads,1,1);
        if (groups) [enc dispatchThreadgroups:size threadsPerThreadgroup:block];
        else [enc dispatchThreads:size threadsPerThreadgroup:block];
    }
    View tensor(const std::string& name) const {
        auto& e=files.findVisual("model.visual."+name);
        return {weights,e.offset,e.length};
    }
    View buffer(size_t start,size_t count) const {
        return View{scratch,0,scratch.size()}.sub(start*4,count*4);
    }
    void linear(const std::string& name, View in, View out, uint32_t batch, Mode mode=Linear,
                uint32_t first=0) {
        const auto& w=files.findVisual("model.visual."+name+".weight");
        uint32_t cols=w.dims[1], rows=uint32_t(out.bytes/(batch*4));
        check(first+rows<=w.dims[0] && in.bytes==size_t(batch)*cols*4,"vision projection shape");
        View matrix{weights,w.offset+size_t(first)*w.rowBytes,size_t(rows)*w.rowBytes};
        auto bias=tensor(name+".bias").sub(2*first,2*rows);
        dispatch(mat,{matrix,bias,in,out},{cols,rows,batch,uint32_t(w.codec()),mode},
                 (rows+31)/32,(batch+31)/32,128);
    }
    void norm(const std::string& name, View in, View out, uint32_t batch) {
        dispatch(ln,{in,tensor(name+".weight"),tensor(name+".bias"),out},{p.width},batch);
    }
    void block(uint32_t layer, View x, uint32_t n, uint32_t w) {
        const auto prefix="blocks."+std::to_string(layer)+".";
        const auto qkv=prefix+"attn.qkv";
        const size_t width=p.width, grid=n*width;
        auto kv=buffer(grid,2*grid);
        // Project the K,V rows of the fused matrix before updating any
        // residual. Q uses the same norm1 on the still-unmodified query tile.
        for (uint32_t i=0;i<n;i+=queryTile) {
            auto b=std::min(queryTile,n-i);
            auto z=buffer(3*grid,b*width);
            norm(prefix+"norm1",x.sub(i*width*4,b*width*4),z,b);
            linear(qkv,z,kv.sub(i*width*8,b*width*8),b,Linear,p.width);
        }
        dispatch(rotate,{kv},{w,p.width,p.dim(),2*p.width,0},n*p.width/2,1,128,false);
        for (uint32_t i=0;i<n;i+=queryTile) {
            auto b=std::min(queryTile,n-i);
            auto xi=x.sub(i*width*4,b*width*4);
            auto z=buffer(3*grid,b*width), q=buffer(3*grid+b*width,b*width);
            norm(prefix+"norm1",xi,z,b);
            linear(qkv,z,q,b);
            dispatch(rotate,{q},{w,p.width,p.dim(),p.width,i},b*p.width/2,1,128,false);
            dispatch(attend,{q,kv,z},{n,p.width,p.dim()},p.heads,b);
            linear(prefix+"attn.proj",z,xi,b,Residual);
        }
        for (uint32_t i=0;i<n;i+=mlpTile) {
            auto b=std::min(mlpTile,n-i);
            auto xi=x.sub(i*width*4,b*width*4);
            auto z=buffer(grid,b*width), mid=buffer(grid+b*width,b*p.intermediate);
            norm(prefix+"norm2",xi,z,b);
            linear(prefix+"mlp.linear_fc1",z,mid,b,TanhGelu);
            linear(prefix+"mlp.linear_fc2",mid,xi,b,Residual);
        }
    }

    EncodedImage run(std::span<const float> patches,uint32_t t,uint32_t h,uint32_t w,
                     const Bitmap* bitmap=nullptr) {
        check(t && h && w && !(h%2) && !(w%2) && size_t(h)*w<=UINT32_MAX/t,
              "invalid visual patch grid");
        uint32_t n=h*w;
        check(n<=UINT32_MAX/(2*p.width),"visual frame too large");
        size_t frame=size_t(n)*p.patchCols(), grid=size_t(n)*p.width, merged=size_t(n/4)*p.hidden;
        check(bitmap || patches.size()==frame*t,"visual patch count mismatch");
        load(n);
        EncodedImage result{t,h/2,w/2,p.hidden,{}};
        result.embeddings.resize(merged*t);
        auto x=buffer(0,grid), input=buffer(grid,frame), z=buffer(grid,grid), out=buffer(grid,merged);
        for (uint32_t ft=0;ft<t;++ft) {
            if (bitmap) pack(*bitmap,p.patch,input.data());
            else std::memcpy(input.data(),patches.data()+ft*frame,input.bytes);
            for (uint32_t layer=0;layer<p.depth;++layer) {
                @autoreleasepool {
                    begin();
                    if (!layer) {
                        linear("patch_embed.proj",input,x,n);
                        dispatch(position,{x,tensor("pos_embed.weight")},{h,w,p.width,p.side},uint32_t(grid),1,128,false);
                    }
                    block(layer,x,n,w);
                    finish();
                }
            }
            begin();
            norm("merger.norm",x,z,n);
            // Adjacent groups of four normalized rows already form the 2x2 concatenation.
            linear("merger.linear_fc1",z,x,n/4,ErfGelu);
            linear("merger.linear_fc2",x,out,n/4);
            finish();
            std::memcpy(result.embeddings.data()+ft*merged,out.data(),out.bytes);
        }
        return result;
    }
};

uint64_t VisionEncoder::workingBytes(const ModelFiles& files,uint32_t frames,uint64_t framePatches) {
    auto spec=profile(files);
    check(frames && framePatches && framePatches<=UINT32_MAX/frames,"invalid visual patch grid");
    auto temporary=Impl::scratchBytes(spec,uint32_t(framePatches));
    // Include the compact host copy, which coexists with both Metal buffers.
    return files.header(Role::Visual).fileBytes+std::max<uint64_t>(32ull<<20,temporary)+
           framePatches*frames*spec.hidden;
}

EncodedImage VisionEncoder::encodeImage(const ModelFiles& files,const MetalContext& metal,
                                        std::span<const uint8_t> bytes,const std::filesystem::path* path,
                                        const VisionOptions& options,const Reserve& reserve) {
    auto p=profile(files);
    Bitmap bitmap;
    @autoreleasepool {
        if (path) {
            auto url=[NSURL fileURLWithFileSystemRepresentation:path->c_str() isDirectory:NO relativeToURL:nil];
            auto source=own(CGImageSourceCreateWithURL((__bridge CFURLRef)url,nullptr));
            bitmap=render(source.get(),p,options,reserve);
        } else {
            check(!bytes.empty(),"empty image data");
            auto data=own(CFDataCreateWithBytesNoCopy(nullptr,bytes.data(),bytes.size(),kCFAllocatorNull));
            auto source=own(CGImageSourceCreateWithData(data.get(),nullptr));
            bitmap=render(source.get(),p,options,reserve);
        }
    }
    @autoreleasepool {
        auto h=bitmap.height/p.patch, w=bitmap.width/p.patch;
        if (reserve) reserve(workingBytes(files,1,size_t(h)*w));
        return Impl(files,metal).run({},1,h,w,&bitmap);
    }
}
EncodedImage VisionEncoder::encodeImageData(const ModelFiles& files,const MetalContext& metal,
                                             std::span<const uint8_t> bytes,const VisionOptions& options) {
    return encodeImage(files,metal,bytes,nullptr,options,{});
}
EncodedImage VisionEncoder::encodeImageFile(const ModelFiles& files,const MetalContext& metal,
                                             const std::filesystem::path& path,const VisionOptions& options) {
    return encodeImage(files,metal,{},&path,options,{});
}
EncodedImage VisionEncoder::encodePatches(const ModelFiles& files,const MetalContext& metal,
                                           std::span<const float> patches,uint32_t t,uint32_t h,uint32_t w) {
    @autoreleasepool { return Impl(files,metal).run(patches,t,h,w); }
}
} // namespace q4ios
