#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Optional Metal 4 library. Keep the buffer order and parameter layout in
// sync with the scalar and simdgroup kernels in qwen4_kernels.metal.
struct DenseGemmParams { uint M, N, K, hasBias, outStride, first, mode, pad; };
using Dims = dextents<int32_t,2>;
template<typename T> using MatrixTensor = tensor<device T,Dims,tensor_inline>;

template<typename Acc>
inline void clear_tile(thread Acc& a) {
    #pragma clang loop unroll(full)
    for (ushort i=0;i<a.get_capacity();++i)
        if (a.is_valid_element(i)) a[i]=0.f;
}

// Keep identical cooperative layouts so each lane folds its own elements.
template<typename Acc>
inline void fold_tile(thread Acc& localT, thread Acc& sumT, thread Acc& compT) {
    #pragma clang loop unroll(full)
    for (ushort i=0;i<localT.get_capacity();++i) {
        if (!localT.is_valid_element(i)) continue;
        float v=localT[i], s=sumT[i];
        float t=precise::fma(1.f,v,s);
        float e=abs(s)>=abs(v) ? precise::fma(1.f,v,precise::fma(-1.f,t,s))
                               : precise::fma(1.f,s,precise::fma(-1.f,t,v));
        compT[i]=precise::fma(1.f,e,compT[i]);
        sumT[i]=t;
    }
}

template<typename Acc>
inline void finish_tile(thread Acc& cT, thread Acc& sumT, thread Acc& compT) {
    #pragma clang loop unroll(full)
    for (ushort i=0;i<cT.get_capacity();++i)
        if (cT.is_valid_element(i)) cT[i]=precise::fma(1.f,compT[i],sumT[i]);
}

template<typename Acc, typename Output>
inline void dense_store(thread Acc& cT, thread Output& mY, device float* y, device const float* bias,
                        constant DenseGemmParams& p, uint2 tgid) {
    // Tensor bounds end at outStride. A partial N tile can still overlap
    // the next projection in the same row, even with a dynamic slice.
    bool partialRightSlice=(tgid.x*32u+32u>p.N) && (p.first+p.N<p.outStride);
    if (p.hasBias || p.mode || partialRightSlice) {
        #pragma clang loop unroll(full)
        for (ushort i=0;i<cT.get_capacity();++i) {
            if (cT.is_valid_element(i)) {
                auto idx=cT.get_multidimensional_index(i);
                uint col=tgid.x*32+uint(idx[0]);
                uint row=tgid.y*64+uint(idx[1]);
                if (col>=p.N || row>=p.M) continue;
                float val=cT[i];
                if (p.hasBias) val+=bias[col];
                if (p.mode==3u) val=(val*.25f)*(1.f/(1.f+exp(-val*.25f)));
                if (p.mode==4u) val=2.f*(1.f/(1.f+exp(-val*.25f)));
                if (partialRightSlice) y[ulong(row)*p.outStride+p.first+col]=val;
                else cT[i]=val;
            }
        }
    }
    if (!partialRightSlice) cT.store(mY);
}

template<typename Left, typename Right, typename Output>
inline void dense_tile(Left mX, Right mW, Output mY, device float* y, device const float* bias,
                       constant DenseGemmParams& p, uint2 tgid) {
    constexpr auto desc=matmul2d_descriptor(64,32,int(dynamic_extent),false,true,false);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto cT=op.get_destination_cooperative_tensor<Left,Right,float>();
    op.run(mX,mW,cT);
    dense_store(cT,mY,y,bias,p,tgid);
}

template<typename T>
inline void dense_mpp(device T* w, device float* x, device float* y,
                      device const float* bias, constant DenseGemmParams& p, uint2 tgid) {
    // Tensor coordinates are (column,row). MPP requires mutable element
    // types for both inputs even though the operation only reads them.
    MatrixTensor<float> X(x,Dims(p.K,p.M)), Y(y,Dims(p.outStride,p.M));
    MatrixTensor<T> W(w,Dims(p.K,p.N));
    uint n0=tgid.x*32, m0=tgid.y*64;
    constexpr uint kahanBlock=128u;
    if (p.K>kahanBlock) {
        constexpr auto full=matmul2d_descriptor(64,32,kahanBlock,false,true,false);
        constexpr auto tail=matmul2d_descriptor(64,32,int(dynamic_extent),false,true,false);
        matmul2d<full,execution_simdgroups<4>> op;
        matmul2d<tail,execution_simdgroups<4>> partial;
        auto localT=op.get_destination_cooperative_tensor<MatrixTensor<float>,MatrixTensor<T>,float>();
        auto sumT=op.get_destination_cooperative_tensor<MatrixTensor<float>,MatrixTensor<T>,float>();
        auto compT=op.get_destination_cooperative_tensor<MatrixTensor<float>,MatrixTensor<T>,float>();
        clear_tile(sumT);
        clear_tile(compT);
        for (uint kBlk=0;kBlk<p.K;kBlk+=kahanBlock) {
            if (p.K-kBlk<kahanBlock) {
                // The remaining dynamic dimension ends exactly at p.K.
                auto mX=X.slice(kBlk,m0);
                auto mW=W.slice(kBlk,n0);
                partial.run(mX,mW,localT);
            } else if (m0+64<=p.M && n0+32<=p.N) {
                auto mX=X.slice<kahanBlock,64>(kBlk,m0);
                auto mW=W.template slice<kahanBlock,32>(kBlk,n0);
                op.run(mX,mW,localT);
            } else {
                auto mX=X.slice<kahanBlock,dynamic_extent>(kBlk,m0);
                auto mW=W.template slice<kahanBlock,dynamic_extent>(kBlk,n0);
                op.run(mX,mW,localT);
            }
            fold_tile(localT,sumT,compT);
        }
        finish_tile(localT,sumT,compT);
        auto mY=Y.slice(p.first+n0,m0);
        dense_store(localT,mY,y,bias,p,tgid);
    } else if (m0+64<=p.M && n0+32<=p.N) {
        // The static slice overload takes extents as template arguments.
        dense_tile(X.slice<dynamic_extent,64>(0,m0),W.template slice<dynamic_extent,32>(0,n0),
                   Y.slice<32,64>(p.first+n0,m0),y,bias,p,tgid);
    } else {
        dense_tile(X.slice(0,m0),W.slice(0,n0),Y.slice(p.first+n0,m0),y,bias,p,tgid);
    }
}

kernel void dense_gemm_mpp_fp32(device float* w, device float* x, device float* y,
                                device const float* bias, constant DenseGemmParams& p,
                                uint2 tgid [[threadgroup_position_in_grid]]) {
    dense_mpp(w,x,y,bias,p,tgid);
}

kernel void dense_gemm_mpp_bf16(device bfloat* w, device float* x, device float* y,
                                device const float* bias, constant DenseGemmParams& p,
                                uint2 tgid [[threadgroup_position_in_grid]]) {
    dense_mpp(w,x,y,bias,p,tgid);
}

template<uint C>
inline void dense_mpp_affine(device const uint* w, device float* x, device float* y,
                             device const float* bias, constant DenseGemmParams& p,
                             uint2 tgid, uint tid, threadgroup float* wTile) {
    MatrixTensor<float> X(x,Dims(p.K,p.M)), Y(y,Dims(p.outStride,p.M));
    uint n0=tgid.x*32, m0=tgid.y*64;
    auto mY=Y.slice(p.first+n0,m0);
    using TileDims = extents<int32_t,32,32>;
    using Tile = tensor<threadgroup float,TileDims,tensor_inline>;
    Tile mW(wTile,TileDims());
    constexpr auto desc=matmul2d_descriptor(64,32,32,false,true,false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto cT=op.get_destination_cooperative_tensor<MatrixTensor<float>,Tile,float>();
    auto sumT=op.get_destination_cooperative_tensor<MatrixTensor<float>,Tile,float>();
    auto compT=op.get_destination_cooperative_tensor<MatrixTensor<float>,Tile,float>();
    constexpr uint kahanBlock=128u;
    const bool compensate=p.K>kahanBlock;
    clear_tile(cT);
    if (compensate) {
        clear_tile(sumT);
        clear_tile(compT);
    }

    constexpr uint group=C==5 ? 128 : 64, words=C==10 ? 13 : 17;
    ulong strideWords=((ulong(p.K)+group-1)/group)*words;
    for (uint k0=0;k0<p.K;k0+=32) {
        // Each lane unpacks four weights from each of two rows. A tile
        // never crosses a quantization group or the K=64 padding boundary.
        uint grp=k0/group, subBase=(k0%group)/4;
        #pragma unroll
        for (uint j=tid;j<32*8;j+=128) {
            uint n=n0+j/8;
            float4 values=0;
            if (n<p.N) {
                device const uint* block=w+ulong(n)*strideWords+ulong(grp)*words;
                float2 sb=float2(as_type<half2>(block[0]));
                uint idx=subBase+j%8;
                if (C==11) {
                    values=float4(as_type<uchar4>(block[1+idx]));
                } else {
                    uint bits=((device const ushort*)(block+1))[idx];
                    uint4 q=(uint4(bits)>>uint4(0,4,8,12))&15u;
                    if (C==10) {
                        uint hi=((device const uchar*)(block+9))[idx];
                        q|=((uint4(hi)>>uint4(0,2,4,6))&3u)<<4;
                    }
                    values=float4(q);
                }
                values=fma(values,sb.x,sb.y);
            }
            ((threadgroup float4*)wTile)[j]=values;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mX=X.slice(k0,m0);
        op.run(mX,mW,cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (compensate && (((k0+32u)&(kahanBlock-1u))==0u || k0+32u>=p.K)) {
            fold_tile(cT,sumT,compT);
            clear_tile(cT);
        }
    }
    if (compensate) finish_tile(cT,sumT,compT);
    dense_store(cT,mY,y,bias,p,tgid);
}

#define MPP_AFFINE(NAME,C) \
kernel void NAME(device const uint* w, device float* x, device float* y, \
                 device const float* bias, constant DenseGemmParams& p, \
                 uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    alignas(16) threadgroup float wTile[32*32]; \
    dense_mpp_affine<C>(w,x,y,bias,p,g,tid,wTile); \
}
MPP_AFFINE(dense_gemm_mpp_q4_25,5)
MPP_AFFINE(dense_gemm_mpp_q6_5,10)
MPP_AFFINE(dense_gemm_mpp_q8_5,11)
#undef MPP_AFFINE
