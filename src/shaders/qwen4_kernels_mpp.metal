#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Optional Metal 4 library. Keep the buffer order and parameter layout in
// sync with the scalar and simdgroup kernels in qwen4_kernels.metal.
struct DenseGemmParams { uint M, N, K, hasBias; };
using Dims = dextents<int32_t,2>;
template<typename T> using MatrixTensor = tensor<device T,Dims,tensor_inline>;

template<typename Acc, typename Output>
inline void dense_store(thread Acc& cT, thread Output& mY, device const float* bias,
                        constant DenseGemmParams& p, uint2 tgid) {
    if (p.hasBias) {
        #pragma clang loop unroll(full)
        for (ushort i=0;i<cT.get_capacity();++i) {
            if (cT.is_valid_element(i)) {
                auto idx=cT.get_multidimensional_index(i);
                uint col=tgid.x*32+uint(idx[0]);
                if (col<p.N) cT[i]+=bias[col];
            }
        }
    }
    cT.store(mY);
}

template<typename Left, typename Right, typename Output>
inline void dense_tile(Left mX, Right mW, Output mY, device const float* bias,
                       constant DenseGemmParams& p, uint2 tgid) {
    constexpr auto desc=matmul2d_descriptor(64,32,int(dynamic_extent),false,true,false);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto cT=op.get_destination_cooperative_tensor<Left,Right,float>();
    op.run(mX,mW,cT);
    dense_store(cT,mY,bias,p,tgid);
}

template<typename T>
inline void dense_mpp(device T* w, device float* x, device float* y,
                      device const float* bias, constant DenseGemmParams& p, uint2 tgid) {
    // Tensor coordinates are (column,row). MPP requires mutable element
    // types for both inputs even though the operation only reads them.
    MatrixTensor<float> X(x,Dims(p.K,p.M)), Y(y,Dims(p.N,p.M));
    MatrixTensor<T> W(w,Dims(p.K,p.N));
    uint n0=tgid.x*32, m0=tgid.y*64;
    if (m0+64<=p.M && n0+32<=p.N) {
        // The static slice overload takes extents as template arguments.
        dense_tile(X.slice<dynamic_extent,64>(0,m0),W.template slice<dynamic_extent,32>(0,n0),
                   Y.slice<32,64>(n0,m0),bias,p,tgid);
    } else {
        dense_tile(X.slice(0,m0),W.slice(0,n0),Y.slice(n0,m0),bias,p,tgid);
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

kernel void dense_gemm_mpp_q4_25(device const uint* w, device float* x, device float* y,
                                 device const float* bias, constant DenseGemmParams& p,
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    MatrixTensor<float> X(x,Dims(p.K,p.M)), Y(y,Dims(p.N,p.M));
    uint n0=tgid.x*32, m0=tgid.y*64;
    auto mY=Y.slice(n0,m0);
    alignas(16) threadgroup float wTile[32*32];
    using TileDims = extents<int32_t,32,32>;
    using Tile = tensor<threadgroup float,TileDims,tensor_inline>;
    Tile mW(wTile,TileDims());
    constexpr auto desc=matmul2d_descriptor(64,32,32,false,true,false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto cT=op.get_destination_cooperative_tensor<MatrixTensor<float>,Tile,float>();
    #pragma clang loop unroll(full)
    for (ushort i=0;i<cT.get_capacity();++i)
        if (cT.is_valid_element(i)) cT[i]=0.f;

    ulong strideWords=((ulong(p.K)+127)/128)*17;
    for (uint k0=0;k0<p.K;k0+=32) {
        // Each lane unpacks four weights from each of two rows. A tile
        // never crosses a 128-value block or the K=64 padding boundary.
        uint grp=k0>>7, subBase=(k0>>2)&31u;
        #pragma unroll
        for (uint j=tid;j<32*8;j+=128) {
            uint n=n0+j/8;
            float4 values=0;
            if (n<p.N) {
                device const uint* block=w+ulong(n)*strideWords+ulong(grp)*17;
                float2 sb=float2(as_type<half2>(block[0]));
                uint bits=((device const ushort*)(block+1))[subBase+j%8];
                values=fma(float4(bits&15u,(bits>>4)&15u,(bits>>8)&15u,(bits>>12)&15u),sb.x,sb.y);
            }
            ((threadgroup float4*)wTile)[j]=values;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mX=X.slice(k0,m0);
        op.run(mX,mW,cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    dense_store(cT,mY,bias,p,tgid);
}
