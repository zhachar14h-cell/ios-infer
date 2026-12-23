#include <metal_stdlib>
using namespace metal;

// Spatial coordinates of one patch in a sequence of raster-ordered 2x2 blocks.
inline uint2 q4v_rc(uint i, uint w) {
    uint block=i/4, pitch=w/2;
    return uint2(2*(block/pitch)+(i/2)%2, 2*(block%pitch)+i%2);
}

inline float q4v_bf16(device const ushort* p, uint i) {
    return as_type<float>(uint(p[i])<<16);
}

inline float4 q4v_weight(device const uint* row, uint k, uint codec) {
    if (codec==9) return ((device const float4*)row)[k];
    if (codec==8) return as_type<float4>(uint4(((device const ushort4*)row)[k])<<16);
    // Each group holds two half parameters and 32 little-endian sets of four nibbles.
    device const uint* group=row+(k/32)*17;
    float2 affine=float2(as_type<half2>(group[0]));
    uint bits=((device const ushort*)(group+1))[k%32];
    float4 codes=float4((uint4(bits)>>uint4(0,4,8,12))&15u);
    return affine.x*codes+affine.y;
}

// Evaluate erf directly around zero to avoid cancellation. For |x| >= 1
// approximate the scaled complementary error function in t=1/(1+|x|/2).
inline float q4v_erf(float x) {
    float a=abs(x);
    if (a>=12.f) return copysign(1.f,x);
    float z=x*x;
    if (a<1.f) {
        float p=1.48071928e-8f;
        p=p*z-1.63658447e-7f;
        p=p*z+1.64621144e-6f;
        p=p*z-1.49256504e-5f;
        p=p*z+0.00012055333f;
        p=p*z-0.00085483270f;
        p=p*z+0.00522397763f;
        p=p*z-0.02686617065f;
        p=p*z+0.11283791671f;
        p=p*z-0.37612638903f;
        return x*(p*z+1.1283791671f);
    }
    float t=1.f/(1.f+0.5f*a);
    float p=0.17087277f;
    p=t*p-0.82215223f;
    p=t*p+1.48851587f;
    p=t*p-1.13520398f;
    p=t*p+0.27886807f;
    p=t*p-0.18628806f;
    p=t*p+0.09678418f;
    p=t*p+0.37409196f;
    p=t*p+1.00002368f;
    return copysign(1.f-t*exp(t*p-1.26551223f-z),x);
}

struct Q4VLinear { uint cols, rows, batch, codec, mode; };

// A threadgroup computes 32 tokens x 32 output channels. Each 16-column
// slice is decoded once, including the partial final group of a Q4_25 row.
kernel void q4v_linear(device const uint* weights [[buffer(0)]],
                       device const ushort* bias [[buffer(1)]],
                       device const float4* x [[buffer(2)]],
                       device float* y [[buffer(3)]],
                       constant Q4VLinear& p [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 inputs[128], matrix[128];
    threadgroup float result[32*32];
    uint out=group.x*32, token=group.y*32;
    uint row=out+tid/4, b=token+tid/4;
    uint rowWords=p.codec==5 ? ((p.cols+127)/128)*17 : p.codec==8 ? p.cols/2 : p.cols;
    uint n=p.cols/4;
    simdgroup_float8x8 acc[2][2];
    for (uint i=0;i<2;++i)
        for (uint j=0;j<2;++j) acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint base=0;base<n;base+=4) {
        uint k=base+tid%4;
        inputs[tid]=(b<p.batch && k<n) ? x[b*n+k] : float4(0);
        matrix[tid]=(row<p.rows && k<n) ? q4v_weight(weights+row*rowWords,k,p.codec) : float4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c=0;c<16;c+=8) {
            simdgroup_float8x8 a[2], w[2];
            for (uint i=0;i<2;++i) {
                simdgroup_load(a[i],(threadgroup float*)inputs,16,ulong2(c,16*(sg/2)+8*i));
                simdgroup_load(w[i],(threadgroup float*)matrix,16,ulong2(c,16*(sg%2)+8*i),true);
            }
            for (uint i=0;i<2;++i)
                for (uint j=0;j<2;++j) simdgroup_multiply_accumulate(acc[i][j],a[i],w[j],acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i=0;i<2;++i)
        for (uint j=0;j<2;++j)
            simdgroup_store(acc[i][j],result,32,ulong2(16*(sg%2)+8*j,16*(sg/2)+8*i));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<1024;i+=128) {
        uint r=out+i%32, t=token+i/32;
        if (t>=p.batch || r>=p.rows) continue;
        uint dst=t*p.rows+r;
        float z=result[i]+q4v_bf16(bias,r);
        if (p.mode==1) z+=y[dst];
        // Fast tanh can overflow on large positive MLP activations.
        if (p.mode==2) z=0.5f*z*(1.f+precise::tanh(clamp(0.7978845608028654f*(z+0.044715f*z*z*z),-20.f,20.f)));
        if (p.mode==3) z=0.5f*z*(1.f+q4v_erf(z*0.7071067811865475f));
        y[dst]=z;
    }
}

struct Q4VGrid { uint h, w, width, side; };
kernel void q4v_position(device float* x [[buffer(0)]],
                         device const ushort* pos [[buffer(1)]],
                         constant Q4VGrid& p [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    uint2 rc=q4v_rc(i/p.width,p.w);
    float2 src=float2(rc)*float(p.side-1)/float2(max(p.h-1,1u),max(p.w-1,1u));
    uint2 base=uint2(src);
    float2 f=src-float2(base);
    float v=0.f;
    for (uint r=0;r<2;++r) for (uint c=0;c<2;++c) {
        uint2 ij=min(base+uint2(r,c),uint2(p.side-1));
        float w=(r ? f.x : 1.f-f.x)*(c ? f.y : 1.f-f.y);
        v+=w*q4v_bf16(pos,(ij.x*p.side+ij.y)*p.width+i%p.width);
    }
    x[i]+=v;
}

kernel void q4v_norm(device const float* x [[buffer(0)]],
                     device const ushort* weight [[buffer(1)]],
                     device const ushort* bias [[buffer(2)]],
                     device float* out [[buffer(3)]],
                     constant uint& width [[buffer(4)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint offset=row*width;
    float sum=0.f;
    for (uint j=lane;j<width;j+=32) sum+=x[offset+j];
    float mean=simd_sum(sum)/float(width);
    float var=0.f;
    for (uint j=lane;j<width;j+=32) {
        float z=x[offset+j]-mean;
        var+=z*z;
    }
    float scale=rsqrt(simd_sum(var)/float(width)+1e-6f);
    for (uint j=lane;j<width;j+=32)
        out[offset+j]=(x[offset+j]-mean)*scale*q4v_bf16(weight,j)+q4v_bf16(bias,j);
}

// K is the first half of interleaved KV rows. Q rows are contiguous.
struct Q4VRope { uint w, width, dim, stride, start; };
kernel void q4v_rope(device float* x [[buffer(0)]],
                     constant Q4VRope& p [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    uint row=i/(p.width/2), head=(i%(p.width/2))/(p.dim/2);
    uint j=i%(p.dim/2), quarter=p.dim/4;
    uint2 rc=q4v_rc(p.start+row,p.w);
    float phase=float(rc[j/quarter])*precise::pow(10000.f,-4.f*float(j%quarter)/float(p.dim));
    float c=cos(phase), s=sin(phase);
    uint k=row*p.stride+head*p.dim+j;
    float u=x[k], v=x[k+p.dim/2];
    x[k]=u*c-v*s;
    x[k+p.dim/2]=v*c+u*s;
}

struct Q4VAttention { uint count, width, dim; };
// One simdgroup owns one query/head and streams a single frame's KV rows.
// The running maximum, denominator and weighted sum stay in registers.
kernel void q4v_attention(device const float4* q [[buffer(0)]],
                          device const float4* kv [[buffer(1)]],
                          device float4* out [[buffer(2)]],
                          constant Q4VAttention& p [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint width=p.width/4, dim=p.dim/4;
    uint j=group.x*dim+lane, i=group.y*width+j;
    float4 query=lane<dim ? q[i] : float4(0);
    float4 acc=0.f;
    float peak=-FLT_MAX, mass=0.f, scale=rsqrt(float(p.dim));
    for (uint k=0;k<p.count;++k) {
        uint offset=k*2*width+j;
        float4 key=lane<dim ? kv[offset] : float4(0);
        float4 value=lane<dim ? kv[offset+width] : float4(0);
        float score=simd_sum(dot(query,key))*scale;
        float next=max(peak,score);
        float prior=exp(peak-next), prob=exp(score-next);
        acc=prior*acc+prob*value;
        mass=prior*mass+prob;
        peak=next;
    }
    if (lane<dim) out[i]=acc/mass;
}
