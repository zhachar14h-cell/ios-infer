#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// One simdgroup reduction per chunk, modulo 2^32. A failed producer signals
// its event with valid=0 so the command can drain without accessing stale data.
kernel void q4_checksum(device const uint* words [[buffer(0)]],
                        device atomic_uint* sum [[buffer(1)]],
                        constant uint& count [[buffer(2)]],
                        device const uint* valid [[buffer(3)]],
                        uint i [[thread_position_in_grid]],
                        uint step [[threads_per_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    if (!valid[0]) return;
    uint part = 0;
    for (uint j = i; j < count; j += step) part += words[j];
    uint total = simd_sum(part);
    if (lane == 0) atomic_fetch_add_explicit(sum, total, memory_order_relaxed);
}

kernel void q4_wakeup(device uint* probe [[buffer(0)]]) {
    probe[0] = 0x514d4f45u;
}

// Exercise a device load so the compiler cannot fold the widening check.
kernel void q4_widen(device const ushort4* input, device float4* output,
                     uint i [[thread_position_in_grid]]) {
    output[i]=float4(as_type<half4>(input[i]));
}

// All activations and reductions are FP32. Codec numbers are Q4MOE v1.
inline float sigmoid(float x) { return 1.f / (1.f + exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }
inline float scalar(device const uint* p, uint i, uint codec) {
    return codec == 9 ? as_type<float>(p[i]) :
        as_type<float>(uint(((device const ushort*)p)[i]) << 16);
}
inline uint row_words(uint c, uint n) {
    if (c == 3) return n / 64 * 5;
    if (c == 4) return n / 64 * 7;
    if (c == 5) return ((n+127)/128) * 17;
    return c == 8 ? n/2 : n;
}

// One pointer tuple per distinct expert, including a possible shared branch.
// Metal 3 argument buffer, populated from MTLBuffer.gpuAddress on the host.
struct Expert {
    device const uint *gate, *up, *down, *valid;
    uint id, pad;
};
struct Mat {
    uint width, rows, outStride, first, batch, mode;
};

// A single simdgroup compacts a full pinned table without a CPU readback.
// Each assignment holds a table index, token mask and sixteen 4-bit ranks.
// ID E always owns rank 8. Two uint4s prefix the list with indirect grids.
struct GpuRouteStats {
    atomic_float entropySum, top1Sum;
    atomic_uint routes;
    uint pinnedRecords;
    atomic_uint frequencies[41][256];
};
struct MapParams { uint batch, experts, count, compact, gateGroups, downGroups, pinned; };
kernel void moe_map(device const Expert* table, device const uint* ids,
                    device uint4* out, device GpuRouteStats& stats, constant MapParams& p,
                    uint lane [[thread_index_in_simdgroup]]) {
    uint active=0;
    for (uint base=0; base<p.count; base+=32) {
        uint i=base+lane, used=0;
        uint2 ranks=0;
        if (i<p.count) {
            uint e=table[i].id;
            for (uint t=0;t<p.batch;++t) {
                uint s=e==p.experts ? 8 : 9;
                for (uint k=0;k<8;++k) if (ids[t*8+k]==e) s=k;
                ranks[t/8]|=s<<(4*(t%8));
                used|=uint(s!=9)<<t;
            }
        }
        uint dst=i;
        if (p.compact) {
            uint live=uint(used!=0);
            dst=active+simd_prefix_exclusive_sum(live);
            active+=simd_sum(live);
        }
        if (i<p.count && (!p.compact || used)) out[2+dst]=uint4(i,used,ranks);
    }
    if (p.compact && !lane) {
        out[0]=uint4(p.gateGroups,active,1,0);
        out[1]=uint4(p.downGroups,active,1,0);
        // One simdgroup per table. Do not count the always-on shared expert.
        if (p.pinned) stats.pinnedRecords+=active-uint(p.count>p.experts);
    }
}

inline uint rank_at(uint2 ranks, uint t) {
    return (ranks[t/8]>>(4*(t%8))) & 15u;
}

struct BucketMapParams {
    uint batch, experts, count, cap1;
    uint gateGroups1, downGroups1;
    uint gateGroups2, downGroups2;
    uint pinned, pad0, pad1, pad2;
};
kernel void moe_map_bucketed(device const Expert* table, device const uint* ids,
                             device uint4* out, device GpuRouteStats& stats,
                             constant BucketMapParams& p,
                             uint lane [[thread_index_in_simdgroup]]) {
    uint active1 = 0, active2 = 0, totalExperts = 0;
    for (uint base = 0; base < p.count; base += 32u) {
        uint i = base + lane, used = 0;
        uint2 ranks = 0;
        if (i < p.count) {
            uint e = table[i].id;
            for (uint t = 0; t < p.batch; ++t) {
                uint s = e == p.experts ? 8u : 9u;
                for (uint k = 0; k < 8u; ++k) if (ids[t * 8u + k] == e) s = k;
                ranks[t >> 3] |= s << (4u * (t & 7u));
                used |= uint(s != 9u) << t;
            }
        }
        uint cnt = popcount(used);
        uint rem = cnt & 3u;
        uint n1 = uint(rem == 1u);
        uint n2 = (cnt >> 2) + uint(rem >= 2u);
        uint dst1 = active1 + simd_prefix_exclusive_sum(n1);
        uint dst2 = active2 + simd_prefix_exclusive_sum(n2);
        active1 += simd_sum(n1);
        active2 += simd_sum(n2);
        totalExperts += simd_sum(uint(cnt != 0u));
        if (cnt) {
            uint m = used;
            uint slot2 = 0;
            while (cnt >= 2u) {
                uint take = min(cnt, 4u);
                uint pairs = 0;
                for (uint k = 0; k < take; ++k) {
                    uint t = ctz(m);
                    m &= m - 1u;
                    pairs |= ((rank_at(ranks, t) << 4) | t) << (8u * k);
                }
                out[4u + p.cap1 + dst2 + slot2] = uint4(i, take, pairs, 0u);
                ++slot2;
                cnt -= take;
            }
            if (cnt == 1u) {
                uint t = ctz(m);
                out[4u + dst1] = uint4(i, t, rank_at(ranks, t), 0u);
            }
        }
    }
    if (!lane) {
        out[0] = uint4(p.gateGroups1, active1, 1u, 0u);
        out[1] = uint4(p.downGroups1, active1, 1u, 0u);
        out[2] = uint4(p.gateGroups2, active2, 1u, 0u);
        out[3] = uint4(p.downGroups2, active2, 1u, 0u);
        if (p.pinned) stats.pinnedRecords += totalExperts - uint(p.count > p.experts);
    }
}

struct ProbeResult {
    uint coldCount;
    uint hotCount;
    uint uniqueCount;
    uint pad;
    uint coldIds[128];
    uint hotIds[128];
};
struct ProbeMapParams {
    uint batch, experts, includeShared, gateGroups, downGroups, pinned, pad0, pad1;
};
kernel void moe_probe_hot(device const Expert* table, device const uint* ids,
                          device uint4* out, device ProbeResult* probe,
                          device GpuRouteStats& stats, constant ProbeMapParams& p,
                          uint lane [[thread_index_in_simdgroup]]) {
    uint activeHot = 0, hotRouted = 0, coldRouted = 0;
    uint count = p.experts + uint(p.includeShared != 0u);
    for (uint base = 0; base < count; base += 32u) {
        uint i = base + lane, used = 0;
        uint2 ranks = 0;
        bool isRouted = i < p.experts;
        bool isShared = i == p.experts && p.includeShared != 0u;
        bool hasWeight = i < count && (table[i].gate != nullptr);
        if (isRouted) {
            for (uint t = 0; t < p.batch; ++t) {
                uint s = 9u;
                for (uint k = 0; k < 8u; ++k) if (ids[t * 8u + k] == i) s = k;
                ranks[t >> 3] |= s << (4u * (t & 7u));
                used |= uint(s != 9u) << t;
            }
        } else if (isShared && hasWeight) {
            for (uint t = 0; t < p.batch; ++t) {
                ranks[t >> 3] |= 8u << (4u * (t & 7u));
                used |= 1u << t;
            }
        }
        uint liveHot = uint(used != 0u && hasWeight);
        uint liveHotRouted = uint(isRouted && used != 0u && hasWeight);
        uint liveCold = uint(isRouted && used != 0u && !hasWeight);
        uint dstMap = activeHot + simd_prefix_exclusive_sum(liveHot);
        uint dstHot = hotRouted + simd_prefix_exclusive_sum(liveHotRouted);
        uint dstCold = coldRouted + simd_prefix_exclusive_sum(liveCold);
        activeHot += simd_sum(liveHot);
        hotRouted += simd_sum(liveHotRouted);
        coldRouted += simd_sum(liveCold);
        if (liveHot) out[2u + dstMap] = uint4(i, used, ranks);
        if (liveHotRouted) probe->hotIds[dstHot] = i;
        if (liveCold) probe->coldIds[dstCold] = i;
    }
    if (!lane) {
        out[0] = uint4(p.gateGroups, activeHot, 1u, 0u);
        out[1] = uint4(p.downGroups, activeHot, 1u, 0u);
        probe->coldCount = coldRouted;
        probe->hotCount = hotRouted;
        probe->uniqueCount = hotRouted + coldRouted;
        probe->pad = 0u;
        if (p.pinned) stats.pinnedRecords += hotRouted;
    }
}

struct ProbeBucketParams {
    uint batch, experts, includeShared, cap1;
    uint gateGroups1, downGroups1;
    uint gateGroups2, downGroups2;
    uint pinned, pad0, pad1, pad2;
};
kernel void moe_probe_hot_bucketed(device const Expert* table, device const uint* ids,
                                   device uint4* out, device ProbeResult* probe,
                                   device GpuRouteStats& stats,
                                   constant ProbeBucketParams& p,
                                   uint lane [[thread_index_in_simdgroup]]) {
    uint active1 = 0, active2 = 0, hotRouted = 0, coldRouted = 0;
    uint count = p.experts + uint(p.includeShared != 0u);
    for (uint base = 0; base < count; base += 32u) {
        uint i = base + lane, used = 0;
        uint2 ranks = 0;
        bool isRouted = i < p.experts;
        bool isShared = i == p.experts && p.includeShared != 0u;
        bool hasWeight = i < count && (table[i].gate != nullptr);
        if (isRouted) {
            for (uint t = 0; t < p.batch; ++t) {
                uint s = 9u;
                for (uint k = 0; k < 8u; ++k) if (ids[t * 8u + k] == i) s = k;
                ranks[t >> 3] |= s << (4u * (t & 7u));
                used |= uint(s != 9u) << t;
            }
        } else if (isShared && hasWeight) {
            for (uint t = 0; t < p.batch; ++t) {
                ranks[t >> 3] |= 8u << (4u * (t & 7u));
                used |= 1u << t;
            }
        }
        uint cnt = hasWeight ? popcount(used) : 0u;
        uint rem = cnt & 3u;
        uint n1 = uint(rem == 1u);
        uint n2 = (cnt >> 2) + uint(rem >= 2u);
        uint liveHotRouted = uint(isRouted && used != 0u && hasWeight);
        uint liveCold = uint(isRouted && used != 0u && !hasWeight);
        uint dst1 = active1 + simd_prefix_exclusive_sum(n1);
        uint dst2 = active2 + simd_prefix_exclusive_sum(n2);
        uint dstHot = hotRouted + simd_prefix_exclusive_sum(liveHotRouted);
        uint dstCold = coldRouted + simd_prefix_exclusive_sum(liveCold);
        active1 += simd_sum(n1);
        active2 += simd_sum(n2);
        hotRouted += simd_sum(liveHotRouted);
        coldRouted += simd_sum(liveCold);
        if (liveHotRouted) probe->hotIds[dstHot] = i;
        if (liveCold) probe->coldIds[dstCold] = i;
        if (cnt) {
            uint m = used;
            uint slot2 = 0;
            while (cnt >= 2u) {
                uint take = min(cnt, 4u);
                uint pairs = 0;
                for (uint k = 0; k < take; ++k) {
                    uint t = ctz(m);
                    m &= m - 1u;
                    pairs |= ((rank_at(ranks, t) << 4) | t) << (8u * k);
                }
                out[4u + p.cap1 + dst2 + slot2] = uint4(i, take, pairs, 0u);
                ++slot2;
                cnt -= take;
            }
            if (cnt == 1u) {
                uint t = ctz(m);
                out[4u + dst1] = uint4(i, t, rank_at(ranks, t), 0u);
            }
        }
    }
    if (!lane) {
        out[0] = uint4(p.gateGroups1, active1, 1u, 0u);
        out[1] = uint4(p.downGroups1, active1, 1u, 0u);
        out[2] = uint4(p.gateGroups2, active2, 1u, 0u);
        out[3] = uint4(p.downGroups2, active2, 1u, 0u);
        probe->coldCount = coldRouted;
        probe->hotCount = hotRouted;
        probe->uniqueCount = hotRouted + coldRouted;
        probe->pad = 0u;
        if (p.pinned) stats.pinnedRecords += hotRouted;
    }
}

// One lane consumes one float4. Four Q2/Q3 lanes (two Q4 lanes) read the
// same low word. No cross-lane dependency between the loads and unpacking.
struct Packed {
    uint header, bits, high;
};
template<uint C>
inline Packed read_word(device const uint* row, uint col) {
    constexpr uint step = C == 3 ? 5 : C == 4 ? 7 : 17;
    uint j = col & (C == 5 ? 31 : 15);
    row += (col >> (C == 5 ? 5 : 4))*step;
    // Address the byte/halfword within that word directly. This folds
    // the lane-dependent low-bit shifts into the load.
    uint bits = C == 5 ? ((device const ushort*)(row+1))[j]
                       : ((device const uchar*)(row+1))[j];
    return {row[0], bits, C == 4 ? row[5+(j >> 3)] : 0};
}

// All masked fields fit in the ten-bit FP16 significand. Interpreting
// their bits as a half gives code * 2^-24 exactly on Apple GPU. Widen
// immediately. The inverse factor is folded into the input scaling below.
template<uint C>
inline float4 unpack(Packed w, uint lane) {
    uint bits = w.bits;
    if (C == 5) {
        // Bring the upper byte into range but keep both nibbles in
        // place within each byte. The odd components remain 16x larger.
        uint4 q = uint4(bits) & uint4(0xFu,0xF0u,0xF00u,0xF000u);
        return float4(as_type<half4>(ushort4(q >> uint4(0,0,8,8))));
    }
    uint4 q = uint4(bits) & uint4(3u,12u,48u,192u);
    if (C == 4) {
        uint hi = w.high >> ((lane & 7)*4);
        uint4 high = uint4(hi << 2, hi << 1, hi, hi >> 1) & 4u;
        q |= high << uint4(0u,2u,4u,6u);
    }
    return float4(as_type<half4>(ushort4(q)));
}

// R weight rows per simdgroup (R/2 gate + up pairs for SwiGLU).
// B=1..4 have exact register specializations. Larger batches share 128
// activations per token, with partial tiles zero-filled by the loader.
template<uint C, uint N, uint Mode, uint R>
inline void multiply(device const uint* weights, device const float4* x, device float* y,
                     Mat p, device const Expert* table, device const uint4* slots,
                     threadgroup float4* tile, uint2 group, uint tid, uint threads) {
    constexpr uint tileVec = 32;
    uint lane = tid % 32;
    constexpr bool Routed = Mode!=0, gu = Mode==1, down = Mode==2;
    uint row = ((group.x*threads+tid)/32)*(gu ? R/2 : R);
    uint stride = row_words(C,p.width), nvec = p.width/4;
    uint mask = (1u << p.batch)-1;
    uint2 ranks=0;
    device const uint *a = weights, *b = weights;
    if (Routed) {
        uint4 assignment=slots[group.y];
        mask = assignment.y;
        ranks = assignment.zw;
        if (!mask) return;
        device const Expert &e = table[assignment.x];
        if (e.valid && !*e.valid) return;
        a = gu ? e.gate : e.down;
        b = gu ? e.up : e.down;
    }
    device const uint* rows[R];
    #pragma unroll
    for (uint r=0; r<R; ++r) {
        uint i = row+(gu ? r/2 : r);
        rows[r] = (r%2 ? b : a)+ulong(min(i,p.rows-1))*stride;
    }
    // simd_sum needs at least two components for vector inputs.
    vec<float,R==1 ? 2 : R> acc[N];
    uint src[N];
    #pragma unroll
    for (uint t=0; t<N; ++t) {
        acc[t] = 0;
        if (N<=4 && (!Routed || (mask & (1u<<t))))
            src[t] = (down ? 9*t+rank_at(ranks,t) : t)*nvec;
    }

    // Register lanes stop at col >= nvec (including the half-group Mini
    // Q4 row). Tiled loops keep all lanes at both barriers and zero tails.
    uint limit = N<=4 ? nvec : (nvec+31)&~31u;
    #pragma unroll 2
    for (uint col=lane; col<limit; col+=tileVec) {
        Packed packed[R];
        float4 q[R];
        float2 sb[R];
        // Issue independent loads for every row before consuming any.
        #pragma unroll
        for (uint r=0; r<R; ++r) {
            if (C<8) packed[r] = (N<=4 || col<nvec) ? read_word<C>(rows[r],col) : Packed{};
            else if (N>4 && col>=nvec) q[r]=0;
            else if (C==9) q[r]=((device const float4*)rows[r])[col];
            else q[r]=as_type<float4>(uint4(((device const ushort4*)rows[r])[col]) << 16);
        }
        float4 z[N];
        if (N<=4) {
            #pragma unroll
            for (uint t=0; t<N; ++t)
                if (!Routed || (mask & (1u<<t))) z[t] = x[src[t]+col];
        } else {
            for (uint j=tid; j<p.batch*tileVec; j+=threads) {
                uint t=j/tileVec;
                float4 v=0;
                if (col<nvec && (!Routed || (mask & (1u<<t)))) {
                    uint index = down ? 9*t+rank_at(ranks,t) : t;
                    v=x[index*nvec+col];
                }
                tile[j]=v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (C<8) {
            #pragma unroll
            for (uint r=0; r<R; ++r) {
                sb[r]=float2(as_type<half2>(packed[r].header));
                q[r]=unpack<C>(packed[r],lane);
            }
        }
        #pragma unroll
        for (uint t=0; t<N; ++t) {
            // Every lane of this threadgroup has the same expert mask.
            if ((N>4 && t>=p.batch) || (Routed && !(mask & (1u<<t)))) continue;
            float4 v = N<=4 ? z[t] : tile[t*tileVec+lane];
            // One bias sum and one power-of-two correction per input,
            // shared across R rows. Keep identical rounding for every N.
            // dot fixes a common reduction order for conditional register
            // and tiled paths under Metal fast math.
            float sx = Routed ? dot(v,float4(1.f)) : (v.x+v.y)+(v.z+v.w);
            if (C==3 || C==4) v*=float4(0x1p24f,0x1p22f,0x1p20f,0x1p18f);
            if (C==5) v*=float4(0x1p24f,0x1p20f,0x1p24f,0x1p20f);
            #pragma unroll
            for (uint r=0; r<R; ++r) {
                float sum=dot(q[r],v);
                if (C==5) acc[t][r]+=fma(sb[r].y,sx,sb[r].x*sum);
                else if (C<8) acc[t][r]=fma(sb[r].y,sx,fma(sb[r].x,sum,acc[t][r]));
                else acc[t][r]+=sum;
            }
        }
        if (N>4) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint t=0; t<N; ++t) {
        if ((N>4 && t>=p.batch) || (Routed && !(mask & (1u<<t)))) continue;
        auto sum=simd_sum(acc[t]);
        if (lane || row>=p.rows) continue;
        uint dst=(Routed ? 9*t+rank_at(ranks,t) : t)*p.outStride+p.first+row;
        if (gu) {
            for (uint r=0; r<R/2; ++r)
                if (row+r<p.rows) y[dst+r]=silu(sum[2*r])*sum[2*r+1];
        } else {
            for (uint r=0; r<R; ++r) if (row+r<p.rows) {
                float val=sum[r];
                if (!Routed && p.mode==3) val=silu(val*.25f);
                if (!Routed && p.mode==4) val=2.f*sigmoid(val*.25f);
                y[dst+r]=val;
            }
        }
    }
}

#define MAT_ARGS device const uint* w, device const float4* x, device float* y, \
                 device const Expert* e, device const uint4* slots, constant Mat& p, \
                 uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint2 threads [[threads_per_threadgroup]]
#define REG(NAME,C,N,E,R) \
kernel void NAME##_##C##_##N##_##R(MAT_ARGS) { \
    multiply<C,N,E,R>(w,x,y,p,e,slots,nullptr,g,tid,threads.x); \
}
#define TILE(NAME,C,N,E) \
kernel void NAME##_##C##_##N##_2(MAT_ARGS, threadgroup float4* tile [[threadgroup(0)]]) { \
    multiply<C,N,E,2>(w,x,y,p,e,slots,tile,g,tid,threads.x); \
}
#define SMALL(NAME,C,E,R) REG(NAME,C,1,E,R) REG(NAME,C,2,E,R) REG(NAME,C,3,E,R)
#define LARGE(NAME,C,E) REG(NAME,C,4,E,2) TILE(NAME,C,8,E) TILE(NAME,C,16,E)
#define CODEC(C) SMALL(mat,C,0,2) SMALL(mat,C,0,4) LARGE(mat,C,0) \
                 SMALL(gate,C,1,4) LARGE(gate,C,1) \
                 SMALL(down,C,2,2) SMALL(down,C,2,4) LARGE(down,C,2)
CODEC(3)
CODEC(4)
CODEC(5)
CODEC(8)
CODEC(9)
#undef CODEC
#undef SMALL
#undef LARGE
#undef TILE
#undef REG
#undef MAT_ARGS

template<uint C, uint Mode, uint R, uint K>
inline void multiply_compact_k(device const float4* x, device float* y,
                               Mat p, device const Expert& e, uint pairs,
                               uint row, uint lane) {
    constexpr bool gu = Mode == 1, down = Mode == 2;
    uint stride = row_words(C, p.width), nvec = p.width >> 2;
    device const uint *a = gu ? e.gate : e.down, *b = gu ? e.up : e.down;
    device const uint* rows[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        uint i = row + (gu ? r / 2 : r);
        rows[r] = (r % 2 ? b : a) + ulong(min(i, p.rows - 1)) * stride;
    }
    vec<float, R> acc[K];
    uint tok[K], rnk[K], src[K];
    #pragma unroll
    for (uint k = 0; k < K; ++k) {
        acc[k] = 0;
        uint pair = (pairs >> (8u * k)) & 0xffu;
        tok[k] = pair & 15u;
        rnk[k] = pair >> 4;
        src[k] = (down ? 9u * tok[k] + rnk[k] : tok[k]) * nvec;
    }
    #pragma unroll 2
    for (uint col = lane; col < nvec; col += 32u) {
        Packed packed[R];
        float4 q[R];
        float2 sb[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            if (C < 8) packed[r] = read_word<C>(rows[r], col);
            else if (C == 9) q[r] = ((device const float4*)rows[r])[col];
            else q[r] = as_type<float4>(uint4(((device const ushort4*)rows[r])[col]) << 16);
        }
        float4 z[K];
        #pragma unroll
        for (uint k = 0; k < K; ++k) z[k] = x[src[k] + col];
        if (C < 8) {
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                sb[r] = float2(as_type<half2>(packed[r].header));
                q[r] = unpack<C>(packed[r], lane);
            }
        }
        #pragma unroll
        for (uint k = 0; k < K; ++k) {
            float4 v = z[k];
            float sx = dot(v, float4(1.f));
            if (C == 3 || C == 4) v *= float4(0x1p24f, 0x1p22f, 0x1p20f, 0x1p18f);
            if (C == 5) v *= float4(0x1p24f, 0x1p20f, 0x1p24f, 0x1p20f);
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                float sum = dot(q[r], v);
                if (C == 5) acc[k][r] += fma(sb[r].y, sx, sb[r].x * sum);
                else if (C < 8) acc[k][r] = fma(sb[r].y, sx, fma(sb[r].x, sum, acc[k][r]));
                else acc[k][r] += sum;
            }
        }
    }
    #pragma unroll
    for (uint k = 0; k < K; ++k) {
        auto sum = simd_sum(acc[k]);
        if (lane || row >= p.rows) continue;
        uint dst = (9u * tok[k] + rnk[k]) * p.outStride + p.first + row;
        if (gu) {
            for (uint r = 0; r < R / 2; ++r)
                if (row + r < p.rows) y[dst + r] = silu(sum[2 * r]) * sum[2 * r + 1];
        } else {
            for (uint r = 0; r < R; ++r)
                if (row + r < p.rows) y[dst + r] = sum[r];
        }
    }
}

template<uint C, uint Mode>
inline void multiply_compact1_impl(device const float4* x, device float* y,
                                   device const Expert* table, device const uint4* slots,
                                   Mat p, uint2 g, uint tid, uint threads) {
    uint4 slot = slots[g.y];
    device const Expert& e = table[slot.x];
    if (e.valid && !*e.valid) return;
    uint row = ((g.x * threads + tid) >> 5) * (Mode == 1 ? 2u : 4u);
    uint pair = (slot.z << 4) | slot.y;
    multiply_compact_k<C, Mode, 4, 1>(x, y, p, e, pair, row, tid & 31u);
}

template<uint C, uint Mode>
inline void multiply_compact4_impl(device const float4* x, device float* y,
                                   device const Expert* table, device const uint4* slots,
                                   Mat p, uint2 g, uint tid, uint threads) {
    uint4 slot = slots[g.y];
    device const Expert& e = table[slot.x];
    if (e.valid && !*e.valid) return;
    uint row = ((g.x * threads + tid) >> 5) * (Mode == 1 ? 2u : 4u);
    uint lane = tid & 31u;
    switch (slot.y) {
        case 2: multiply_compact_k<C, Mode, 4, 2>(x, y, p, e, slot.z, row, lane); break;
        case 3: multiply_compact_k<C, Mode, 4, 3>(x, y, p, e, slot.z, row, lane); break;
        default: multiply_compact_k<C, Mode, 4, 4>(x, y, p, e, slot.z, row, lane); break;
    }
}

#define COMPACT_ARGS device const float4* x, device float* y, device const Expert* e, \
                     device const uint4* slots, constant Mat& p, \
                     uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                     uint2 threads [[threads_per_threadgroup]]
#define COMPACT_CODEC(C) \
kernel void gate_c1_##C(COMPACT_ARGS) { multiply_compact1_impl<C, 1>(x, y, e, slots, p, g, tid, threads.x); } \
kernel void down_c1_##C(COMPACT_ARGS) { multiply_compact1_impl<C, 2>(x, y, e, slots, p, g, tid, threads.x); } \
kernel void gate_c4_##C(COMPACT_ARGS) { multiply_compact4_impl<C, 1>(x, y, e, slots, p, g, tid, threads.x); } \
kernel void down_c4_##C(COMPACT_ARGS) { multiply_compact4_impl<C, 2>(x, y, e, slots, p, g, tid, threads.x); }
COMPACT_CODEC(3)
COMPACT_CODEC(4)
COMPACT_CODEC(5)
COMPACT_CODEC(8)
COMPACT_CODEC(9)
#undef COMPACT_CODEC
#undef COMPACT_ARGS

inline float apply_epilogue(float val, uint mode) {
    if (mode == 3u) return silu(val * .25f);
    if (mode == 4u) return 2.f * sigmoid(val * .25f);
    return val;
}

template<uint C>
inline float row_term(device const uint* wrow, device const float4* xt, uint col, uint lane) {
    float4 v = xt[col];
    float sx = (v.x + v.y) + (v.z + v.w);
    if (C == 3 || C == 4) v *= float4(0x1p24f, 0x1p22f, 0x1p20f, 0x1p18f);
    if (C == 5) v *= float4(0x1p24f, 0x1p20f, 0x1p24f, 0x1p20f);
    if (C < 8) {
        Packed pk = read_word<C>(wrow, col);
        float2 sb = float2(as_type<half2>(pk.header));
        float4 q = unpack<C>(pk, lane);
        return fma(sb.y, sx, sb.x * dot(q, v));
    }
    if (C == 9) return dot(((device const float4*)wrow)[col], v);
    float4 q = as_type<float4>(uint4(((device const ushort4*)wrow)[col]) << 16);
    return dot(q, v);
}

template<uint C>
inline void mat_row_hoist_impl(device const uint* weights, device const float4* x, device float* y,
                               Mat p, uint2 group, uint tid, uint threads) {
    uint lane = tid & 31u;
    uint row = (group.x * threads + tid) >> 5;
    uint t = group.y;
    if (row >= p.rows || t >= p.batch) return;
    uint stride = row_words(C, p.width), nvec = p.width >> 2;
    device const uint* wrow = weights + ulong(row) * stride;
    device const float4* xt = x + ulong(t) * nvec;
    float acc = 0;
    uint col = lane;
    for (; col + 96u < nvec; col += 128u) {
        float t0 = row_term<C>(wrow, xt, col, lane);
        float t1 = row_term<C>(wrow, xt, col + 32u, lane);
        float t2 = row_term<C>(wrow, xt, col + 64u, lane);
        float t3 = row_term<C>(wrow, xt, col + 96u, lane);
        acc = precise::fma(1.f, t0, acc);
        acc = precise::fma(1.f, t1, acc);
        acc = precise::fma(1.f, t2, acc);
        acc = precise::fma(1.f, t3, acc);
    }
    for (; col < nvec; col += 32u) {
        float tk = row_term<C>(wrow, xt, col, lane);
        acc = precise::fma(1.f, tk, acc);
    }
    float sum = simd_sum(acc);
    if (!lane) y[t * p.outStride + p.first + row] = apply_epilogue(sum, p.mode);
}

template<uint C, uint R, bool Full4>
inline void mat_b4_loop(device const uint* const (&rows)[R], device const float4* x,
                        thread vec<float, R == 1 ? 2 : R> (&acc)[4],
                        uint t0, uint count, uint nvec, uint lane) {
    #pragma unroll 2
    for (uint col = lane; col < nvec; col += 32u) {
        Packed packed[R];
        float4 q[R];
        float2 sb[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            if (C < 8) packed[r] = read_word<C>(rows[r], col);
            else if (C == 9) q[r] = ((device const float4*)rows[r])[col];
            else q[r] = as_type<float4>(uint4(((device const ushort4*)rows[r])[col]) << 16);
        }
        float4 z[4];
        #pragma unroll
        for (uint t = 0; t < 4; ++t)
            if (Full4 || t < count) z[t] = x[ulong(t0 + t) * nvec + col];
        if (C < 8) {
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                sb[r] = float2(as_type<half2>(packed[r].header));
                q[r] = unpack<C>(packed[r], lane);
            }
        }
        #pragma unroll
        for (uint t = 0; t < 4; ++t) {
            if (!Full4 && t >= count) break;
            float4 v = z[t];
            float sx = (v.x + v.y) + (v.z + v.w);
            if (C == 3 || C == 4) v *= float4(0x1p24f, 0x1p22f, 0x1p20f, 0x1p18f);
            if (C == 5) v *= float4(0x1p24f, 0x1p20f, 0x1p24f, 0x1p20f);
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                float sum = dot(q[r], v);
                if (C == 5) acc[t][r] += fma(sb[r].y, sx, sb[r].x * sum);
                else if (C < 8) acc[t][r] = fma(sb[r].y, sx, fma(sb[r].x, sum, acc[t][r]));
                else acc[t][r] += sum;
            }
        }
    }
}

template<uint C, uint R>
inline void mat_b4_impl(device const uint* weights, device const float4* x, device float* y,
                        Mat p, uint2 group, uint tid, uint threads) {
    uint lane = tid & 31u;
    uint row = ((group.x * threads + tid) >> 5) * R;
    uint t0 = group.y * 4u;
    uint count = min(4u, p.batch - t0);
    uint stride = row_words(C, p.width), nvec = p.width >> 2;
    device const uint* rows[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) rows[r] = weights + ulong(min(row + r, p.rows - 1)) * stride;
    vec<float, R == 1 ? 2 : R> acc[4];
    #pragma unroll
    for (uint t = 0; t < 4; ++t) acc[t] = 0;
    if (count == 4u) mat_b4_loop<C, R, true>(rows, x, acc, t0, 4u, nvec, lane);
    else mat_b4_loop<C, R, false>(rows, x, acc, t0, count, nvec, lane);
    #pragma unroll
    for (uint t = 0; t < 4; ++t) {
        if (t >= count) break;
        auto sum = simd_sum(acc[t]);
        if (lane || row >= p.rows) continue;
        uint dst = (t0 + t) * p.outStride + p.first + row;
        #pragma unroll
        for (uint r = 0; r < R; ++r)
            if (row + r < p.rows) y[dst + r] = apply_epilogue(sum[r], p.mode);
    }
}

#define WIDE_K_CODEC(C) \
kernel void mat_row_hoist_##C(device const uint* w, device const float4* x, device float* y, \
                              constant Mat& p, uint2 g [[threadgroup_position_in_grid]], \
                              uint tid [[thread_index_in_threadgroup]], \
                              uint2 threads [[threads_per_threadgroup]]) { \
    mat_row_hoist_impl<C>(w, x, y, p, g, tid, threads.x); \
} \
kernel void mat_b4_##C##_2(device const uint* w, device const float4* x, device float* y, \
                           constant Mat& p, uint2 g [[threadgroup_position_in_grid]], \
                           uint tid [[thread_index_in_threadgroup]], \
                           uint2 threads [[threads_per_threadgroup]]) { \
    mat_b4_impl<C, 2>(w, x, y, p, g, tid, threads.x); \
}
WIDE_K_CODEC(3)
WIDE_K_CODEC(4)
WIDE_K_CODEC(5)
WIDE_K_CODEC(8)
WIDE_K_CODEC(9)
#undef WIDE_K_CODEC

struct MultiSlice {
    device const uint* w;
    device float* y;
    uint rows, first, outStride, mode, codec, groupEnd;
};
struct MultiParams {
    uint width, batch, count;
};

inline uint find_slice(device const MultiSlice* slices, uint count, uint gx, thread uint& localGroup) {
    uint start = 0;
    for (uint m = 0; m < count; ++m) {
        uint end = slices[m].groupEnd;
        if (gx < end) {
            localGroup = gx - start;
            return m;
        }
        start = end;
    }
    localGroup = 0;
    return count;
}

template<uint C, uint N, uint R>
inline void multi_mat_call(device const MultiSlice* slices, device const float4* x,
                           constant MultiParams& mp, threadgroup float4* tile,
                           uint2 g, uint tid, uint threads) {
    uint localGroup = 0;
    uint idx = find_slice(slices, mp.count, g.x, localGroup);
    if (idx >= mp.count) return;
    device const MultiSlice& s = slices[idx];
    Mat p{mp.width, s.rows, s.outStride, s.first, mp.batch, s.mode};
    multiply<C, N, 0, R>(s.w, x, s.y, p, nullptr, nullptr, tile, uint2(localGroup, 0), tid, threads);
}

#define MULTI_ARGS device const MultiSlice* slices, device const float4* x, constant MultiParams& mp, \
                   uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                   uint2 threads [[threads_per_threadgroup]]
#define MULTI_REG(C, N, R) \
kernel void mat_multi_##C##_##N##_##R(MULTI_ARGS) { \
    multi_mat_call<C, N, R>(slices, x, mp, nullptr, g, tid, threads.x); \
}
#define MULTI_TILE(C, N) \
kernel void mat_multi_##C##_##N##_2(MULTI_ARGS, threadgroup float4* tile [[threadgroup(0)]]) { \
    multi_mat_call<C, N, 2>(slices, x, mp, tile, g, tid, threads.x); \
}
#define MULTI_CODEC(C) \
MULTI_REG(C, 1, 2) MULTI_REG(C, 1, 4) \
MULTI_REG(C, 2, 2) MULTI_REG(C, 2, 4) \
MULTI_REG(C, 3, 2) MULTI_REG(C, 3, 4) \
MULTI_REG(C, 4, 2) MULTI_TILE(C, 8) MULTI_TILE(C, 16) \
kernel void mat_multi_hoist_##C(MULTI_ARGS) { \
    uint localGroup = 0; \
    uint idx = find_slice(slices, mp.count, g.x, localGroup); \
    if (idx >= mp.count) return; \
    device const MultiSlice& s = slices[idx]; \
    Mat p{mp.width, s.rows, s.outStride, s.first, mp.batch, s.mode}; \
    mat_row_hoist_impl<C>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); \
} \
kernel void mat_multi_b4_##C##_2(MULTI_ARGS) { \
    uint localGroup = 0; \
    uint idx = find_slice(slices, mp.count, g.x, localGroup); \
    if (idx >= mp.count) return; \
    device const MultiSlice& s = slices[idx]; \
    Mat p{mp.width, s.rows, s.outStride, s.first, mp.batch, s.mode}; \
    mat_b4_impl<C, 2>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); \
}
MULTI_CODEC(3)
MULTI_CODEC(4)
MULTI_CODEC(5)
MULTI_CODEC(8)
MULTI_CODEC(9)

#define MULTI_MIXED_REG(N, R) \
kernel void mat_multi_mixed_##N##_##R(MULTI_ARGS) { \
    uint localGroup = 0; \
    uint idx = find_slice(slices, mp.count, g.x, localGroup); \
    if (idx >= mp.count) return; \
    device const MultiSlice& s = slices[idx]; \
    Mat p{mp.width, s.rows, s.outStride, s.first, mp.batch, s.mode}; \
    switch (s.codec) { \
        case 3: multiply<3, N, 0, R>(s.w, x, s.y, p, nullptr, nullptr, nullptr, uint2(localGroup, 0), tid, threads.x); break; \
        case 4: multiply<4, N, 0, R>(s.w, x, s.y, p, nullptr, nullptr, nullptr, uint2(localGroup, 0), tid, threads.x); break; \
        case 5: multiply<5, N, 0, R>(s.w, x, s.y, p, nullptr, nullptr, nullptr, uint2(localGroup, 0), tid, threads.x); break; \
        case 8: multiply<8, N, 0, R>(s.w, x, s.y, p, nullptr, nullptr, nullptr, uint2(localGroup, 0), tid, threads.x); break; \
        case 9: multiply<9, N, 0, R>(s.w, x, s.y, p, nullptr, nullptr, nullptr, uint2(localGroup, 0), tid, threads.x); break; \
    } \
}
#define MULTI_MIXED_TILE(N) \
kernel void mat_multi_mixed_##N##_2(MULTI_ARGS, threadgroup float4* tile [[threadgroup(0)]]) { \
    uint localGroup = 0; \
    uint idx = find_slice(slices, mp.count, g.x, localGroup); \
    if (idx >= mp.count) return; \
    device const MultiSlice& s = slices[idx]; \
    Mat p{mp.width, s.rows, s.outStride, s.first, mp.batch, s.mode}; \
    switch (s.codec) { \
        case 3: multiply<3, N, 0, 2>(s.w, x, s.y, p, nullptr, nullptr, tile, uint2(localGroup, 0), tid, threads.x); break; \
        case 4: multiply<4, N, 0, 2>(s.w, x, s.y, p, nullptr, nullptr, tile, uint2(localGroup, 0), tid, threads.x); break; \
        case 5: multiply<5, N, 0, 2>(s.w, x, s.y, p, nullptr, nullptr, tile, uint2(localGroup, 0), tid, threads.x); break; \
        case 8: multiply<8, N, 0, 2>(s.w, x, s.y, p, nullptr, nullptr, tile, uint2(localGroup, 0), tid, threads.x); break; \
        case 9: multiply<9, N, 0, 2>(s.w, x, s.y, p, nullptr, nullptr, tile, uint2(localGroup, 0), tid, threads.x); break; \
    } \
}
MULTI_MIXED_REG(1, 2) MULTI_MIXED_REG(1, 4)
MULTI_MIXED_REG(2, 2) MULTI_MIXED_REG(2, 4)
MULTI_MIXED_REG(3, 2) MULTI_MIXED_REG(3, 4)
MULTI_MIXED_REG(4, 2) MULTI_MIXED_TILE(8) MULTI_MIXED_TILE(16)

kernel void mat_multi_hoist_mixed(MULTI_ARGS) {
    uint localGroup = 0;
    uint idx = find_slice(slices, mp.count, g.x, localGroup);
    if (idx >= mp.count) return;
    device const MultiSlice& s = slices[idx];
    Mat p{mp.width, s.rows, s.outStride, s.first, mp.batch, s.mode};
    switch (s.codec) {
        case 3: mat_row_hoist_impl<3>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
        case 4: mat_row_hoist_impl<4>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
        case 5: mat_row_hoist_impl<5>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
        case 8: mat_row_hoist_impl<8>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
        case 9: mat_row_hoist_impl<9>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
    }
}
kernel void mat_multi_b4_mixed_2(MULTI_ARGS) {
    uint localGroup = 0;
    uint idx = find_slice(slices, mp.count, g.x, localGroup);
    if (idx >= mp.count) return;
    device const MultiSlice& s = slices[idx];
    Mat p{mp.width, s.rows, s.outStride, s.first, mp.batch, s.mode};
    switch (s.codec) {
        case 3: mat_b4_impl<3, 2>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
        case 4: mat_b4_impl<4, 2>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
        case 5: mat_b4_impl<5, 2>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
        case 8: mat_b4_impl<8, 2>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
        case 9: mat_b4_impl<9, 2>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
    }
}
#undef MULTI_MIXED_TILE
#undef MULTI_MIXED_REG
#undef MULTI_CODEC
#undef MULTI_TILE
#undef MULTI_REG
#undef MULTI_ARGS

struct MatRows { uint width, count, first, rows; };
template<uint C>
inline void mat_rows_impl(device const uint* w, device const float4* x, device float* y,
                          device const uint* ids, constant MatRows& p,
                          uint group, uint tid) {
    uint sg = tid >> 5, lane = tid & 31u;
    uint base = (group * 4u + sg) * 4u;
    ulong stride = row_words(C, p.width);
    uint valid = 0;
    uint outIdx[4];
    device const uint* rows[4];
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        uint idx = base + r;
        outIdx[r] = idx;
        uint row = idx < p.count ? ids[idx] - p.first : p.rows;
        if (row < p.rows) {
            valid |= 1u << r;
            rows[r] = w + ulong(row) * stride;
        } else {
            rows[r] = w;
        }
    }
    if (!valid) return;

    float4 acc = 0;
    uint nvec = p.width >> 2;
    if (valid == 0xfu) {
        #pragma unroll 2
        for (uint col = lane; col < nvec; col += 32) {
            Packed packed[4];
            float4 q[4];
            float2 sb[4];
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                if (C < 8) packed[r] = read_word<C>(rows[r], col);
                else if (C == 9) q[r] = ((device const float4*)rows[r])[col];
                else q[r] = as_type<float4>(uint4(((device const ushort4*)rows[r])[col]) << 16);
            }
            float4 v = x[col];
            if (C < 8) {
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    sb[r] = float2(as_type<half2>(packed[r].header));
                    q[r] = unpack<C>(packed[r], lane);
                }
            }
            float sx = (v.x + v.y) + (v.z + v.w);
            if (C == 3 || C == 4) v *= float4(0x1p24f, 0x1p22f, 0x1p20f, 0x1p18f);
            if (C == 5) v *= float4(0x1p24f, 0x1p20f, 0x1p24f, 0x1p20f);
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                float sum = dot(q[r], v);
                if (C == 5) acc[r] += fma(sb[r].y, sx, sb[r].x * sum);
                else if (C < 8) acc[r] = fma(sb[r].y, sx, fma(sb[r].x, sum, acc[r]));
                else acc[r] += sum;
            }
        }
    } else {
        for (uint col = lane; col < nvec; col += 32) {
            Packed packed[4];
            float4 q[4];
            float2 sb[4];
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                if (valid & (1u << r)) {
                    if (C < 8) packed[r] = read_word<C>(rows[r], col);
                    else if (C == 9) q[r] = ((device const float4*)rows[r])[col];
                    else q[r] = as_type<float4>(uint4(((device const ushort4*)rows[r])[col]) << 16);
                }
            }
            float4 v = x[col];
            if (C < 8) {
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    if (valid & (1u << r)) {
                        sb[r] = float2(as_type<half2>(packed[r].header));
                        q[r] = unpack<C>(packed[r], lane);
                    }
                }
            }
            float sx = (v.x + v.y) + (v.z + v.w);
            if (C == 3 || C == 4) v *= float4(0x1p24f, 0x1p22f, 0x1p20f, 0x1p18f);
            if (C == 5) v *= float4(0x1p24f, 0x1p20f, 0x1p24f, 0x1p20f);
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                if (valid & (1u << r)) {
                    float sum = dot(q[r], v);
                    if (C == 5) acc[r] += fma(sb[r].y, sx, sb[r].x * sum);
                    else if (C < 8) acc[r] = fma(sb[r].y, sx, fma(sb[r].x, sum, acc[r]));
                    else acc[r] += sum;
                }
            }
        }
    }
    float4 sum = simd_sum(acc);
    if (!lane) {
        #pragma unroll
        for (uint r = 0; r < 4; ++r)
            if (valid & (1u << r)) y[outIdx[r]] = sum[r];
    }
}

#define MAT_ROWS(C) \
kernel void mat_rows_##C(device const uint* w, device const float4* x, device float* y, \
                         device const uint* ids, constant MatRows& p, \
                         uint group [[threadgroup_position_in_grid]], \
                         uint tid [[thread_index_in_threadgroup]]) { \
    mat_rows_impl<C>(w, x, y, ids, p, group, tid); \
}
MAT_ROWS(3)
MAT_ROWS(4)
MAT_ROWS(5)
MAT_ROWS(8)
MAT_ROWS(9)
#undef MAT_ROWS

struct DenseGemmParams { uint M, N, K, hasBias; };

// Dense views only require word alignment. Each K tile starts on a multiple
// of 32, so the eight consecutive vectors share one affine header.
template<uint C>
inline float4 dense_weight4(device const uint* weights, uint n, uint K, uint k0, uint j) {
    if (C==5) {
        ulong strideWords=((ulong(K)+127)/128)*17;
        uint grp=k0>>7, subBase=(k0>>2)&31u;
        device const uint* block=weights+ulong(n)*strideWords+ulong(grp)*17;
        float2 sb=float2(as_type<half2>(block[0]));
        uint bits=((device const ushort*)(block+1))[subBase+j];
        return fma(float4(bits&15u,(bits>>4)&15u,(bits>>8)&15u,(bits>>12)&15u),sb.x,sb.y);
    }
    ulong i=ulong(n)*(K>>2)+(k0>>2)+j;
    if (C==8) return as_type<float4>(uint4(((device const packed_ushort4*)weights)[i])<<16);
    return float4(((device const packed_float4*)weights)[i]);
}

template<uint C>
inline void dense_scalar(device const uint* weights, device const packed_float4* x,
                         device float* y, device const float* bias, constant DenseGemmParams& p,
                         uint2 group, uint tid) {
    uint n=group.x*32+tid, m=group.y;
    if (n>=p.N) return;
    x+=ulong(m)*(p.K>>2);
    float sum=0;
    for (uint k=0;k<p.K;k+=4)
        sum+=dot(float4(x[k>>2]),dense_weight4<C>(weights,n,p.K,k,0));
    y[ulong(m)*p.N+n]=p.hasBias ? sum+bias[n] : sum;
}

// Four simdgroups cover a 32x64 output tile. Each owns 2x4 matrices of
// size 8x8 and reuses both operands over its complete 16x32 subtile.
template<uint C>
inline void dense_sg(device const uint* weights, device const packed_float4* x,
                     device float* y, device const float* bias, constant DenseGemmParams& p,
                     uint2 group, uint tid, uint sg, threadgroup float* As, threadgroup float* BsT) {
    uint m0=group.y*32, n0=group.x*64;
    uint sm=(sg>>1)*16, sn=(sg&1u)*32;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint r=0;r<2;++r)
        #pragma unroll
        for (uint c=0;c<4;++c) acc[r][c]=simdgroup_float8x8(0.f);

    uint j=tid%8;
    for (ulong k0=0;k0<p.K;k0+=32) {
        bool validK=k0+4*j<p.K;
        #pragma unroll
        for (uint row=tid/8;row<32;row+=16) {
            uint m=m0+row;
            float4 a=0;
            if (m<p.M && validK) a=float4(x[ulong(m)*(p.K>>2)+(k0>>2)+j]);
            ((threadgroup float4*)As)[ulong(row)*8+j]=a;
        }
        #pragma unroll
        for (uint col=tid/8;col<64;col+=16) {
            uint n=n0+col;
            float4 b=0;
            if (n<p.N && validK) b=dense_weight4<C>(weights,n,p.K,uint(k0),j);
            // Transpose while staging. The matrix loads below are row-major.
            #pragma unroll
            for (uint t=0;t<4;++t) BsT[ulong(4*j+t)*64+col]=b[t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k=0;k<32;k+=8) {
            simdgroup_float8x8 a[2], b[4];
            #pragma unroll
            for (uint r=0;r<2;++r) simdgroup_load(a[r],As+ulong(sm+8*r)*32+k,32);
            #pragma unroll
            for (uint c=0;c<4;++c) simdgroup_load(b[c],BsT+ulong(k)*64+sn+8*c,64);
            #pragma unroll
            for (uint r=0;r<2;++r)
                #pragma unroll
                for (uint c=0;c<4;++c)
                    simdgroup_multiply_accumulate(acc[r][c],a[r],b[c],acc[r][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool direct=!p.hasBias && p.M-m0>=32 && p.N-n0>=64;
    #pragma unroll
    for (uint r=0;r<2;++r) {
        #pragma unroll
        for (uint c=0;c<4;++c) {
            uint m=sm+8*r, n=sn+8*c;
            if (direct) simdgroup_store(acc[r][c],y+ulong(m0+m)*p.N+n0+n,p.N);
            else simdgroup_store(acc[r][c],BsT+ulong(m)*64+n,64);
        }
    }
    if (direct) return;
    // The K loop is finished. Reuse the entire B tile as epilogue scratch.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gn=n0+tid%64;
    if (gn>=p.N) return;
    float add=p.hasBias ? bias[gn] : 0.f;
    for (uint i=tid;i<32*64;i+=128) {
        uint gm=m0+i/64;
        if (gm<p.M) y[ulong(gm)*p.N+gn]=BsT[i]+add;
    }
}

#define DENSE_ARGS device const uint* w, device const packed_float4* x, device float* y, \
                   device const float* bias, constant DenseGemmParams& p, \
                   uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
#define DENSE_PAIR(SCALAR,SG,C) \
kernel void SCALAR(DENSE_ARGS) { dense_scalar<C>(w,x,y,bias,p,group,tid); } \
kernel void SG(DENSE_ARGS, uint sg [[simdgroup_index_in_threadgroup]]) { \
    alignas(16) threadgroup float As[32*32]; \
    threadgroup float BsT[32*64]; \
    dense_sg<C>(w,x,y,bias,p,group,tid,sg,As,BsT); \
}
DENSE_PAIR(dense_gemm_scalar_fp32,dense_gemm_sg_fp32,9)
DENSE_PAIR(dense_gemm_scalar_bf16,dense_gemm_sg_bf16,8)
DENSE_PAIR(dense_gemm_scalar_q4_25,dense_gemm_sg_q4_25,5)
#undef DENSE_PAIR
#undef DENSE_ARGS

inline float decode_embed_col(device const uint* r, uint col, uint c) {
    if (c >= 8u) return scalar(r, col, c);
    uint n = c == 5u ? 128u : 64u, j = col % n;
    r += (col / n) * (c == 3u ? 5u : c == 4u ? 7u : 17u);
    uint q = c == 5u ? (r[1u + j / 8u] >> (4u * (j % 8u))) & 15u
                     : (r[1u + j / 16u] >> (2u * (j % 16u))) & 3u;
    if (c == 4u) q |= ((r[5u + j / 32u] >> (j % 32u)) & 1u) << 2;
    float2 sb = float2(as_type<half2>(*r));
    return fma(float(q), sb.x, sb.y);
}

kernel void token_embedding(device const uint* w, device const uint* ids, device float* out,
                            constant uint4& p, uint2 i [[thread_position_in_grid]]) {
    uint token=ids[i.y];
    if (token<p.z || token-p.z>=p.w) return;
    uint col=i.x%p.x, c=p.y;
    device const uint* r=w+ulong(token-p.z)*row_words(c,p.x);
    out[i.y*p.x+col]=decode_embed_col(r,col,c);
}

struct EmbedHashEntry {
    uint id;
    uint slot;
};
struct EmbedDeviceParams {
    uint h, codec, first, rows, vocab, stepIdx, prevIdx, hasPrevValid;
};
kernel void embed_from_device_id(device const uint* w, device const uint* deviceId,
                                 device const uint* prevValid, device uint* validOut,
                                 device float* out, constant EmbedDeviceParams& p,
                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tgToken[1];
    if (tid == 0u) {
        bool ok = !p.hasPrevValid || (prevValid[p.prevIdx] != 0u);
        uint tok = ok ? deviceId[0] : 0xffffffffu;
        tgToken[0] = (ok && tok < p.vocab) ? tok : 0xffffffffu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint token = tgToken[0];
    if (token == 0xffffffffu) {
        if (p.first == 0u) {
            if (tid == 0u) validOut[p.stepIdx] = 0u;
            for (uint col = tid; col < p.h; col += 256u) out[col] = 0.f;
        }
        return;
    }
    if (token < p.first || token - p.first >= p.rows) return;
    if (tid == 0u) validOut[p.stepIdx] = 1u;
    device const uint* r = w + ulong(token - p.first) * row_words(p.codec, p.h);
    for (uint col = tid; col < p.h; col += 256u)
        out[col] = decode_embed_col(r, col, p.codec);
}

struct EmbedCacheParams {
    uint h, codec, mask, numSlots, stepIdx, prevIdx, hasPrevValid, pad;
};
kernel void embed_cache_from_device_id(device const uint* cacheData,
                                       device const EmbedHashEntry* hashTable,
                                       device const uint* deviceId,
                                       device const uint* prevValid,
                                       device uint* validOut,
                                       device float* out,
                                       constant EmbedCacheParams& p,
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tgSlot[1];
    if (tid == 0u) {
        uint found = 0xffffffffu;
        bool ok = !p.hasPrevValid || (prevValid[p.prevIdx] != 0u);
        uint token = ok ? deviceId[0] : 0xffffffffu;
        if (ok && token != 0xffffffffu) {
            uint idx = (token * 2654435761u) & p.mask;
            for (uint step = 0u; step <= p.mask; ++step) {
                EmbedHashEntry e = hashTable[(idx + step) & p.mask];
                if (e.id == token) {
                    if (e.slot < p.numSlots) found = e.slot;
                    break;
                }
                if (e.id == 0xffffffffu) break;
            }
        }
        tgSlot[0] = found;
        validOut[p.stepIdx] = uint(found != 0xffffffffu);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint slot = tgSlot[0];
    if (slot == 0xffffffffu) {
        for (uint col = tid; col < p.h; col += 256u) out[col] = 0.f;
        return;
    }
    device const uint* r = cacheData + ulong(slot) * row_words(p.codec, p.h);
    for (uint col = tid; col < p.h; col += 256u)
        out[col] = decode_embed_col(r, col, p.codec);
}

// p = width, gamma period, codec, OFFSET_NORM. A direct gamma also binds z.
kernel void rmsnorm(device const float* x, device const uint* w, device float* y,
                    device const float* z, constant uint4& p,
                    uint row [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint base=row*p.x;
    float ss=0;
    for (uint j=l; j<p.x; j+=32) ss+=x[base+j]*x[base+j];
    float inv=rsqrt(simd_sum(ss)/p.x+1e-6f);
    for (uint j=l; j<p.x; j+=32) {
        uint i=base+j;
        float g=scalar(w,i%p.y,p.z)+float(p.w & 1);
        y[i]=x[i]*inv*g*((p.w & 1) ? 1.f : sigmoid(z[i]));
    }
}

inline float4 load_gamma4(device const uint* w, uint vecIdx, uint codec) {
    return codec == 9 ? ((device const float4*)w)[vecIdx]
                      : as_type<float4>(uint4(((device const ushort4*)w)[vecIdx]) << 16);
}
inline float4 sigmoid4(float4 v) {
    return float4(sigmoid(v.x), sigmoid(v.y), sigmoid(v.z), sigmoid(v.w));
}

kernel void rmsnorm_mw(device const float* x, device const uint* w, device float* y,
                       device const float* z, constant uint4& p,
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint l [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float sx[2048];
    threadgroup float tgInv[1];
    uint width = p.x, gBase = (row * width) % p.y;
    bool offset = (p.w & 1u) != 0, aligned = (p.w & 2u) != 0;
    if (aligned && width == 2048u) {
        device const float4* x4 = (device const float4*)x;
        device float4* y4 = (device float4*)y;
        uint b4 = row * 512u, g4 = gBase >> 2;
        float4 v0 = x4[b4 + tid], v1 = x4[b4 + 256u + tid];
        ((threadgroup float4*)sx)[tid] = v0;
        ((threadgroup float4*)sx)[256u + tid] = v1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float ss = 0;
            for (uint j = l; j < 2048u; j += 32u) {
                float v = sx[j];
                ss += v * v;
            }
            float inv = rsqrt(simd_sum(ss) / 2048.f + 1e-6f);
            if (!l) tgInv[0] = inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = tgInv[0];
        float add = float(offset);
        float4 g0 = load_gamma4(w, g4 + tid, p.z) + add;
        float4 g1 = load_gamma4(w, g4 + 256u + tid, p.z) + add;
        if (offset) {
            y4[b4 + tid] = v0 * inv * g0;
            y4[b4 + 256u + tid] = v1 * inv * g1;
        } else {
            device const float4* z4 = (device const float4*)z;
            y4[b4 + tid] = v0 * inv * g0 * sigmoid4(z4[b4 + tid]);
            y4[b4 + 256u + tid] = v1 * inv * g1 * sigmoid4(z4[b4 + 256u + tid]);
        }
        return;
    }
    uint base = row * width;
    float ss = 0;
    for (uint chunk = 0; chunk < width; chunk += 2048u) {
        uint count = min(2048u, width - chunk);
        if (aligned && (count & 3u) == 0 && (chunk & 3u) == 0) {
            device const float4* x4 = (device const float4*)x;
            uint nvec = count >> 2, c4 = (base + chunk) >> 2;
            for (uint j = tid; j < nvec; j += 256u) ((threadgroup float4*)sx)[j] = x4[c4 + j];
        } else {
            for (uint j = tid; j < count; j += 256u) sx[j] = x[base + chunk + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (uint j = l; j < count; j += 32u) {
                float v = sx[j];
                ss += v * v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0) {
        float inv = rsqrt(simd_sum(ss) / float(width) + 1e-6f);
        if (!l) tgInv[0] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tgInv[0];
    if (aligned && (width & 3u) == 0 && width >= 1024u) {
        device const float4* x4 = (device const float4*)x;
        device float4* y4 = (device float4*)y;
        uint nvec = width >> 2, b4 = row * nvec, g4 = gBase >> 2;
        float add = float(offset);
        for (uint j = tid; j < nvec; j += 256u) {
            float4 v = x4[b4 + j];
            float4 g = load_gamma4(w, g4 + j, p.z) + add;
            float4 outv = v * inv * g;
            if (!offset) outv *= sigmoid4(((device const float4*)z)[b4 + j]);
            y4[b4 + j] = outv;
        }
        return;
    }
    for (uint j = tid; j < width; j += 256u) {
        uint i = base + j;
        float g = scalar(w, gBase + j, p.z) + float(offset);
        y[i] = x[i] * inv * g * (offset ? 1.f : sigmoid(z[i]));
    }
}

kernel void mhc_pre_mix(device const float* n, device float* gates, device float* out,
                        constant uint& h, uint2 i [[thread_position_in_grid]]) {
    float sum=0;
    for (uint s=0; s<4; ++s) {
        uint k=(4*i.y+s)*h+i.x;
        float g=sigmoid(gates[k]);
        gates[k]=g;
        sum+=g*n[k];
    }
    out[i.y*h+i.x]=sum*.25f;
}

// Broadcast modes: residual injection, embedding replication, MTP FC sum.
kernel void mhc_post_inject(device const float* raw, device const float* branch,
                            device const float* scale, device float* out,
                            constant uint2& p, uint i [[thread_position_in_grid]]) {
    uint s=i/p.x, j=(s/4)*p.x+i%p.x;
    float a=p.y ? 1.f : scale[s];
    out[i]=(p.y==1 ? 0.f : raw[i])+a*branch[j];
}

// Write the attention residual and consume it for the next stream norm.
// Each lane owns the same columns and sum order as rmsnorm.
kernel void mhc_post_norm(device const float* raw, device const float* branch,
                          device const float* scale, device const uint* gamma,
                          device float* out, device float* normalized, constant uint2& p,
                          uint row [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint h=p.x, base=row*h;
    float ss=0, a=scale[row];
    for (uint j=l;j<h;j+=32) {
        float v=raw[base+j]+a*branch[(row/4)*h+j];
        out[base+j]=v;
        ss+=v*v;
    }
    float inv=rsqrt(simd_sum(ss)/h+1e-6f);
    for (uint j=l;j<h;j+=32)
        normalized[base+j]=out[base+j]*inv*(1.f+scalar(gamma,(row%4)*h+j,p.y));
}

kernel void mhc_post_norm_mw(device const float* raw, device const float* branch,
                             device const float* scale, device const uint* gamma,
                             device float* out, device float* normalized, constant uint4& p,
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint l [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float sv[2048];
    threadgroup float tgInv[1];
    uint h = p.x, codec = p.y;
    bool aligned = p.z != 0;
    float a = scale[row];
    if (aligned && h == 2048u) {
        device const float4* raw4 = (device const float4*)raw;
        device const float4* br4 = (device const float4*)branch;
        device float4* out4 = (device float4*)out;
        device float4* norm4 = (device float4*)normalized;
        uint b4 = row * 512u, brb4 = (row >> 2) * 512u, g4 = (row & 3u) * 512u;
        float4 v0 = raw4[b4 + tid] + a * br4[brb4 + tid];
        float4 v1 = raw4[b4 + 256u + tid] + a * br4[brb4 + 256u + tid];
        out4[b4 + tid] = v0;
        out4[b4 + 256u + tid] = v1;
        ((threadgroup float4*)sv)[tid] = v0;
        ((threadgroup float4*)sv)[256u + tid] = v1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float ss = 0;
            for (uint j = l; j < 2048u; j += 32u) {
                float v = sv[j];
                ss += v * v;
            }
            float inv = rsqrt(simd_sum(ss) / 2048.f + 1e-6f);
            if (!l) tgInv[0] = inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = tgInv[0];
        norm4[b4 + tid] = v0 * inv * (1.f + load_gamma4(gamma, g4 + tid, codec));
        norm4[b4 + 256u + tid] = v1 * inv * (1.f + load_gamma4(gamma, g4 + 256u + tid, codec));
        return;
    }
    uint base = row * h, brBase = (row >> 2) * h, gBase = (row & 3u) * h;
    float ss = 0;
    for (uint chunk = 0; chunk < h; chunk += 2048u) {
        uint count = min(2048u, h - chunk);
        for (uint j = tid; j < count; j += 256u) {
            float v = raw[base + chunk + j] + a * branch[brBase + chunk + j];
            out[base + chunk + j] = v;
            sv[j] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (uint j = l; j < count; j += 32u) {
                float v = sv[j];
                ss += v * v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0) {
        float inv = rsqrt(simd_sum(ss) / float(h) + 1e-6f);
        if (!l) tgInv[0] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tgInv[0];
    for (uint j = tid; j < h; j += 256u)
        normalized[base + j] = out[base + j] * inv * (1.f + scalar(gamma, gBase + j, codec));
}

// The integer key preserves FP32 order (including subnormals under fast
// math), equates signed zeros, and propagates any nonfinite input as an
// error. Equal logits always choose the smaller vocabulary ID.
inline uint2 best_pair(uint2 a, uint2 b) {
    return b.x>a.x || (b.x==a.x && b.y<a.y) ? b : a;
}
inline uint2 best_simd(uint2 pair) {
    uint key=simd_max(pair.x);
    return uint2(key,simd_min(pair.x==key ? pair.y : 0xffffffffu));
}
kernel void argmax_part(device const uint* logits, device const uint* excluded,
                        device uint2* parts, constant uint4& p,
                        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint2 best=0;
    for (uint i=g.x*512+lane;i<min(p.x,(g.x+1)*512);i+=32) {
        uint bits=logits[g.y*p.x+i], magnitude=bits&0x7fffffffu;
        uint key=!magnitude ? 0x80000000u : (bits>>31 ? ~bits : bits^0x80000000u);
        if (p.z && ((excluded[g.y*p.z+i/32]>>(i%32))&1)) key=0;
        if (magnitude>=0x7f800000u) key=0xffffffffu;
        best=best_pair(best,uint2(key,i));
    }
    best=best_simd(best);
    if (!lane) parts[g.y*p.y+g.x]=best;
}
kernel void argmax_finish(device const uint2* parts, device uint* ids, constant uint2& p,
                          uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint2 best=0;
    for (uint j=lane;j<p.y;j+=32) best=best_pair(best,parts[row*p.y+j]);
    best=best_simd(best);
    if (!lane) ids[row]=best.x==0xffffffffu ? 0xffffffffu : best.x ? best.y : p.x;
}

kernel void argmax_shortlist(device const uint* logits, device const uint* vocabIds,
                             device uint* out, constant uint& count,
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint2 tgBest[8];
    uint2 best = uint2(0u, 0xffffffffu);
    for (uint i = tid; i < count; i += 256u) {
        uint bits = logits[i], magnitude = bits & 0x7fffffffu;
        uint key = !magnitude ? 0x80000000u : (bits >> 31 ? ~bits : bits ^ 0x80000000u);
        if (magnitude >= 0x7f800000u) key = 0xffffffffu;
        best = best_pair(best, uint2(key, vocabIds[i]));
    }
    best = best_simd(best);
    if (!lane) tgBest[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint2 v = lane < 8u ? tgBest[lane] : uint2(0u, 0xffffffffu);
        v = best_simd(v);
        if (!lane) out[0] = v.x == 0xffffffffu ? 0xffffffffu : v.y;
    }
}

kernel void argmax_shortlist_part(device const uint* logits, device const uint* vocabIds,
                                  device uint2* parts, constant uint& count,
                                  uint g [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint2 best = uint2(0u, 0xffffffffu);
    uint end = min(count, (g + 1u) * 512u);
    for (uint i = g * 512u + lane; i < end; i += 32u) {
        uint bits = logits[i], magnitude = bits & 0x7fffffffu;
        uint key = !magnitude ? 0x80000000u : (bits >> 31 ? ~bits : bits ^ 0x80000000u);
        if (magnitude >= 0x7f800000u) key = 0xffffffffu;
        best = best_pair(best, uint2(key, vocabIds[i]));
    }
    best = best_simd(best);
    if (!lane) parts[g] = best;
}

kernel void moe_router_topk8(device const float* logits, device uint* ids,
                            device float* weights, device GpuRouteStats& stats,
                            device uint* rankedIds, device float* rankedWeights, constant uint4& params,
                            uint t [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint e=params.x, layer=params.y;
    float p[8], hi=-FLT_MAX;
    for (uint j=0;j<e/32;++j) {
        p[j]=logits[t*e+32*j+l];
        hi=max(hi,p[j]);
    }
    hi=simd_max(hi);
    float sum=0;
    for (uint j=0;j<e/32;++j) { p[j]=exp(p[j]-hi); sum+=p[j]; }
    sum=simd_sum(sum);
    for (uint j=0;j<e/32;++j) p[j]/=sum;
    if (layer!=0xffffffffu) {
        float entropy=0;
        for (uint j=0;j<e/32;++j) entropy-=p[j]*log(max(p[j],FLT_MIN));
        entropy=simd_sum(entropy);
        if (!l) {
            atomic_fetch_add_explicit(&stats.entropySum,entropy,memory_order_relaxed);
            atomic_fetch_add_explicit(&stats.top1Sum,1.f/sum,memory_order_relaxed);
            atomic_fetch_add_explicit(&stats.routes,1u,memory_order_relaxed);
        }
    }
    float kept=0, chosen=0;
    uint expert=0;
    for (uint k=0;k<8;++k) {
        float best=-1;
        uint idx=0;
        for (uint j=0;j<e/32;++j) if (p[j]>best) { best=p[j]; idx=32*j+l; }
        float peak=simd_max(best);
        uint id=simd_min(best==peak ? idx : 0xffffffffu);
        if (idx==id) p[idx/32]=-1;
        if (l==k) { expert=id; chosen=peak; }
        kept+=peak;
    }
    uint slot=l;
    if (layer!=0xffffffffu) {
        slot=0;
        for (uint j=0;j<8;++j) slot+=simd_shuffle(expert,j)<expert;
    }
    if (l<8) {
        float weight=chosen/kept;
        if (params.z) {
            rankedIds[8*t+l]=expert;
            rankedWeights[8*t+l]=weight;
        }
        if (layer!=0xffffffffu)
            atomic_fetch_add_explicit(&stats.frequencies[layer][expert],1u,memory_order_relaxed);
        ids[8*t+slot]=expert;
        weights[8*t+slot]=weight;
    }
}

kernel void moe_fused_experts_swiglu(device const float* branches, device const float* alpha,
                                     device const float* shared_gate,
                                     device float* routed, device float* shared_out, device float* y,
                                     constant uint2& p, uint2 i [[thread_position_in_grid]]) {
    uint h=p.x;
    uint t=i.y, dst=t*h+i.x;
    branches+=(9*t)*h+i.x;
    // Accumulate in expert ID order, even when multiple rows share a record.
    float r=0;
    for (uint j=0;j<8;++j) r=fma(alpha[8*t+j],branches[j*h],r);
    float s=sigmoid(shared_gate[t])*branches[8*h];
    if (p.y) {
        routed[dst]=r;
        shared_out[dst]=s;
    }
    y[dst]=r+s;
}

// Read from the selected checkpoint. A verification batch journals rows
// 1..B-1 in their own slots and always writes the final row to slot zero.
// One lane owns the entire history of a channel, including any aliased slot.
// BF16 round-to-nearest-even at every history boundary, including rows
// consumed later in the same dispatch. SSM accumulators never use this path.
inline ushort bf16(float v) {
    uint bits=as_type<uint>(v);
    if ((bits&0x7fffffffu)>0x7f800000u) return ushort(0x7fc0u);
    return ushort((bits+0x7fffu+((bits>>16)&1u))>>16);
}
inline void store_cache(device float* p, uint i, float v, bool narrow) {
    if (narrow) ((device ushort*)p)[i]=bf16(v);
    else p[i]=v;
}
inline float load_cache(device const float* p, uint i, bool narrow) {
    return narrow ? as_type<float>(uint(((device const ushort*)p)[i])<<16) : p[i];
}
inline float4 load_cache4(device const float* p, uint vecIdx, bool narrow) {
    return narrow ? as_type<float4>(uint4(((device const ushort4*)p)[vecIdx])<<16)
                  : ((device const float4*)p)[vecIdx];
}
kernel void cache_values(device const float* src, device ushort* dst, uint i [[thread_position_in_grid]]) {
    dst[i]=bf16(src[i]);
}
struct Window { uint width, batch, past, save, dilation, codec, narrow, slot; };
kernel void causal_conv4(device const float* x, device const uint* w, device float* ring,
                         device float* out, constant Window& p, uint i [[thread_position_in_grid]]) {
    uint n=p.width, d=p.dilation, count=d==1 ? 4 : 9;
    float4 k;
    for (uint j=0;j<4;++j) k[j]=scalar(w,i*4+j,p.codec);
    float history[9];
    for (uint j=0;j<count;++j) history[j]=load_cache(ring,(p.slot*count+j)*n+i,p.narrow);
    for (uint t=0;t<p.batch;++t) {
        uint at=(p.past+t)%count;
        float v=x[t*n+i];
        float4 u=float4(history[(at+count-3*d)%count],history[(at+count-2*d)%count],
                        history[(at+count-d)%count],v);
        out[t*n+i]=silu(dot(k,u));
        history[at]=p.narrow ? as_type<float>(uint(bf16(v))<<16) : v;
        if (p.save && t+1<p.batch)
            for (uint j=0;j<count;++j) store_cache(ring,((t+1)*count+j)*n+i,history[j],p.narrow);
    }
    for (uint j=0;j<count;++j) store_cache(ring,j*n+i,history[j],p.narrow);
}

kernel void gdn_prepare(device const float* conv, device const float* a, device const float* b,
                        device const uint* alog, device const uint* dt, device float* q,
                        device float* k, device float* v, device float* beta, device float* g,
                        constant uint2& p, uint h [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint d=p.x, src=(h/32)*64*d, key=src+(h%32/2)*d;
    float2 sq=0;
    for (uint j=lane;j<d;j+=32) {
        float2 f=float2(conv[key+j],conv[key+16*d+j]);
        sq+=f*f;
    }
    float2 inv=rsqrt(simd_sum(sq)+1e-6f);
    inv.x*=rsqrt(float(d));
    for (uint j=lane;j<d;j+=32) {
        q[h*d+j]=conv[key+j]*inv.x;
        k[h*d+j]=conv[key+16*d+j]*inv.y;
        v[h*d+j]=conv[src+(32+h%32)*d+j];
    }
    if (!lane) {
        float z=a[h]+scalar(dt,h%32,p.y);
        g[h]=-exp(scalar(alog,h%32,p.y))*(max(z,0.f)+(z < -14.f ? exp(z) : log(1.f+exp(-abs(z)))));
        beta[h]=sigmoid(b[h]);
    }
}

// Key rows x value columns. One simdgroup keeps four adjacent columns
// resident across a causal micro-batch. Read y only after the rank-one update.
template<bool Step>
inline void delta_rule(device const float* q, device const float* k, device const float* v,
                       device const float* beta, device const float* g, device float4* state,
                       device float4* y, device const float4* prompt, constant uint4& p, uint2 id, uint lane) {
    uint d=p.x, h=id.y, col=id.x, stride=32*d*d/4;
    uint at=(h*d+lane)*(d/4)+col;
    device const float4* previous=p.w==0xffffffffu ? prompt : state+p.w*stride;
    float4 s[4];
    for (uint j=0;j<4;++j) s[j]=lane+j*32<d ? previous[at+j*8*d] : float4(0);
    for (uint t=0;t<(Step ? 1 : p.y);++t) {
        uint head=t*32+h;
        float decay=exp(g[head]);
        float4 pred=0;
        for (uint j=0;j<4;++j) if (lane+j*32<d) {
            s[j]*=decay;
            pred+=k[head*d+lane+j*32]*s[j];
        }
        uint dst=head*(d/4)+col;
        float4 delta=beta[head]*(((device const float4*)v)[dst]-simd_sum(pred));
        float4 z=0;
        for (uint j=0;j<4;++j) if (lane+j*32<d) {
            uint w=head*d+lane+j*32;
            s[j]+=k[w]*delta;
            z+=q[w]*s[j];
            if (p.z && t+1<p.y) state[(t+1)*stride+at+j*8*d]=s[j];
        }
        z=simd_sum(z);
        if (!lane) y[dst]=z;
    }
    for (uint j=0;j<4;++j) if (lane+j*32<d) state[at+j*8*d]=s[j];
}
#define DELTA(NAME,STEP) \
kernel void NAME(device const float* q, device const float* k, device const float* v, \
                 device const float* beta, device const float* g, device float4* state, \
                 device float4* y, device const float4* prompt, constant uint4& p, \
                 uint2 id [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    delta_rule<STEP>(q,k,v,beta,g,state,y,prompt,p,id,lane); \
}
DELTA(gated_deltanet_step,true)
DELTA(gated_deltanet_prefill,false)
#undef DELTA

// First and only PLE ordinal is zero. The generator adds gamma after the
// seed offset as well. Unsigned long preserves both wrap and logical shifts.
inline ulong ple_multiplier(uint j, uint vocab) {
    ulong x=1234ul+(ulong(j)+2ul)*0x9E3779B97F4A7C15ul;
    x=(x^(x>>30))*0xBF58476D1CE4E5B9ul;
    x=(x^(x>>27))*0x94D049BB133111EBul;
    ulong bound=0x7ffffffffffffffful/ulong(vocab)/2ul;
    return 2ul*((x^(x>>31))%bound)+1ul;
}
kernel void ple_hash(device const uint* ids, device const ulong* sizes, device const ulong* offsets,
                     device ulong* rows, device ulong* history, constant uint4& p,
                     uint h [[thread_position_in_grid]]) {
    ulong m0=ple_multiplier(0,p.x), m1=ple_multiplier(1,p.x), m2=ple_multiplier(2,p.x);
    uint slot=p.w>>1;
    ulong older=history[2*slot], prev=history[2*slot+1];
    // One SIMD group owns the two history IDs. Publish only after all lanes
    // have loaded the old pair.
    simdgroup_barrier(mem_flags::mem_device);
    for (uint t=0;t<p.z;++t) {
        ulong id=ids[t], b=(id*m0)^(prev*m1);
        ulong key=h<8 ? b : b^((prev==p.y ? ulong(p.y) : older)*m2);
        if (h<16) rows[t*16+h]=offsets[h]+key%sizes[h];
        older=prev;
        prev=id;
        if (!h && (p.w & 1u) && t+1<p.z) {
            history[2*t+2]=older;
            history[2*t+3]=prev;
        }
    }
    if (!h) { history[0]=older; history[1]=prev; }
}

kernel void ple_decode(device const uchar* staged, device const uint* valid, device float* x,
                       constant uint4& p, uint i [[thread_position_in_grid]]) {
    if (!*valid) return;
    uint j=i%p.x;
    device const uchar* row=staged+(i/p.x)*p.y;
    if (p.z>=8) x[p.w+i]=scalar((device const uint*)row,j,p.z);
    else {
        int q;
        if (p.z==6) q=int(((device const char*)row)[16+j]);
        else q=int(((row[16+j/2] >> (4*(j%2))) & 15)^8)-8;
        x[p.w+i]=float(((device const half*)row)[j/16])*float(q);
    }
}

kernel void ple_gate(device const float* key, device const float* query, device const float* value,
                     device float* gate, device float* z, constant uint& h,
                     uint s [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float d=0;
    for (uint j=lane;j<h;j+=32) d+=key[s*h+j]*query[s*h+j];
    d=simd_sum(d)*rsqrt(float(h));
    float f=sigmoid(sign(d)*sqrt(max(abs(d),1e-6f)));
    if (!lane) gate[s]=f;
    for (uint j=lane;j<h;j+=32) z[s*h+j]=value[s/4*h+j]*f;
}
kernel void ple_layer1_inject(device const float* x, device const float* z, device const float* conv,
                              device float* branch, device float* out,
                              uint i [[thread_position_in_grid]]) {
    float a=z[i]+conv[i];
    branch[i]=a;
    out[i]=x[i]+a;
}

// Interleave axes, not channel pairs. Mini [2,1,1] and full [11,11,10]
// both pick T,H,W cyclically through the final (possibly partial) triplet.
kernel void mrope_angles(device const uint* positions, device float* angles, constant uint& r,
                         uint2 i [[thread_position_in_grid]]) {
    uint j=i.x, dst=i.y*r+j;
    float phi=float(positions[3*i.y+j%3])/precise::pow(1.e7f,float(2*j)/r);
    angles[dst]=precise::cos(phi);
    angles[dst+r/2]=precise::sin(phi);
}

// Carry the unfinished raw keys and their original angles across calls.
kernel void index_append(device const float* qk, device const float* angles, device const float* tail,
                         device float* candidates, device float* raw, constant uint4& p,
                         uint2 i [[thread_position_in_grid]]) {
    uint d=p.x, r=p.y, j=i.x, n=i.y, k=n*(d+r)+j;
    if (n<p.z) { candidates[k]=tail[k]; return; }
    uint t=n-p.z;
    if (j<d) {
        float f=qk[t*5*d+4*d+j];
        if (p.w) raw[t*d+j]=f;
        candidates[k]=f;
    } else candidates[k]=angles[t*r+j-d];
}

kernel void index_tail(device const float* candidates, device float* state, constant uint4& p,
                       uint2 i [[thread_position_in_grid]]) {
    uint used=i.y+1;
    if (!p.w && used<p.z) return;
    uint n=p.y+used, slot=used==p.z ? 0 : used;
    state[slot*3*p.x+i.x]=i.x<(n%4)*p.x ? candidates[(n/4)*4*p.x+i.x] : 0;
}

struct Rotary { uint dim, rotary, heads, stride, codec, flags, mode, narrow; };
// mode 1 splits q/gate *inside* each head. Mode 2 pools four raw keys
// before RMSNorm, using the angle row from the first member of the group.
inline float projected(device const float* x, uint j, uint d, uint r, uint mode) {
    if (mode!=2) return x[j];
    uint s=d+r;
    return (x[j]+x[j+s]+x[j+2*s]+x[j+3*s])*.25f;
}
kernel void qsa_norm_rope(device const float* x, device const float* angles, device const uint* w,
                          device float* y, device float* gate, constant Rotary& p,
                          uint h [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint t=h/p.heads, d=p.dim, r=p.rotary, m=r/2;
    x+=t*p.stride+(h%p.heads)*d*(p.mode==1 ? 2 : 1);
    angles=p.mode==2 ? x+d : angles+t*r;
    float sq=0;
    for (uint j=l;j<d;j+=32) {
        float f=projected(x,j,d,r,p.mode);
        sq+=f*f;
    }
    float inv=rsqrt(simd_sum(sq)/d+1e-6f);
    for (uint j=l;j<d;j+=32) {
        float f=projected(x,j,d,r,p.mode)*inv*(float(p.flags&1)+scalar(w,j,p.codec));
        if (j<r) {
            uint k=(j+m)%r;
            float g=projected(x,k,d,r,p.mode)*inv*(float(p.flags&1)+scalar(w,k,p.codec));
            f=f*angles[j%m]+(j<m ? -g : g)*angles[m+j%m];
        }
        store_cache(y,h*d+j,f,p.narrow);
        if (p.mode==1) gate[h*d+j]=sigmoid(x[d+j]);
    }
}

kernel void index_score(device const float* q, device const float* pooled, device float* score,
                        constant uint4& p, uint2 i [[threadgroup_position_in_grid]],
                        uint l [[thread_index_in_simdgroup]]) {
    if (i.x>=(p.z+i.y+1)/4) return;
    uint d=p.x;
    bool narrow=(p.w & 1u)!=0, aligned=(p.w & 2u)!=0;
    float4 v=0;
    q+=i.y*4*d;
    if (aligned && (d & 127u)==0) {
        device const float4* q0=(device const float4*)q;
        device const float4* q1=q0+(d>>2);
        device const float4* q2=q1+(d>>2);
        device const float4* q3=q2+(d>>2);
        for (uint j=l;j<(d>>2);j+=32) {
            float4 pk=load_cache4(pooled,i.x*(d>>2)+j,narrow);
            v+=float4(dot(q0[j],pk),dot(q1[j],pk),dot(q2[j],pk),dot(q3[j],pk));
        }
    } else {
        for (uint j=l;j<d;j+=32)
            v+=float4(q[j],q[d+j],q[2*d+j],q[3*d+j])*load_cache(pooled,i.x*d+j,narrow);
    }
    v=max(simd_sum(v),0.f);
    if (!l) score[i.y*p.y+i.x]=dot(v,float4(1))*rsqrt(float(d));
}

inline bool better(float a, uint ia, float b, uint ib) {
    return a>b || (a==b && ia<ib);
}
// A 1024-element bitonic sort retains 512 winners between tiles. Memory
// stays fixed as context grows. Stable ties favor earlier group ranks.
kernel void index_topk(device const float* scores, device int* selected, constant uint4& p,
                       uint t [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]],
                       uint threads [[threads_per_threadgroup]]) {
    threadgroup float values[1024];
    threadgroup uint ids[1024];
    uint n=p.x+t+1, count=n/4, k=p.y/4;
    scores+=t*p.z;
    selected+=t*(p.y+3);
    // All blocks fit. The online softmax still needs score order for
    // bitwise parity. Rank each block directly, with ascending IDs on ties.
    if (count<=k) {
        for (uint i=l;i<count;i+=threads) values[i]=scores[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=l;i<count;i+=threads) {
            float score=values[i];
            uint rank=0;
            for (uint j=0;j<count;++j) rank+=better(values[j],j,score,i);
            for (uint j=0;j<4;++j) selected[4*rank+j]=int(4*i+j);
        }
        for (uint i=4*count+l;i<p.y;i+=threads) selected[i]=-1;
        if (l<3) selected[p.y+l]=l<n%4 ? int(4*count+l) : -1;
        return;
    }
    for (uint i=l;i<k;i+=threads) { values[i]=-1; ids[i]=0xffffffffu; }
    for (uint base=0;base<count;base+=k) {
        for (uint i=l;i<k;i+=threads) {
            ids[k+i]=base+i;
            values[k+i]=base+i<count ? scores[base+i] : -1.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint size=2;size<=2*k;size*=2) {
            for (uint dist=size/2;dist;dist/=2) {
                for (uint i=l;i<k;i+=threads) {
                    uint a=2*(i/dist)*dist+i%dist, b=a+dist;
                    float va=values[a], vb=values[b];
                    uint ia=ids[a], ib=ids[b];
                    if (better(vb,ib,va,ia) != bool(a&size)) {
                        values[a]=vb; ids[a]=ib;
                        values[b]=va; ids[b]=ia;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    for (uint i=l;i<p.y;i+=threads)
        selected[i]=i/4<count ? int(4*ids[i/4]+i%4) : -1;
    if (l<3) selected[p.y+l]=l<n%4 ? int(4*count+l) : -1;
}

// Partition the sparse gather across simdgroups, then merge normalized
// partial sums in the same online-softmax domain. No attention matrix.
kernel void qsa_indexer_and_attn(device const float* q, device const float* gate,
                                 device const float* keys, device const float* vals,
                                 device const int* selected, device float* attended,
                                 device float* gated, constant uint4& p,
                                 uint h [[threadgroup_position_in_grid]],
                                 uint l [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup float partial[8*256];
    threadgroup float mx[8], den[8];
    uint d=p.x, slots=p.y+3, groups=p.z;
    bool narrow=(p.w & 1u)!=0, aligned=(p.w & 2u)!=0;
    selected+=h/16*slots;
    float hi=-FLT_MAX, sum=0;
    if (aligned && d==256) {
        device const float4* q4=(device const float4*)q;
        uint qvBase=h*64;
        float4 qv0=q4[qvBase+l], qv1=q4[qvBase+32+l];
        float4 z0=0, z1=0;
        for (uint i=sg;i<slots;i+=groups) {
            int token=selected[i];
            if (token<0) continue;
            uint k=(uint(token)*2+h%16/8)*64+l;
            float4 k0=load_cache4(keys,k,narrow), k1=load_cache4(keys,k+32,narrow);
            float4 v0=load_cache4(vals,k,narrow), v1=load_cache4(vals,k+32,narrow);
            float a=dot(qv0,k0)+dot(qv1,k1);
            a=simd_sum(a)*rsqrt(256.f);
            float next=max(a,hi), f=exp(hi-next), w=exp(a-next);
            sum=sum*f+w;
            z0=z0*f+w*v0;
            z1=z1*f+w*v1;
            hi=next;
        }
        if (!l) { mx[sg]=hi; den[sg]=sum; }
        threadgroup float4* part=(threadgroup float4*)partial;
        part[sg*64+l]=z0;
        part[sg*64+32+l]=z1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg) return;
        float peak=simd_max(l<groups ? mx[l] : -FLT_MAX);
        float total=0;
        z0=z1=0;
        for (uint s=0;s<groups;++s) {
            float factor=exp(mx[s]-peak);
            total+=factor*den[s];
            z0+=part[s*64+l]*factor;
            z1+=part[s*64+32+l]*factor;
        }
        float4 u0=z0/total, u1=z1/total;
        ((device float4*)attended)[qvBase+l]=u0;
        ((device float4*)attended)[qvBase+32+l]=u1;
        ((device float4*)gated)[qvBase+l]=u0*((device const float4*)gate)[qvBase+l];
        ((device float4*)gated)[qvBase+32+l]=u1*((device const float4*)gate)[qvBase+32+l];
    } else {
        float z[8]={0};
        for (uint i=sg;i<slots;i+=groups) {
            int token=selected[i];
            if (token<0) continue;
            uint k=(uint(token)*2+h%16/8)*d;
            float a=0;
            for (uint j=0;j<d/32;++j) a+=q[h*d+32*j+l]*load_cache(keys,k+32*j+l,narrow);
            a=simd_sum(a)*rsqrt(float(d));
            float next=max(a,hi), f=exp(hi-next), w=exp(a-next);
            sum=sum*f+w;
            for (uint j=0;j<d/32;++j) z[j]=z[j]*f+w*load_cache(vals,k+32*j+l,narrow);
            hi=next;
        }
        if (!l) { mx[sg]=hi; den[sg]=sum; }
        for (uint j=0;j<d/32;++j) partial[sg*d+32*j+l]=z[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg) return;
        float peak=simd_max(l<groups ? mx[l] : -FLT_MAX);
        float total=0;
        for (uint j=0;j<d/32;++j) z[j]=0;
        for (uint s=0;s<groups;++s) {
            float factor=exp(mx[s]-peak);
            total+=factor*den[s];
            for (uint j=0;j<d/32;++j) z[j]+=partial[s*d+32*j+l]*factor;
        }
        for (uint j=0;j<d/32;++j) {
            uint dst=h*d+32*j+l;
            float u=z[j]/total;
            attended[dst]=u;
            gated[dst]=u*gate[dst];
        }
    }
}

// Bitwise copies for slot restoration, draft bookmarks and feedback rebasing.
kernel void checkpoint_copy(device const uint* src, device uint* dst,
                            uint i [[thread_position_in_grid]]) { dst[i]=src[i]; }
