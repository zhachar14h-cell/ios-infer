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
constexpr bool is_affine(uint c) {
    return c == 3u || c == 4u || c == 5u || c == 10u || c == 11u;
}
inline uint row_words(uint c, uint n) {
    if (c == 3) return n / 64 * 5;
    if (c == 4) return n / 64 * 7;
    if (c == 5) return ((n+127)/128) * 17;
    if (c == 10) return n / 64 * 13;
    if (c == 11) return n / 64 * 17;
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
    atomic_uint activeExperts;
    uint pad;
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
    uint activeBatch;
    uint budgetCharge;
    uint budgetSaved;
    uint reserved;
};
struct ProbeMapParams {
    uint batch, experts, includeShared, gateGroups, downGroups, pinned, budgetLimit, budgetUsed;
};
struct ProbeBudgetOut {
    uint activeBatch;
    uint charge;
    uint saved;
};
inline ProbeBudgetOut probe_spec_budget(device const Expert* table, threadgroup const uint* sIds,
                                         uint batch, uint experts, uint budgetLimit, uint budgetUsed, uint lane) {
    if (budgetLimit == 0u || batch <= 1u) return {batch, 0u, 0u};
    uint seen[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint cold = 0u, keep = 1u, charge = 0u;
    for (uint row = 0; row < batch; ++row) {
        uint e = lane < 8u ? sIds[row * 8u + lane] : experts;
        // Inactive routes carry UINT_MAX. Keep every lane in the shuffles.
        uint isCold = 0u;
        if (e < experts) isCold = uint(table[e].gate == nullptr);
        // All lanes shuffle. Only lane zero counts first appearances after row zero.
        for (uint k = 0; k < 8u; ++k) {
            uint ek = simd_shuffle(e, k);
            uint ck = simd_shuffle(isCold, k);
            if (!lane && ek < experts) {
                uint w = ek >> 5, bit = 1u << (ek & 31u);
                if (row != 0u && !(seen[w] & bit) && ck != 0u) ++cold;
                seen[w] |= bit;
            }
        }
        if (!lane && ulong(budgetUsed) + ulong(cold) <= ulong(budgetLimit)) {
            keep = row + 1u;
            charge = cold;
        }
    }
    uint activeBatch = simd_broadcast(keep, 0u);
    return {activeBatch, charge, cold - charge};
}

// Each word covers one 32-expert chunk. Only kept rows contribute to the mask.
inline void probe_presence(threadgroup const uint* sIds, uint activeBatch, uint experts, uint lane,
                           thread uint* present) {
    uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    uint m4 = 0u, m5 = 0u, m6 = 0u, m7 = 0u;
    for (uint j = lane; j < activeBatch * 8u; j += 32u) {
        uint e = sIds[j];
        if (e >= experts) continue;
        uint w = e >> 5, bit = 1u << (e & 31u);
        m0 |= w == 0u ? bit : 0u;
        m1 |= w == 1u ? bit : 0u;
        m2 |= w == 2u ? bit : 0u;
        m3 |= w == 3u ? bit : 0u;
        m4 |= w == 4u ? bit : 0u;
        m5 |= w == 5u ? bit : 0u;
        m6 |= w == 6u ? bit : 0u;
        m7 |= w == 7u ? bit : 0u;
    }
    present[0] = simd_or(m0);
    present[1] = simd_or(m1);
    present[2] = simd_or(m2);
    present[3] = simd_or(m3);
    present[4] = simd_or(m4);
    present[5] = simd_or(m5);
    present[6] = simd_or(m6);
    present[7] = simd_or(m7);
}

kernel void moe_probe_hot(device const Expert* table, device const uint* ids,
                          device uint4* out, device ProbeResult* probe,
                          device GpuRouteStats& stats, constant ProbeMapParams& p,
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sIds[128];
    for (uint j = lane; j < p.batch * 8u; j += 32u) sIds[j] = ids[j];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    ProbeBudgetOut bOut = probe_spec_budget(table, sIds, p.batch, p.experts, p.budgetLimit, p.budgetUsed, lane);
    uint activeBatch = bOut.activeBatch;
    uint present[8];
    probe_presence(sIds, activeBatch, p.experts, lane, present);
    uint activeHot = 0, hotRouted = 0, coldRouted = 0;
    uint count = p.experts + uint(p.includeShared != 0u);
    for (uint base = 0; base < count; base += 32u) {
        uint chunk = base >> 5;
        uint mask = chunk < 8u ? present[chunk] : 0u;
        bool chunkHasShared = (p.includeShared != 0u) && (p.experts >= base && p.experts < base + 32u);
        if (!mask && !chunkHasShared) continue;
        uint i = base + lane, used = 0;
        uint2 ranks = 0;
        bool isRouted = i < p.experts;
        bool isShared = i == p.experts && p.includeShared != 0u;
        bool referenced = isRouted && ((mask >> lane) & 1u) != 0u;
        bool hasWeight = (referenced || isShared) && table[i].gate != nullptr;
        if (referenced) {
            for (uint t = 0; t < activeBatch; ++t) {
                uint s = 9u;
                for (uint k = 0; k < 8u; ++k) if (sIds[t * 8u + k] == i) s = k;
                ranks[t >> 3] |= s << (4u * (t & 7u));
                used |= uint(s != 9u) << t;
            }
        } else if (isShared && hasWeight) {
            for (uint t = 0; t < activeBatch; ++t) {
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
        probe->activeBatch = bOut.activeBatch;
        probe->budgetCharge = bOut.charge;
        probe->budgetSaved = bOut.saved;
        probe->reserved = 0u;
        if (p.pinned) stats.pinnedRecords += hotRouted;
    }
}

struct ProbeBucketParams {
    uint batch, experts, includeShared, cap1;
    uint gateGroups1, downGroups1;
    uint gateGroups2, downGroups2;
    uint pinned, budgetLimit, budgetUsed, pad2;
};
kernel void moe_probe_hot_bucketed(device const Expert* table, device const uint* ids,
                                   device uint4* out, device ProbeResult* probe,
                                   device GpuRouteStats& stats,
                                   constant ProbeBucketParams& p,
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sIds[128];
    for (uint j = lane; j < p.batch * 8u; j += 32u) sIds[j] = ids[j];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    ProbeBudgetOut bOut = probe_spec_budget(table, sIds, p.batch, p.experts, p.budgetLimit, p.budgetUsed, lane);
    uint activeBatch = bOut.activeBatch;
    uint present[8];
    probe_presence(sIds, activeBatch, p.experts, lane, present);
    uint active1 = 0, active2 = 0, hotRouted = 0, coldRouted = 0;
    uint count = p.experts + uint(p.includeShared != 0u);
    for (uint base = 0; base < count; base += 32u) {
        uint chunk = base >> 5;
        uint mask = chunk < 8u ? present[chunk] : 0u;
        bool chunkHasShared = (p.includeShared != 0u) && (p.experts >= base && p.experts < base + 32u);
        if (!mask && !chunkHasShared) continue;
        uint i = base + lane, used = 0;
        uint2 ranks = 0;
        bool isRouted = i < p.experts;
        bool isShared = i == p.experts && p.includeShared != 0u;
        bool referenced = isRouted && ((mask >> lane) & 1u) != 0u;
        bool hasWeight = (referenced || isShared) && table[i].gate != nullptr;
        if (referenced) {
            for (uint t = 0; t < activeBatch; ++t) {
                uint s = 9u;
                for (uint k = 0; k < 8u; ++k) if (sIds[t * 8u + k] == i) s = k;
                ranks[t >> 3] |= s << (4u * (t & 7u));
                used |= uint(s != 9u) << t;
            }
        } else if (isShared && hasWeight) {
            for (uint t = 0; t < activeBatch; ++t) {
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
        probe->activeBatch = bOut.activeBatch;
        probe->budgetCharge = bOut.charge;
        probe->budgetSaved = bOut.saved;
        probe->reserved = 0u;
        if (p.pinned) stats.pinnedRecords += hotRouted;
    }
}

struct GroupedProbeResult {
    uint coldCount, hotCount, uniqueCount, totalAssignments;
    uint coldIds[256], hotIds[256];
    ushort expertCounts[256], expertOffsets[256];
};
struct GroupedTile { uint tableIdx, startIdx, count, pad; };
static_assert(sizeof(GroupedProbeResult)==3088 && sizeof(GroupedTile)==16,"grouped expert ABI");
struct GroupedProbeParams {
    uint batch, experts, threshold, tileM, maxGemmTiles, pinned;
    uint gemmGate, gemmDown, smallGate, smallDown;
};

// One lane owns each expert. Scan the eight simdgroup totals as well as
// the per-lane counts so the hot and cold lists stay in expert ID order.
kernel void moe_grouped_sort_probe(device const Expert* table, device const uint* ids,
                                    device uint* sortedPairs, device uint4* map,
                                    device GroupedProbeResult* probe, device GpuRouteStats& stats,
                                    constant GroupedProbeParams& p,
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint cursor[256];
    threadgroup uint4 sums[8];
    threadgroup uint smallSums[8];
    atomic_store_explicit(cursor+tid,0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=tid;j<8u*p.batch;j+=256) {
        uint id=ids[j];
        if (id<p.experts) atomic_fetch_add_explicit(cursor+id,1u,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint count=atomic_load_explicit(cursor+tid,memory_order_relaxed);
    bool hot=count && table[tid].gate!=nullptr;
    uint gemm=hot && count>=p.threshold ? (count+p.tileM-1)/p.tileM : 0;
    uint small=hot && !gemm ? (count+3)/4 : 0;
    uint4 items(count,hot,count && !hot,gemm);
    uint4 prefix=simd_prefix_exclusive_sum(items), block=simd_sum(items);
    uint smallPrefix=simd_prefix_exclusive_sum(small), smallBlock=simd_sum(small);
    if (!lane) {
        sums[sg]=block;
        smallSums[sg]=smallBlock;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=0;i<sg;++i) {
        prefix+=sums[i];
        smallPrefix+=smallSums[i];
    }
    if (tid==255) {
        uint4 totals=prefix+items;
        uint nSmall=smallPrefix+small;
        probe->totalAssignments=totals.x;
        probe->hotCount=totals.y;
        probe->coldCount=totals.z;
        probe->uniqueCount=totals.y+totals.z;
        if (p.pinned) stats.pinnedRecords+=totals.y;
        map[0]=uint4(p.gemmGate,totals.w,1,0);
        map[1]=uint4(p.gemmDown,totals.w,1,0);
        map[2]=uint4(p.smallGate,nSmall,1,0);
        map[3]=uint4(p.smallDown,nSmall,1,0);
    }
    probe->expertCounts[tid]=ushort(count);
    probe->expertOffsets[tid]=ushort(tid<p.experts ? prefix.x : 0u);
    atomic_store_explicit(cursor+tid,prefix.x,memory_order_relaxed);
    if (hot) {
        probe->hotIds[prefix.y]=tid;
        device GroupedTile* tiles=(device GroupedTile*)(map+4);
        tiles+=gemm ? prefix.w : p.maxGemmTiles+smallPrefix;
        uint step=gemm ? p.tileM : 4u;
        for (uint r=0;r<count;r+=step)
            *tiles++=GroupedTile{tid,prefix.x+r,min(step,count-r),0};
    } else if (count) probe->coldIds[prefix.z]=tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=tid;j<8u*p.batch;j+=256) {
        uint id=ids[j];
        if (id<p.experts) {
            uint index=atomic_fetch_add_explicit(cursor+id,1u,memory_order_relaxed);
            sortedPairs[index]=((j>>3)<<4)|(j&7u);
        }
    }
}

// One lane consumes one float4. Four Q2/Q3 lanes (two Q4 lanes) read the
// same low word. No cross-lane dependency between the loads and unpacking.
struct Packed {
    uint header, bits, high;
};
template<uint C>
inline Packed read_word(device const uint* row, uint col) {
    constexpr uint step = C == 3 ? 5 : C == 4 ? 7 : C == 10 ? 13 : 17;
    uint j = col & (C == 5 ? 31 : 15);
    row += (col >> (C == 5 ? 5 : 4))*step;
    if (C == 11) return {row[0], row[1+j], 0};
    if (C == 10) return {row[0], ((device const ushort*)(row+1))[j], ((device const uchar*)(row+9))[j]};
    // Address the byte/halfword within that word directly. This folds
    // the lane-dependent low-bit shifts into the load.
    uint bits = C == 5 ? ((device const ushort*)(row+1))[j]
                       : ((device const uchar*)(row+1))[j];
    return {row[0], bits, C == 4 ? row[5+(j >> 3)] : 0};
}

// For Q2/Q3/Q4 all masked fields fit in the ten-bit FP16 significand. Interpreting
// their bits as a half gives code * 2^-24 exactly on Apple GPU. Widen
// immediately. The inverse factor is folded into the input scaling below.
template<uint C>
inline float4 unpack(Packed w, uint lane) {
    uint bits = w.bits;
    // Q6/Q8 return unscaled integer values. No half subnormal correction.
    if (C == 11) return float4(as_type<uchar4>(bits));
    if (C == 10) {
        uint4 lo = (uint4(bits) >> uint4(0,4,8,12)) & 15u;
        uint4 hi = (uint4(w.high) >> uint4(0,2,4,6)) & 3u;
        return float4(lo | (hi << 4));
    }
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

// Q2/Q3/Q4 keep their scaled codes for the dot. For Q6/Q8, applying the
// bias after the dot can cancel most of the scaled sum, so dequantize
// once per weight vector before reusing it across tokens.
constexpr bool scale_after_dot(uint c) { return c == 3u || c == 4u || c == 5u; }

template<uint C>
inline float4 unpack_for_dot(Packed pk, uint lane, float2 sb) {
    float4 q = unpack<C>(pk, lane);
    if (C == 10 || C == 11) return fma(q, sb.x, sb.y);
    return q;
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
            if (is_affine(C)) packed[r] = (N<=4 || col<nvec) ? read_word<C>(rows[r],col) : Packed{};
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
        if (is_affine(C)) {
            #pragma unroll
            for (uint r=0; r<R; ++r) {
                sb[r]=float2(as_type<half2>(packed[r].header));
                q[r]=unpack_for_dot<C>(packed[r],lane,sb[r]);
            }
        }
        #pragma unroll
        for (uint t=0; t<N; ++t) {
            // Every lane of this threadgroup has the same expert mask.
            if ((N>4 && t>=p.batch) || (Routed && !(mask & (1u<<t)))) continue;
            float4 v = N<=4 ? z[t] : tile[t*tileVec+lane];
            // Q2/Q3/Q4 use one bias sum and power-of-two correction per input,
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
                else if (C==3 || C==4) acc[t][r]=fma(sb[r].y,sx,fma(sb[r].x,sum,acc[t][r]));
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
CODEC(10)
CODEC(11)
#undef CODEC
#undef SMALL
#undef LARGE
#undef TILE
#undef REG
#undef MAT_ARGS

// Keep the rounding residual when folding K blocks in the fast-math library.
inline float2 fold_partial(float s, float comp, float v) {
    float t=precise::fma(1.f,v,s);
    float e=abs(s)>=abs(v) ? precise::fma(1.f,v,precise::fma(-1.f,t,s))
                           : precise::fma(1.f,s,precise::fma(-1.f,t,v));
    return float2(t,precise::fma(1.f,e,comp));
}

// Decode packs four 4-bit token/rank pairs into one word. Prefill has
// 8-bit tokens and keeps the intermediate rows in sorted order instead.
template<uint C, uint Mode, uint R, uint K, bool Grouped=false>
inline void multiply_compact_k(device const float4* x, device float* y,
                               Mat p, device const Expert& e, uint pairs,
                               uint row, uint lane, device const uint* sortedPairs=nullptr) {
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
    uint src[K], dstRow[K];
    #pragma unroll
    for (uint k = 0; k < K; ++k) {
        acc[k] = 0;
        if (Grouped) {
            uint pair=sortedPairs[pairs+k], tok=pair>>4;
            src[k]=(down ? pairs+k : tok)*nvec;
            dstRow[k]=down ? 8u*tok+(pair&15u) : pairs+k;
        } else {
            uint pair=(pairs>>(8u*k))&0xffu, tok=pair&15u;
            dstRow[k]=9u*tok+(pair>>4);
            src[k]=(down ? dstRow[k] : tok)*nvec;
        }
    }
    #pragma unroll 2
    for (uint col = lane; col < nvec; col += 32u) {
        Packed packed[R];
        float4 q[R];
        float2 sb[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            if (is_affine(C)) packed[r] = read_word<C>(rows[r], col);
            else if (C == 9) q[r] = ((device const float4*)rows[r])[col];
            else q[r] = as_type<float4>(uint4(((device const ushort4*)rows[r])[col]) << 16);
        }
        float4 z[K];
        #pragma unroll
        for (uint k = 0; k < K; ++k) z[k] = x[src[k] + col];
        if (is_affine(C)) {
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                sb[r] = float2(as_type<half2>(packed[r].header));
                q[r] = unpack_for_dot<C>(packed[r], lane, sb[r]);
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
                else if (C == 3 || C == 4) acc[k][r] = fma(sb[r].y, sx, fma(sb[r].x, sum, acc[k][r]));
                else acc[k][r] += sum;
            }
        }
    }
    #pragma unroll
    for (uint k = 0; k < K; ++k) {
        auto sum = simd_sum(acc[k]);
        if (lane || row >= p.rows) continue;
        uint dst = dstRow[k] * p.outStride + p.first + row;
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
COMPACT_CODEC(10)
COMPACT_CODEC(11)
#undef COMPACT_CODEC
#undef COMPACT_ARGS

template<uint C, uint Mode>
inline void grouped_moe_small(device const float4* x, device float* y, device const Expert* table,
                              device const GroupedTile* tiles, device const uint* sortedPairs,
                              Mat p, uint2 g, uint tid, uint threads) {
    GroupedTile tile=tiles[g.y];
    device const Expert& e=table[tile.tableIdx];
    if (e.valid && !*e.valid) return;
    uint row=((g.x*threads+tid)>>5)*(Mode==1 ? 2u : 4u);
    switch (tile.count) {
#define GROUPED_COUNT(K) case K: multiply_compact_k<C,Mode,4,K,true>( \
        x,y,p,e,tile.startIdx,row,tid&31u,sortedPairs); break
        GROUPED_COUNT(1);
        GROUPED_COUNT(2);
        GROUPED_COUNT(3);
        GROUPED_COUNT(4);
#undef GROUPED_COUNT
    }
}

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
    if (is_affine(C)) {
        Packed pk = read_word<C>(wrow, col);
        float2 sb = float2(as_type<half2>(pk.header));
        float4 q = unpack_for_dot<C>(pk, lane, sb);
        if (scale_after_dot(C)) return fma(sb.y, sx, sb.x * dot(q, v));
        return dot(q, v);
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
            if (is_affine(C)) packed[r] = read_word<C>(rows[r], col);
            else if (C == 9) q[r] = ((device const float4*)rows[r])[col];
            else q[r] = as_type<float4>(uint4(((device const ushort4*)rows[r])[col]) << 16);
        }
        float4 z[4];
        #pragma unroll
        for (uint t = 0; t < 4; ++t)
            if (Full4 || t < count) z[t] = x[ulong(t0 + t) * nvec + col];
        if (is_affine(C)) {
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                sb[r] = float2(as_type<half2>(packed[r].header));
                q[r] = unpack_for_dot<C>(packed[r], lane, sb[r]);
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
                else if (C == 3 || C == 4) acc[t][r] = fma(sb[r].y, sx, fma(sb[r].x, sum, acc[t][r]));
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
WIDE_K_CODEC(10)
WIDE_K_CODEC(11)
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
MULTI_CODEC(10)
MULTI_CODEC(11)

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
        case 10: multiply<10, N, 0, R>(s.w, x, s.y, p, nullptr, nullptr, nullptr, uint2(localGroup, 0), tid, threads.x); break; \
        case 11: multiply<11, N, 0, R>(s.w, x, s.y, p, nullptr, nullptr, nullptr, uint2(localGroup, 0), tid, threads.x); break; \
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
        case 10: multiply<10, N, 0, 2>(s.w, x, s.y, p, nullptr, nullptr, tile, uint2(localGroup, 0), tid, threads.x); break; \
        case 11: multiply<11, N, 0, 2>(s.w, x, s.y, p, nullptr, nullptr, tile, uint2(localGroup, 0), tid, threads.x); break; \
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
        case 10: mat_row_hoist_impl<10>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
        case 11: mat_row_hoist_impl<11>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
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
        case 10: mat_b4_impl<10, 2>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
        case 11: mat_b4_impl<11, 2>(s.w, x, s.y, p, uint2(localGroup, g.y), tid, threads.x); break;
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
                if (is_affine(C)) packed[r] = read_word<C>(rows[r], col);
                else if (C == 9) q[r] = ((device const float4*)rows[r])[col];
                else q[r] = as_type<float4>(uint4(((device const ushort4*)rows[r])[col]) << 16);
            }
            float4 v = x[col];
            if (is_affine(C)) {
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    sb[r] = float2(as_type<half2>(packed[r].header));
                    q[r] = unpack_for_dot<C>(packed[r], lane, sb[r]);
                }
            }
            float sx = (v.x + v.y) + (v.z + v.w);
            if (C == 3 || C == 4) v *= float4(0x1p24f, 0x1p22f, 0x1p20f, 0x1p18f);
            if (C == 5) v *= float4(0x1p24f, 0x1p20f, 0x1p24f, 0x1p20f);
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                float sum = dot(q[r], v);
                if (C == 5) acc[r] += fma(sb[r].y, sx, sb[r].x * sum);
                else if (C == 3 || C == 4) acc[r] = fma(sb[r].y, sx, fma(sb[r].x, sum, acc[r]));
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
                    if (is_affine(C)) packed[r] = read_word<C>(rows[r], col);
                    else if (C == 9) q[r] = ((device const float4*)rows[r])[col];
                    else q[r] = as_type<float4>(uint4(((device const ushort4*)rows[r])[col]) << 16);
                }
            }
            float4 v = x[col];
            if (is_affine(C)) {
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    if (valid & (1u << r)) {
                        sb[r] = float2(as_type<half2>(packed[r].header));
                        q[r] = unpack_for_dot<C>(packed[r], lane, sb[r]);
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
                    else if (C == 3 || C == 4) acc[r] = fma(sb[r].y, sx, fma(sb[r].x, sum, acc[r]));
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
MAT_ROWS(10)
MAT_ROWS(11)
#undef MAT_ROWS

struct DenseGemmParams { uint M, N, K, hasBias, outStride, first, mode, pad; };

// Dense views only require word alignment. Each K tile starts on a multiple
// of 32, so the eight consecutive vectors share one affine header.
template<uint C>
inline float4 dense_weight4(device const uint* weights, uint n, uint K, uint k0, uint j) {
    if (C==10 || C==11) {
        Packed pk = read_word<C>(weights+ulong(n)*row_words(C,K),(k0>>2)+j);
        float2 sb = float2(as_type<half2>(pk.header));
        return fma(unpack<C>(pk,0),sb.x,sb.y);
    }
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
    constexpr uint kahanBlock=128u;
    float2 folded=0;
    for (uint start=0;start<p.K;start+=kahanBlock) {
        float block=0;
        for (uint k=start;k<min(p.K,start+kahanBlock);k+=4)
            block+=dot(float4(x[k>>2]),dense_weight4<C>(weights,n,p.K,k,0));
        folded=fold_partial(folded.x,folded.y,block);
    }
    float sum=precise::fma(1.f,folded.y,folded.x);
    y[ulong(m)*p.outStride+p.first+n]=apply_epilogue(p.hasBias ? sum+bias[n] : sum,p.mode);
}

// Preserve the rounding residual even in the fast-math library. Each
// thread owns the same strided output elements across all K blocks.
template<uint Count>
inline void fold_block(threadgroup const float* tile, uint tid,
                       thread float* sumReg, thread float* compReg) {
    #pragma unroll
    for (uint i=0;i<Count;++i) {
        float2 folded=fold_partial(sumReg[i],compReg[i],tile[i*128u+tid]);
        sumReg[i]=folded.x;
        compReg[i]=folded.y;
    }
}

// Four simdgroups cover a 32x64 output tile. Each owns 2x4 matrices of
// size 8x8 and reuses both operands over its complete 16x32 subtile.
template<uint C>
inline void dense_sg(device const uint* weights, device const packed_float4* x,
                     device float* y, device const float* bias, constant DenseGemmParams& p,
                     uint2 group, uint tid, uint sg, threadgroup float* As, threadgroup float* BsT) {
    uint m0=group.y*32, n0=group.x*64;
    uint sm=(sg>>1)*16, sn=(sg&1u)*32;
    constexpr uint kahanBlock=128u;
    const bool compensate=p.K>kahanBlock;
    float sumReg[16]={}, compReg[16]={};
    bool direct=!compensate && !p.hasBias && p.mode==0u && p.outStride==p.N && p.first==0u &&
                p.M-m0>=32 && p.N-n0>=64;
    for (ulong kBlk=0;kBlk<p.K;kBlk+=kahanBlock) {
        simdgroup_float8x8 acc[2][4];
        #pragma unroll
        for (uint r=0;r<2;++r)
            #pragma unroll
            for (uint c=0;c<4;++c) acc[r][c]=simdgroup_float8x8(0.f);

        uint j=tid%8;
        for (ulong k0=kBlk;k0<min(ulong(p.K),kBlk+kahanBlock);k0+=32) {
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (compensate) {
            fold_block<16>(BsT,tid,sumReg,compReg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    uint gn=n0+(tid&63u);
    if (gn>=p.N) return;
    float add=p.hasBias ? bias[gn] : 0.f;
    #pragma unroll
    for (uint i=0;i<16;++i) {
        uint gm=m0+(i*128u+tid)/64u;
        if (gm<p.M) {
            float val=compensate ? precise::fma(1.f,compReg[i],sumReg[i]) : BsT[i*128u+tid];
            y[ulong(gm)*p.outStride+p.first+gn]=apply_epilogue(val+add,p.mode);
        }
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
DENSE_PAIR(dense_gemm_scalar_q6_5,dense_gemm_sg_q6_5,10)
DENSE_PAIR(dense_gemm_scalar_q8_5,dense_gemm_sg_q8_5,11)
#undef DENSE_PAIR
#undef DENSE_ARGS

template<uint C>
inline float4 grouped_weight4(device const uint* w, uint n, uint width, uint k0, uint j) {
    if (C==3 || C==4) {
        uint col=(k0>>2)+j;
        Packed v=read_word<C>(w+ulong(n)*row_words(C,width),col);
        uint4 codes=(uint4(v.bits)>>uint4(0,2,4,6))&3u;
        if (C==4) {
            uint hi=v.high>>((col&7u)*4);
            codes|=((uint4(hi)>>uint4(0,1,2,3))&1u)<<2;
        }
        float2 sb=float2(as_type<half2>(v.header));
        return fma(float4(codes),sb.x,sb.y);
    } else return dense_weight4<C>(w,n,width,k0,j);
}

// Both projections use the same 64 staged weight rows. Gate/Up splits
// them into two 32-column matrices, Down keeps the full 64 columns.
// Four simdgroups form a 1x4 or 2x2 grid of 16-row subtiles.
template<uint C, uint TileM, bool GateUp>
inline void grouped_moe_gemm(device const float4* x, device float* y, device const Expert* table,
                             device const GroupedTile* tiles, device const uint* sortedPairs,
                             Mat p, uint2 g, uint tid, uint sg, threadgroup float* As,
                             threadgroup float* BsT, threadgroup uint* tgPair) {
    GroupedTile tile=tiles[g.y];
    device const Expert& e=table[tile.tableIdx];
    if (e.valid && !*e.valid) return;
    constexpr uint N=GateUp ? 32 : 64;
    constexpr uint ColBlocks=TileM/8; // per simdgroup, including both gate and up
    constexpr uint Span=GateUp ? ColBlocks/2 : ColBlocks;
    uint n0=g.x*N;
    uint sm=TileM==16 ? 0 : (sg>>1)*16;
    uint sn=(TileM==16 ? sg : sg&1u)*8*Span;
    if (GateUp) {
        if (tid<tile.count) tgPair[tid]=sortedPairs[tile.startIdx+tid]>>4;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    constexpr uint Count=TileM*64/128;
    constexpr uint kahanBlock=128u;
    const bool compensate=p.width>kahanBlock;
    float sumReg[Count]={}, compReg[Count]={};
    for (uint kBlk=0;kBlk<p.width;kBlk+=kahanBlock) {
        simdgroup_float8x8 acc[2][ColBlocks];
        #pragma unroll
        for (uint r=0;r<2;++r)
            #pragma unroll
            for (uint c=0;c<ColBlocks;++c) acc[r][c]=simdgroup_float8x8(0.f);

        uint j=tid%8;
        for (uint k0=kBlk;k0<min(p.width,kBlk+kahanBlock);k0+=32) {
            bool validK=k0+4*j<p.width;
            #pragma unroll
            for (uint r=tid/8;r<TileM;r+=16) {
                float4 a=0;
                if (r<tile.count && validK) {
                    uint src=GateUp ? tgPair[r] : tile.startIdx+r;
                    a=x[src*(p.width/4)+(k0>>2)+j];
                }
                ((threadgroup float4*)As)[r*8+j]=a;
            }
            if (C==3) {
                // Two lanes cover one row of this K tile. Each word holds
                // sixteen consecutive codes in the affine 64-weight group.
                uint c=tid>>1, halfWord=tid&1u, n=n0+c%N;
                float2 sb=0;
                uint bits=0;
                if (n<p.rows) {
                    device const uint* w=GateUp ? (c<32 ? e.gate : e.up) : e.down;
                    device const uint* block=w+ulong(n)*row_words(3,p.width)+(k0>>6)*5u;
                    sb=float2(as_type<half2>(block[0]));
                    bits=block[1u+((k0>>4)&3u)+halfWord];
                }
                #pragma unroll
                for (uint qIdx=0;qIdx<16;++qIdx) {
                    uint q=(bits>>(2u*qIdx))&3u;
                    BsT[(halfWord*16u+qIdx)*64u+c]=fma(float(q),sb.x,sb.y);
                }
            } else if (C==5) {
                // Four lanes stage 32 weights from consecutive words in a 128-value group.
                uint word=tid&3u;
                #pragma unroll
                for (uint c=tid>>2;c<64;c+=32) {
                    uint n=n0+c%N;
                    float2 sb=0;
                    uint bits=0;
                    if (n<p.rows) {
                        device const uint* w=GateUp ? (c<32 ? e.gate : e.up) : e.down;
                        device const uint* block=w+ulong(n)*row_words(5,p.width)+(k0>>7)*17u;
                        sb=float2(as_type<half2>(block[0]));
                        bits=block[1u+((k0>>3)&15u)+word];
                    }
                    #pragma unroll
                    for (uint q=0;q<8;++q)
                        BsT[(8u*word+q)*64u+c]=fma(float((bits>>(4u*q))&15u),sb.x,sb.y);
                }
            } else {
                #pragma unroll
                for (uint c=tid/8;c<64;c+=16) {
                    uint n=n0+c%N;
                    device const uint* w=GateUp ? (c<32 ? e.gate : e.up) : e.down;
                    float4 b=0;
                    if (n<p.rows && validK) b=grouped_weight4<C>(w,n,p.width,k0,j);
                    #pragma unroll
                    for (uint t=0;t<4;++t) BsT[(4*j+t)*64+c]=b[t];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k=0;k<32;k+=8) {
                simdgroup_float8x8 a[2], b[ColBlocks];
                #pragma unroll
                for (uint r=0;r<2;++r) simdgroup_load(a[r],As+(sm+8*r)*32+k,32);
                #pragma unroll
                for (uint c=0;c<ColBlocks;++c) {
                    uint col=sn+8*(c%Span)+32*(c/Span);
                    simdgroup_load(b[c],BsT+k*64+col,64);
                }
                #pragma unroll
                for (uint r=0;r<2;++r)
                    #pragma unroll
                    for (uint c=0;c<ColBlocks;++c)
                        simdgroup_multiply_accumulate(acc[r][c],a[r],b[c],acc[r][c]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint r=0;r<2;++r)
            #pragma unroll
            for (uint c=0;c<ColBlocks;++c) {
                uint col=sn+8*(c%Span)+32*(c/Span);
                simdgroup_store(acc[r][c],BsT+(sm+8*r)*64+col,64);
            }
        if (!GateUp && !kBlk && tid<tile.count) tgPair[tid]=sortedPairs[tile.startIdx+tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (compensate) {
            fold_block<Count>(BsT,tid,sumReg,compReg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (compensate) {
        #pragma unroll
        for (uint i=0;i<Count;++i) {
            uint idx=i*128u+tid;
            float val=precise::fma(1.f,compReg[i],sumReg[i]);
            if (GateUp) BsT[idx]=val;
            else {
                uint r=idx/64, col=n0+idx%64;
                if (r<tile.count && col<p.rows) {
                    uint pair=tgPair[r];
                    y[(8u*(pair>>4)+(pair&15u))*p.rows+col]=val;
                }
            }
        }
        if (!GateUp) return;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint c=tid%N;
    if (n0+c>=p.rows) return;
    for (uint r=tid/N;r<tile.count;r+=128/N) {
        float v=BsT[r*64+c];
        uint dst=tile.startIdx+r;
        if (GateUp) v=silu(v)*BsT[r*64+32+c];
        else dst=8u*(tgPair[r]>>4)+(tgPair[r]&15u);
        y[dst*p.rows+n0+c]=v;
    }
}

#define GROUPED_ARGS device const float4* x, device float* y, device const Expert* table, \
                     device const GroupedTile* tiles, device const uint* sortedPairs, constant Mat& p, \
                     uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
#define GROUPED_SMALL(NAME,C,MODE) \
kernel void NAME##C(GROUPED_ARGS, uint2 threads [[threads_per_threadgroup]]) { \
    grouped_moe_small<C,MODE>(x,y,table,tiles,sortedPairs,p,g,tid,threads.x); \
}
#define GROUPED_GEMM(NAME,M,C,GU) \
kernel void NAME##M##_##C(GROUPED_ARGS, uint sg [[simdgroup_index_in_threadgroup]]) { \
    alignas(16) threadgroup float As[M*32]; \
    threadgroup float BsT[32*64]; \
    threadgroup uint tgPair[M]; \
    grouped_moe_gemm<C,M,GU>(x,y,table,tiles,sortedPairs,p,g,tid,sg,As,BsT,tgPair); \
}
#define GROUPED_CODEC(C) \
    GROUPED_GEMM(grouped_moe_gemm_gate_up_,16,C,true) \
    GROUPED_GEMM(grouped_moe_gemm_gate_up_,32,C,true) \
    GROUPED_GEMM(grouped_moe_gemm_down_,16,C,false) \
    GROUPED_GEMM(grouped_moe_gemm_down_,32,C,false) \
    GROUPED_SMALL(grouped_moe_small_gate_up_,C,1) \
    GROUPED_SMALL(grouped_moe_small_down_,C,2)
GROUPED_CODEC(3)
GROUPED_CODEC(4)
GROUPED_CODEC(5)
GROUPED_CODEC(8)
GROUPED_CODEC(9)
GROUPED_CODEC(10)
GROUPED_CODEC(11)
#undef GROUPED_GEMM
#undef GROUPED_CODEC
#undef GROUPED_SMALL
#undef GROUPED_ARGS

inline float decode_embed_col(device const uint* r, uint col, uint c) {
    if (!is_affine(c)) return scalar(r, col, c);
    uint n = c == 5u ? 128u : 64u, j = col % n;
    r += (col / n) * (c == 3u ? 5u : c == 4u ? 7u : c == 10u ? 13u : 17u);
    uint q = c == 11u ? uint(((device const uchar*)(r+1))[j])
           : (c == 5u || c == 10u) ? (r[1u + j / 8u] >> (4u * (j % 8u))) & 15u
                     : (r[1u + j / 16u] >> (2u * (j % 16u))) & 3u;
    if (c == 10u) q |= ((r[9u + j / 16u] >> (2u * (j % 16u))) & 3u) << 4;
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

// The second reduction is duplicated across the eight simdgroups so the
// input vectors can stay live with just one threadgroup barrier.
inline float norm_inv(float ss, uint width, threadgroup float* sgSum, uint sg, uint l) {
    float part=simd_sum(ss);
    if (!l) sgSum[sg]=part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=simd_sum(l<8 ? sgSum[l] : 0.f);
    return rsqrt(total/float(width)+1e-6f);
}

kernel void rmsnorm_mw(device const float* x, device const uint* w, device float* y,
                       device const float* z, constant uint4& p,
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint l [[thread_index_in_simdgroup]]) {
    threadgroup float sgSum[8];
    uint width = p.x, gBase = (row * width) % p.y;
    bool offset = (p.w & 1u) != 0, aligned = (p.w & 2u) != 0;
    if (aligned && width == 2048u) {
        device const float4* x4 = (device const float4*)x;
        device float4* y4 = (device float4*)y;
        uint b4 = row * 512u, g4 = gBase >> 2;
        float4 v0 = x4[b4 + tid], v1 = x4[b4 + 256u + tid];
        float inv = norm_inv(dot(v0,v0)+dot(v1,v1),2048,sgSum,sg,l);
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
    if (aligned && (width & 3u) == 0) {
        for (uint j = tid; j < (width >> 2); j += 256u) {
            float4 v = ((device const float4*)x)[(base >> 2) + j];
            ss += dot(v,v);
        }
    } else {
        for (uint j = tid; j < width; j += 256u) {
            float v = x[base + j];
            ss += v*v;
        }
    }
    float inv = norm_inv(ss,width,sgSum,sg,l);
    if (aligned && (width & 3u) == 0) {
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
    threadgroup float sgSum[8];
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
        float inv = norm_inv(dot(v0,v0)+dot(v1,v1),2048,sgSum,sg,l);
        norm4[b4 + tid] = v0 * inv * (1.f + load_gamma4(gamma, g4 + tid, codec));
        norm4[b4 + 256u + tid] = v1 * inv * (1.f + load_gamma4(gamma, g4 + 256u + tid, codec));
        return;
    }
    uint base = row * h, brBase = (row >> 2) * h, gBase = (row & 3u) * h;
    float ss = 0;
    if (aligned && (h & 3u) == 0) {
        device const float4* raw4 = (device const float4*)raw + (base >> 2);
        device const float4* br4 = (device const float4*)branch + (brBase >> 2);
        device float4* out4 = (device float4*)out + (base >> 2);
        for (uint j = tid; j < (h >> 2); j += 256u) {
            float4 v = raw4[j] + a * br4[j];
            out4[j] = v;
            ss += dot(v,v);
        }
    } else {
        for (uint j = tid; j < h; j += 256u) {
            float v = raw[base + j] + a * branch[brBase + j];
            out[base + j] = v;
            ss += v*v;
        }
    }
    float inv = norm_inv(ss,h,sgSum,sg,l);
    if (aligned && (h & 3u) == 0) {
        device const float4* out4 = (device const float4*)out + (base >> 2);
        device float4* norm4 = (device float4*)normalized + (base >> 2);
        for (uint j = tid; j < (h >> 2); j += 256u)
            norm4[j] = out4[j] * inv * (1.f + load_gamma4(gamma, (gBase >> 2) + j, codec));
        return;
    }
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
constant uint2 empty_pair=uint2(0u,0xffffffffu);
inline uint2 logit_pair(device const uint* logits, device const uint* excluded,
                        uint4 p, uint row, uint i) {
    if (i>=p.x) return empty_pair;
    uint bits=logits[row*p.x+i], magnitude=bits&0x7fffffffu;
    uint key=!magnitude ? 0x80000000u : (bits>>31 ? ~bits : bits^0x80000000u);
    if (p.z && ((excluded[row*p.z+i/32]>>(i%32))&1)) key=0u;
    // A nonfinite logit must win even if its ID was excluded.
    if (magnitude>=0x7f800000u) key=0xffffffffu;
    return key ? uint2(key,i) : empty_pair;
}
kernel void argmax_part(device const uint* logits, device const uint* excluded,
                        device uint2* parts, constant uint4& p,
                        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint2 best=0;
    for (uint i=g.x*512+lane;i<min(p.x,(g.x+1)*512);i+=32)
        best=best_pair(best,logit_pair(logits,excluded,p,g.y,i));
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

// Each of the eight simdgroups contributes a sorted run of k disjoint IDs.
// Only the winning run advances. Before rank r its cursor is at most r.
inline void merge_topk(threadgroup const uint2* runs, threadgroup uint2* result,
                       uint k, uint sg, uint lane) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        uint cursor=lane*64;
        uint2 head=lane<8 ? runs[cursor] : empty_pair;
        for (uint r=0;r<k;++r) {
            uint2 best=best_simd(head);
            if (!lane) result[r]=best;
            if (best.x && head.y==best.y && r+1<k) head=runs[++cursor];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// p = {vocab, chunks, exclusion words per row, k}. Select from two
// register-resident candidates per lane before the threadgroup merge.
kernel void topk_part(device const uint* logits, device const uint* excluded,
                      device uint2* parts, constant uint4& p,
                      uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint2 runs[8*64], result[64];
    uint i=g.x*512+tid, k=p.w;
    uint2 a=logit_pair(logits,excluded,p,g.y,i);
    uint2 b=logit_pair(logits,excluded,p,g.y,i+256);
    for (uint r=0;r<k;++r) {
        uint2 best=best_simd(best_pair(a,b));
        if (!lane) runs[sg*64+r]=best;
        if (a.y==best.y) a=empty_pair;
        if (b.y==best.y) b=empty_pair;
    }
    merge_topk(runs,result,k,sg,lane);
    if (tid<k) parts[(g.y*p.y+g.x)*k+tid]=result[tid];
}

struct TopKPair { uint id; float logit; };
kernel void topk_finish(device const uint* logits, device const uint2* parts,
                        device TopKPair* out, constant uint4& p,
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint2 runs[8*64], result[64];
    uint k=p.w, chunks=p.y;
    parts+=row*chunks*k;
    if (chunks>1) {
        // At most 485 chunks. Merge two sorted lists per lane, fetching
        // only their heads and at most k-1 successors per simdgroup.
        uint i=tid*k, j=(tid+256)*k;
        uint2 a=tid<chunks ? parts[i] : empty_pair;
        uint2 b=tid+256<chunks ? parts[j] : empty_pair;
        for (uint r=0;r<k;++r) {
            uint2 best=best_simd(best_pair(a,b));
            if (!lane) runs[sg*64+r]=best;
            if (best.x && r+1<k) {
                if (a.y==best.y) a=parts[++i];
                if (b.y==best.y) b=parts[++j];
            }
        }
        merge_topk(runs,result,k,sg,lane);
    }
    if (tid<k) {
        uint2 best=chunks==1 ? parts[tid] : result[tid];
        if (best.x==0xffffffffu) out[row*k+tid]={0xffffffffu,NAN};
        else if (!best.x) out[row*k+tid]={p.x,0.f};
        else out[row*k+tid]={best.y,as_type<float>(logits[row*p.x+best.y])};
    }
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

struct RouterParams {
    uint experts, layer, debug, topK;
    uint minK, adaptiveBits, pad0, pad1;
};
kernel void moe_router_topk8(device const float* logits, device uint* ids,
                            device float* weights, device GpuRouteStats& stats,
                            device uint* rankedIds, device float* rankedWeights, constant RouterParams& params,
                            uint t [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint e=params.experts, layer=params.layer;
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
    uint activeK=8u;
    float tau=as_type<float>(params.adaptiveBits);
    if (params.topK<8u || tau>0.f) {
        uint maxK=clamp(params.topK,1u,8u);
        uint minK=clamp(params.minK,1u,maxK);
        activeK=maxK;
        if (tau>0.f) {
            float target=tau*kept;
            float cum=0.f;
            for (uint j=0;j<maxK;++j) {
                cum+=simd_shuffle(chosen,j);
                if (j+1u>=minK && cum>=target) {
                    activeK=j+1u;
                    break;
                }
            }
        }
        float activeKept=0.f;
        for (uint j=0;j<activeK;++j) activeKept+=simd_shuffle(chosen,j);
        kept=activeKept;
        if (l>=activeK && l<8u) {
            expert=0xffffffffu;
            chosen=0.f;
        }
    }
    if (layer!=0xffffffffu && !l)
        atomic_fetch_add_explicit(&stats.activeExperts,activeK,memory_order_relaxed);
    uint slot=l;
    if (layer!=0xffffffffu) {
        slot=0;
        for (uint j=0;j<8;++j) {
            uint ej=simd_shuffle(expert,j);
            slot+=(ej<expert) || (ej==expert && j<l);
        }
    }
    if (l<8) {
        float weight=expert!=0xffffffffu ? chosen/kept : 0.f;
        if (params.debug) {
            rankedIds[8*t+l]=expert;
            rankedWeights[8*t+l]=weight;
        }
        if (layer!=0xffffffffu && expert!=0xffffffffu)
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
    for (uint j=0;j<8;++j) {
        float a=alpha[8*t+j];
        if (a!=0.f) r=fma(a,branches[j*h],r);
    }
    float s=sigmoid(shared_gate[t])*branches[8*h];
    if (p.y) {
        routed[dst]=r;
        shared_out[dst]=s;
    }
    y[dst]=r+s;
}

kernel void swiglu_mul(device const float* gate, device const float* up, device float* out,
                       uint i [[thread_position_in_grid]]) {
    out[i]=silu(gate[i])*up[i];
}

kernel void moe_prefill_combine(device const float* branches, device const float* shared,
                                device const float* alpha, device const float* sharedGate,
                                device float* routed, device float* sharedOut, device float* y,
                                constant uint2& p, uint2 i [[thread_position_in_grid]]) {
    uint t=i.y, h=p.x, dst=t*h+i.x;
    float r=0;
    for (uint j=0;j<8;++j) {
        float a=alpha[8*t+j];
        if (a!=0.f) r=fma(a,branches[(8*t+j)*h+i.x],r);
    }
    float s=sigmoid(sharedGate[t])*shared[dst];
    if (p.y) {
        routed[dst]=r;
        sharedOut[dst]=s;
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

// Products stay in the decay domain, including when a prefix underflows.
inline float gdn_prefix(float x, uint lane) {
    #pragma unroll
    for (ushort step=1;step<32;step*=2) {
        float left=simd_shuffle_up(x,step);
        if (lane>=step) x*=left;
    }
    return x;
}

// One group per (chunk, head). Each simdgroup produces eight of the 32
// rows. The input tiles become A and QK^T, then hold the two WY operands.
kernel void gdn_wy_prep_c32(device const packed_float4* q, device const packed_float4* k,
                            device const float4* v, device const float* beta, device const float* g,
                            device float* U, device float* W, device float* M, constant uint2& p,
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float shK[32*32], shQ[32*32], inv[32*32];
    threadgroup float gamma[32], b[32];
    uint d=p.x, t0=32*group.x, h=group.y, len=min(32u,p.y-t0);
    uint bk=min(d,32u), row=sg*8;
    ulong head=ulong(t0)*32+h, block=(ulong(group.x)*32+h)*32;
    if (sg==0) {
        float decay=lane<len ? exp(g[head+lane*32]) : 1.f;
        b[lane]=lane<len ? beta[head+lane*32] : 0.f;
        gamma[lane]=gdn_prefix(decay,lane);
        // Column j contains the relative products from j+1 through i.
        // The first K/Q staging barrier publishes these as well.
        float pair=1.f;
        #pragma unroll
        for (uint i=0;i<32;++i) {
            float factor=simd_broadcast(decay,i);
            if (i>lane) pair*=factor;
            inv[i*32+lane]=i>=lane && i<len ? pair : 0.f;
        }
    }

    simdgroup_float8x8 kk[4], qk[4];
    #pragma unroll
    for (uint j=0;j<4;++j) kk[j]=qk[j]=simdgroup_float8x8(0.f);
    for (uint k0=0;k0<d;k0+=bk) {
        for (uint i=tid;i<32*bk/4;i+=128) {
            uint r=i/(bk/4), col=i%(bk/4);
            ulong src=(head+32*r)*(d/4)+k0/4+col;
            ((threadgroup float4*)shK)[i]=r<len ? float4(k[src]) : float4(0);
            ((threadgroup float4*)shQ)[i]=r<len ? float4(q[src]) : float4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint x=0;x<bk;x+=8) {
            simdgroup_float8x8 kr, qr, kt;
            simdgroup_load(kr,shK+row*bk+x,bk);
            simdgroup_load(qr,shQ+row*bk+x,bk);
            #pragma unroll
            for (uint j=0;j<4;++j) {
                simdgroup_load(kt,shK+8*j*bk+x,bk,ulong2(0),true);
                simdgroup_multiply_accumulate(kk[j],kr,kt,kk[j]);
                simdgroup_multiply_accumulate(qk[j],qr,kt,qk[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint j=0;j<4;++j) {
        simdgroup_store(kk[j],shK+row*32+8*j,32);
        simdgroup_store(qk[j],shQ+row*32+8*j,32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<32*32;i+=128) {
        uint r=i/32, j=i%32;
        float pair=inv[i];
        shK[i]=r>j && r<len ? -b[r]*pair*shK[i] : 0.f; // -A
        M[block*32+i]=pair*shQ[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Solve the two diagonal blocks of T=(I+A)^-1 in parallel. Each lane
    // owns its whole column, so the 15 substitution steps need no barriers.
    // The upper-right block and every padded row of inv are already zero.
    if (sg<2 && lane<16 && sg*16<len) {
        uint base=sg*16*(32+1);
        float col[16];
        #pragma unroll
        for (uint i=0;i<16;++i) {
            float x=float(i==lane && sg*16+i<len);
            // A fixed bound lets Metal scalarize the column after unrolling.
            #pragma unroll
            for (uint j=0;j<15;++j) if (j<i) x+=shK[base+i*32+j]*col[j];
            col[i]=x;
            inv[base+i*32+lane]=x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (len>16) {
        // T10 = T11 * ((-A10) * T00). Each simdgroup owns one 8x8 tile.
        uint r=(sg>>1)*8, col=(sg&1)*8;
        simdgroup_float8x8 a, t, tmp(0.f), result(0.f);
        #pragma unroll
        for (uint j=0;j<16;j+=8) {
            simdgroup_load(a,shK+(16+r)*32+j,32);
            simdgroup_load(t,inv+j*32+col,32);
            simdgroup_multiply_accumulate(tmp,a,t,tmp);
        }
        simdgroup_store(tmp,shQ+r*16+col,16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j=0;j<16;j+=8) {
            simdgroup_load(t,inv+(16+r)*32+16+j,32);
            simdgroup_load(a,shQ+j*16+col,16);
            simdgroup_multiply_accumulate(result,t,a,result);
        }
        simdgroup_store(result,inv+(16+r)*32+col,32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 tri[4];
    #pragma unroll
    for (uint j=0;j<4;++j) simdgroup_load(tri[j],inv+row*32+8*j,32);
    for (uint k0=0;k0<d;k0+=bk) {
        for (uint i=tid;i<32*bk/4;i+=128) {
            uint r=i/(bk/4), col=i%(bk/4);
            ulong src=(head+32*r)*(d/4)+k0/4+col;
            ((threadgroup float4*)shQ)[i]=r<len ? b[r]*v[src] : float4(0);
            ((threadgroup float4*)shK)[i]=r<len ? (b[r]*gamma[r])*float4(k[src]) : float4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint x=0;x<bk;x+=8) {
            simdgroup_float8x8 u(0.f), w(0.f), rhs;
            #pragma unroll
            for (uint j=0;j<4;++j) {
                simdgroup_load(rhs,shQ+8*j*bk+x,bk);
                simdgroup_multiply_accumulate(u,tri[j],rhs,u);
                simdgroup_load(rhs,shK+8*j*bk+x,bk);
                simdgroup_multiply_accumulate(w,tri[j],rhs,w);
            }
            ulong dst=(block+row)*d+k0+x;
            simdgroup_store(u,U+dst,d);
            simdgroup_store(w,W+dst,d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The inclusive prefix decays the incoming state. The exclusive suffix
// decays each update through the end of the chunk. Padding contributes one.
struct GdnDecay {
    alignas(16) float diag[64], gamma[32], tail[32];
};
inline void gdn_decays(device const float* g, uint len, uint tid, threadgroup GdnDecay& dec) {
    if (tid>=32) return;
    float x=tid<len ? exp(g[32*tid]) : 1.f;
    float gamma=gdn_prefix(x,tid);
    float tail=simd_shuffle_down(x,1);
    if (tid==31) tail=1.f;
    #pragma unroll
    for (ushort step=1;step<32;step*=2) {
        float right=simd_shuffle_down(tail,step);
        if (tid+step<32) tail*=right;
    }
    dec.gamma[tid]=gamma;
    dec.tail[tid]=tail;
    float last=simd_broadcast(gamma,len-1);
    dec.diag[tid]=tid%9==0 ? last : 0.f;
    dec.diag[tid+32]=(tid+32)%9==0 ? last : 0.f;
}

#define GDN_RECUR_ARGS device const packed_float4* q, device const packed_float4* k, \
                       device const float* g, device const packed_float4* U, \
                       device const packed_float4* W, device const packed_float4* M, \
                       device const float* previous, device float* out, device float4* y, \
                       constant uint& seqLen, uint2 group [[threadgroup_position_in_grid]], \
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]

struct GdnTile32 {
    alignas(16) float buf[32*128];  // W, M, gamma Q, K_end or two 32x32 partial sums
    alignas(16) float delta[32*32];
    alignas(16) float diag[64];
    float dec[32], gamma[32], tail[32];
};

// Four groups per head. The 2x4 simdgroups each own a disjoint 64x8
// state tile, so previous can alias out. Splitting K keeps just eight
// state fragments live per simdgroup across chunks.
kernel void gdn_wy_recur_c32(GDN_RECUR_ARGS) {
    threadgroup GdnTile32 sh;
    threadgroup float4* buf=(threadgroup float4*)sh.buf;
    uint h=group.y, v0=group.x*32;
    uint sg_k=sg>>2, sg_v=sg&3u, k0=sg_k*64, col=sg_v*8;
    uint base=(h*128+k0)*128+v0+col, partial=sg_k*32*32+col;
    uint row=tid/8, v4=v0/4+tid%8;
    // Explicit unroll counts keep S and acc indices constant. With bare
    // unroll hints Apple9 can still put the fragment arrays on the stack.
    simdgroup_float8x8 S[8];
    #pragma unroll 8
    for (uint kb=0;kb<8;++kb) simdgroup_load(S[kb],previous+base+8*kb*128,128);

    for (uint c=0;c<1+(seqLen-1)/32;++c) {
        uint t0=c*32, len=min(32u,seqLen-t0);
        ulong head=ulong(t0)*32+h, block=(ulong(c)*32+h)*32;
        if (sg==0) {
            sh.dec[tid]=tid<len ? exp(g[head+32*tid]) : 1.f;
            sh.gamma[tid]=gdn_prefix(sh.dec[tid],tid);
            float tail=simd_shuffle_down(sh.dec[tid],1);
            if (tid==31) tail=1.f;
            #pragma unroll
            for (ushort step=1;step<32;step*=2) {
                float right=simd_shuffle_down(tail,step);
                if (tid+step<32) tail*=right;
            }
            sh.tail[tid]=tail;
        }

        // Prep pads W. Finish reading it before reusing buf for both K halves.
        for (uint i=tid;i<32*32;i+=256) buf[i]=float4(W[block*32+i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 acc[4];
        #pragma unroll 4
        for (uint r=0;r<4;++r) acc[r]=simdgroup_float8x8(0.f);
        #pragma unroll 8
        for (uint kb=0;kb<8;++kb) {
            #pragma unroll 4
            for (uint r=0;r<4;++r) {
                simdgroup_float8x8 w;
                simdgroup_load(w,sh.buf+8*r*128+k0+8*kb,128);
                simdgroup_multiply_accumulate(acc[r],w,S[kb],acc[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll 4
        for (uint r=0;r<4;++r) simdgroup_store(acc[r],sh.buf+partial+8*r*32,32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Delta = U - W S. Each thread reduces one float4 across K halves.
        ((threadgroup float4*)sh.delta)[tid]=row<len ?
            float4(U[(block+row)*32+v4])-(buf[tid]+buf[256+tid]) : float4(0);
        if (tid<64) sh.diag[tid]=tid%9==0 ? sh.gamma[len-1] : 0.f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Include M Delta once, in the first K half of Y.
        buf[tid]=float4(M[block*8+tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll 4
        for (uint r=0;r<4;++r) acc[r]=simdgroup_float8x8(0.f);
        if (sg_k==0) {
            #pragma nounroll
            for (uint j=0;j<4;++j) {
                simdgroup_float8x8 d;
                simdgroup_load(d,sh.delta+8*j*32+col,32);
                #pragma unroll 4
                for (uint r=0;r<4;++r) {
                    simdgroup_float8x8 m;
                    simdgroup_load(m,sh.buf+8*r*32+8*j,32);
                    simdgroup_multiply_accumulate(acc[r],m,d,acc[r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Add (gamma Q) S and reduce the two Y partials.
        for (uint i=tid;i<32*32;i+=256) {
            uint r=i/32;
            buf[i]=r<len ? float4(q[(head+32*r)*32+i%32])*sh.gamma[r] : float4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll 8
        for (uint kb=0;kb<8;++kb) {
            #pragma unroll 4
            for (uint r=0;r<4;++r) {
                simdgroup_float8x8 x;
                simdgroup_load(x,sh.buf+8*r*128+k0+8*kb,128);
                simdgroup_multiply_accumulate(acc[r],x,S[kb],acc[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll 4
        for (uint r=0;r<4;++r) simdgroup_store(acc[r],sh.buf+partial+8*r*32,32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row<len) y[(head+32*row)*32+v4]=buf[tid]+buf[256+tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S' = gamma_last S + K_end^T Delta. Stream one Delta fragment
        // across all eight state fragments after the Y accumulators expire.
        for (uint i=tid;i<32*32;i+=256) {
            uint r=i/32;
            buf[i]=r<len ? float4(k[(head+32*r)*32+i%32])*sh.tail[r] : float4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 scale;
        simdgroup_load(scale,sh.diag,8);
        #pragma unroll 8
        for (uint kb=0;kb<8;++kb) simdgroup_multiply(S[kb],scale,S[kb]);
        #pragma nounroll
        for (uint j=0;j<4;++j) {
            simdgroup_float8x8 d;
            simdgroup_load(d,sh.delta+8*j*32+col,32);
            #pragma unroll 8
            for (uint kb=0;kb<8;++kb) {
                simdgroup_float8x8 kt;
                simdgroup_load(kt,sh.buf+8*j*128+k0+8*kb,128,ulong2(0),true);
                simdgroup_multiply_accumulate(S[kb],kt,d,S[kb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll 8
    for (uint kb=0;kb<8;++kb) simdgroup_store(S[kb],out+base+8*kb*128,128);
}

// Mini has only 16 keys and values. Both simdgroups can project a full
// chunk without splitting the key dimension or reducing partial scores.
template<bool Query>
inline void gdn_project16(device const packed_float4* a, uint len, uint tid, uint sg,
                          threadgroup float* tile, threadgroup float* tmp,
                          threadgroup const float* gamma, thread const simdgroup_float8x8* S,
                          thread simdgroup_float8x8* acc) {
    #pragma unroll
    for (uint i=tid;i<32*4;i+=64) {
        uint r=i/4;
        float4 x;
        if (Query) x=r<len ? float4(a[r*32*4+i%4])*gamma[r] : float4(0);
        else x=float4(a[i]);
        ((threadgroup float4*)tile)[i]=x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint r=0;r<4;++r) {
        #pragma unroll
        for (uint kb=0;kb<2;++kb) {
            simdgroup_float8x8 x;
            simdgroup_load(x,tile+r*8*16+kb*8,16);
            simdgroup_multiply_accumulate(acc[r],x,S[kb],acc[r]);
        }
        simdgroup_store(acc[r],tmp+r*8*16+sg*8,16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void gdn_wy_recur_c32_d16(GDN_RECUR_ARGS) {
    alignas(16) threadgroup float a[32*32], tmp[32*16], delta[32*16];
    threadgroup GdnDecay dec;
    uint h=group.y, col=sg*8;
    simdgroup_float8x8 S[2];
    #pragma unroll
    for (uint kb=0;kb<2;++kb) simdgroup_load(S[kb],previous+(h*16+8*kb)*16+col,16);
    for (uint c=0;c<1+(seqLen-1)/32;++c) {
        uint t0=c*32, len=min(32u,seqLen-t0);
        ulong head=ulong(t0)*32+h, block=(ulong(c)*32+h)*32;
        gdn_decays(g+head,len,tid,dec);
        simdgroup_float8x8 acc[4];
        #pragma unroll
        for (uint r=0;r<4;++r) acc[r]=simdgroup_float8x8(0.f);
        gdn_project16<false>(W+block*4,len,tid,sg,a,tmp,dec.gamma,S,acc);
        #pragma unroll
        for (uint i=tid;i<32*4;i+=64)
            ((threadgroup float4*)delta)[i]=i/4<len ?
                float4(U[block*4+i])-((threadgroup float4*)tmp)[i] : float4(0);
        #pragma unroll
        for (uint i=tid;i<32*8;i+=64) ((threadgroup float4*)a)[i]=float4(M[block*8+i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dv[4];
        #pragma unroll
        for (uint j=0;j<4;++j) simdgroup_load(dv[j],delta+8*j*16+col,16);
        #pragma unroll
        for (uint r=0;r<4;++r) {
            acc[r]=simdgroup_float8x8(0.f);
            #pragma unroll
            for (uint j=0;j<4;++j) {
                simdgroup_float8x8 m;
                simdgroup_load(m,a+8*r*32+8*j,32);
                simdgroup_multiply_accumulate(acc[r],m,dv[j],acc[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gdn_project16<true>(q+head*4,len,tid,sg,a,tmp,dec.gamma,S,acc);
        #pragma unroll
        for (uint i=tid;i<32*4;i+=64) {
            uint r=i/4;
            if (r<len) y[(head+32*r)*4+i%4]=((threadgroup float4*)tmp)[i];
            ((threadgroup float4*)a)[i]=r<len ? float4(k[(head+32*r)*4+i%4])*dec.tail[r] : float4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 scale;
        simdgroup_load(scale,dec.diag,8);
        #pragma unroll
        for (uint kb=0;kb<2;++kb) {
            simdgroup_multiply(S[kb],scale,S[kb]);
            #pragma unroll
            for (uint j=0;j<4;++j) {
                simdgroup_float8x8 kt;
                simdgroup_load(kt,a+8*j*16+8*kb,16,ulong2(0),true);
                simdgroup_multiply_accumulate(S[kb],kt,dv[j],S[kb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint kb=0;kb<2;++kb) simdgroup_store(S[kb],out+(h*16+8*kb)*16+col,16);
}
#undef GDN_RECUR_ARGS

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
        else {
            // A bypass row uses 0x88 codes. Signed Q4 decodes 8 as -8,
            // so emit positive zero directly for its zero scale.
            if (((device const ushort*)row)[j/16]==0u && row[16+j/2]==0x88u) {
                x[p.w+i]=0.f;
                return;
            }
            q=int(((row[16+j/2] >> (4*(j%2))) & 15)^8)-8;
        }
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
    q+=ulong(i.y)*4*d;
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
    if (!l) score[ulong(i.y)*p.y+i.x]=dot(v,float4(1))*rsqrt(float(d));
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
    selected+=ulong(t)*(p.y+3);
    // No gather is dropped, so emit every complete block in causal order.
    if (count<=k) {
        uint total=4*count;
        for (uint i=l;i<p.y;i+=threads) selected[i]=i<total ? int(i) : -1;
        if (l<3) selected[p.y+l]=l<(n&3u) ? int(total+l) : -1;
        return;
    }
    scores+=ulong(t)*p.z;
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

// One group owns a token, a KV head, and a contiguous range of logical
// slots. Each simdgroup loads one key/value pair and consumes all eight.
struct QsaParams { uint d, budget, active, splits, flags; };

inline void stage_kv(threadgroup ushort4& dst, device const float* src, uint i, bool) {
    dst=((device const ushort4*)src)[i];
}
inline void stage_kv(threadgroup float4& dst, device const float* src, uint i, bool) {
    dst=((device const float4*)src)[i];
}
inline void stage_kv(threadgroup float& dst, device const float* src, uint i, bool narrow) {
    dst=load_cache(src,i,narrow);
}
inline float4 read_kv(ushort4 v) { return as_type<float4>(uint4(v)<<16); }
inline float4 read_kv(float4 v) { return v; }
inline float read_kv(float v) { return v; }
inline float qsa_dot(float4 a, float4 b) { return dot(a,b); }
inline float qsa_dot(float a, float b) { return a*b; }

// Keep the aligned BF16 tile packed until each lane reads its N vectors.
template<typename V, uint N, typename Storage=V>
inline void qsa_split(device const float* q, device const float* gate,
                      device const float* keys, device const float* vals, device const int* selected,
                      device float* out, device float* aux, constant QsaParams& p,
                      uint2 group, uint sg, uint l, threadgroup float4* tile, threadgroup uint* valid) {
    constexpr uint width=32*N;
    threadgroup Storage* shK=(threadgroup Storage*)tile;
    threadgroup Storage* shV=shK+8*width;
    uint t=group.x, kv=group.y&1, split=group.y>>1;
    ulong h=ulong(t)*16+kv*8+sg;
    selected+=ulong(t)*(p.budget+3);
    bool fixedChunk=(p.flags&4u)!=0;
    bool isTail=fixedChunk && split+1u==p.splits;
    // Mini keeps the three tail entries in the second tile even for short prefixes.
    uint tail=N==1 && p.budget==8 ? 8u : p.active;
    uint begin, end;
    if (fixedChunk) {
        // Extra chunks for later queries contain only -1 for this row.
        // The tail always follows the last nonempty chunk in the reduction.
        begin=isTail ? 0u : split*64u;
        end=isTail ? 3u : min(begin+64u,p.active);
        if (isTail) selected+=p.budget;
    } else {
        uint slots=tail+3;
        begin=slots*split/p.splits;
        end=slots*(split+1)/p.splits;
    }
    bool narrow=(p.flags&1u)!=0;
    V query[N], acc[N];
    #pragma unroll
    for (uint j=0;j<N;++j) {
        query[j]=((device const V*)q)[h*width+32*j+l];
        acc[j]=V(0);
    }
    float hi=-FLT_MAX, sum=0;
    for (uint base=begin;base<end;base+=8) {
        uint slot=base+sg;
        int token=-1;
        if (slot<end) {
            if (fixedChunk) token=selected[slot];
            else if (slot<p.active || slot>=tail)
                token=selected[slot<tail ? slot : p.budget+(slot-tail)];
        }
        if (!l) valid[sg]=uint(token>=0);
        if (token>=0) {
            uint src=(uint(token)*2+kv)*width+l;
            #pragma unroll
            for (uint j=0;j<N;++j) {
                uint dst=sg*width+32*j+l;
                stage_kv(shK[dst],keys,src+32*j,narrow);
                stage_kv(shV[dst],vals,src+32*j,narrow);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Reduce the tile first so the running numerator and denominator
        // need just one rescale. Holes never read unstaged K or V.
        float s[8], tileMax=hi;
        bool anyValid=false;
        #pragma unroll
        for (uint i=0;i<8;++i) {
            if (!valid[i]) continue;
            anyValid=true;
            float a=0;
            #pragma unroll
            for (uint j=0;j<N;++j) a+=qsa_dot(query[j],read_kv(shK[i*width+32*j+l]));
            s[i]=simd_sum(a)*rsqrt(float(p.d));
            tileMax=max(tileMax,s[i]);
        }
        if (anyValid) {
            float alpha=sum>0.f ? exp(hi-tileMax) : 0.f;
            sum*=alpha;
            #pragma unroll
            for (uint j=0;j<N;++j) acc[j]*=alpha;
            hi=tileMax;
            #pragma unroll
            for (uint i=0;i<8;++i) if (valid[i]) {
                float w=exp(s[i]-hi);
                sum+=w;
                #pragma unroll
                for (uint j=0;j<N;++j)
                    acc[j]=fma(V(w),read_kv(shV[i*width+32*j+l]),acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.splits>1) {
        ulong part=h*p.splits+split;
        if (!l) ((device float2*)aux)[part]=float2(hi,sum);
        #pragma unroll
        for (uint j=0;j<N;++j) ((device V*)out)[part*width+32*j+l]=acc[j];
    } else {
        float inv=sum>0.f ? 1.f/sum : 0.f;
        #pragma unroll
        for (uint j=0;j<N;++j) {
            ulong dst=h*width+32*j+l;
            V u=acc[j]*inv;
            ((device V*)out)[dst]=u;
            ((device V*)aux)[dst]=u*((device const V*)gate)[dst];
        }
    }
}

kernel void qsa_gqa8_split(device const float* q, device const float* gate,
                           device const float* keys, device const float* vals,
                           device const int* selected, device float* out, device float* aux,
                           constant QsaParams& p, threadgroup float4* tile [[threadgroup(0)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint l [[thread_index_in_simdgroup]]) {
    threadgroup uint valid[8];
    if (p.d==32) qsa_split<float,1>(q,gate,keys,vals,selected,out,aux,p,group,sg,l,tile,valid);
    else if ((p.flags&3u)==3u) qsa_split<float4,2,ushort4>(q,gate,keys,vals,selected,out,aux,p,group,sg,l,tile,valid);
    else if (p.flags&2u) qsa_split<float4,2>(q,gate,keys,vals,selected,out,aux,p,group,sg,l,tile,valid);
    else qsa_split<float,8>(q,gate,keys,vals,selected,out,aux,p,group,sg,l,tile,valid);
}

template<typename V, uint N>
inline void qsa_combine(device const float* partialO, device const float2* partialML,
                        device const float* gate, device float* attended, device float* gated,
                        uint splits, uint h, uint l) {
    constexpr uint width=32*N;
    partialML+=h*splits;
    float peak=-FLT_MAX;
    for (uint s=l;s<splits;s+=32u) peak=max(peak,partialML[s].x);
    peak=simd_max(peak);
    float sum=0;
    V acc[N]={};
    for (uint s=0;s<splits;++s) {
        float2 ml=partialML[s];
        if (ml.y==0.f) continue;
        float weight=exp(ml.x-peak);
        sum+=ml.y*weight;
        #pragma unroll
        for (uint j=0;j<N;++j)
            acc[j]+=weight*((device const V*)partialO)[(h*splits+s)*width+32*j+l];
    }
    float inv=sum>0.f ? 1.f/sum : 0.f;
    #pragma unroll
    for (uint j=0;j<N;++j) {
        uint dst=h*width+32*j+l;
        V u=acc[j]*inv;
        ((device V*)attended)[dst]=u;
        ((device V*)gated)[dst]=u*((device const V*)gate)[dst];
    }
}

kernel void qsa_gqa8_combine(device const float* partialO, device const float2* partialML,
                             device const float* gate, device float* attended, device float* gated,
                             constant uint2& p, uint h [[threadgroup_position_in_grid]],
                             uint l [[thread_index_in_simdgroup]]) {
    if (p.y) qsa_combine<float4,2>(partialO,partialML,gate,attended,gated,p.x,h,l);
    else qsa_combine<float,8>(partialO,partialML,gate,attended,gated,p.x,h,l);
}

// One group stages all 256 channels for 16 keys or values. Each pair of
// simdgroups copies a complete row, four rows apart on successive loads.
inline void qsa_stage_tile(device const float* cache, threadgroup float* tile, uint kv,
                           uint kv0, uint end, bool narrow, uint tid) {
    #pragma unroll
    for (uint i=tid;i<16*64;i+=256) {
        uint pos=kv0+i/64, src=(pos*2+kv)*64+i%64;
        ((threadgroup float4*)tile)[i]=pos<end ? load_cache4(cache,src,narrow) : float4(0);
    }
}

kernel void qsa_flash_causal_prefill(device const float* q, device const float4* gate,
                                     device const float* keys, device const float* vals,
                                     device float4* attended, device float4* gated,
                                     constant uint4& p, uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint l [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float shKV[16*256], shS[4*2*8*16], shDiag[2*8*8];
    threadgroup float shDen[2*8];
    uint t0=group.x*2, kv=group.y, qt=sg>>2, dq=sg&3, t=t0+qt;
    uint end=p.y+min(t0+2,p.x);
    bool narrow=p.z!=0;
    // Each simdgroup keeps eight heads of one query and 64 channels live.
    simdgroup_float8x8 Q[8], O[8];
    #pragma unroll
    for (uint x=0;x<8;++x) {
        if (t<p.x) simdgroup_load(Q[x],q+(ulong(t)*16+kv*8)*256+dq*64+x*8,256);
        else Q[x]=simdgroup_float8x8(0.f);
        O[x]=simdgroup_float8x8(0.f);
    }

    float2 peak=-FLT_MAX, sum=0;
    for (uint kv0=0;kv0<end;kv0+=16) {
        qsa_stage_tile(keys,shKV,kv,kv0,end,narrow,tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j=0;j<2;++j) {
            simdgroup_float8x8 part(0.f);
            #pragma unroll
            for (uint x=0;x<8;++x) {
                simdgroup_float8x8 kt;
                simdgroup_load(kt,shKV+j*8*256+dq*64+x*8,256,ulong2(0),true);
                simdgroup_multiply_accumulate(part,Q[x],kt,part);
            }
            simdgroup_store(part,shS+(dq*2+qt)*8*16+j*8,16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each simdgroup now owns one head of both queries. Each lane
        // replaces only its own first partial with the softmax weight.
        #pragma unroll
        for (uint i=0;i<2;++i) {
            uint row=i*8+sg, idx=row*16+l;
            bool valid=l<16 && kv0+l<p.y+min(t0+i+1,p.x);
            float a=valid ? ((shS[idx]+shS[256+idx])+(shS[512+idx]+shS[768+idx]))*(1.f/16.f)
                          : -FLT_MAX;
            float next=max(peak[i],simd_max(a));
            float alpha=sum[i]>0.f ? exp(peak[i]-next) : 0.f;
            float weight=valid ? exp(a-next) : 0.f;
            sum[i]=sum[i]*alpha+simd_sum(weight);
            peak[i]=next;
            if (l<16) shS[idx]=weight;
            if (l<8) shDiag[row*8+l]=l==sg ? alpha : 0.f;
            if (!l) shDen[row]=sum[i];
        }
        qsa_stage_tile(vals,shKV,kv,kv0,end,narrow,tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 scale;
        simdgroup_load(scale,shDiag+qt*64,8);
        #pragma unroll
        for (uint x=0;x<8;++x) simdgroup_multiply(O[x],scale,O[x]);
        #pragma unroll
        for (uint j=0;j<2;++j) {
            simdgroup_float8x8 prob;
            simdgroup_load(prob,shS+qt*8*16+j*8,16);
            #pragma unroll
            for (uint x=0;x<8;++x) {
                simdgroup_float8x8 v;
                simdgroup_load(v,shKV+j*8*256+dq*64+x*8,256);
                simdgroup_multiply_accumulate(O[x],prob,v,O[x]);
            }
        }
        // The next K tile and the final output scratch both reuse shKV.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t>=p.x) return;
    threadgroup float* tmp=shKV+sg*8*64;
    #pragma unroll
    for (uint x=0;x<8;++x) simdgroup_store(O[x],tmp+x*8,64);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint r=l/16;r<8;r+=2) {
        float4 u=((threadgroup float4*)tmp)[r*16+l%16]/shDen[qt*8+r];
        ulong dst=(ulong(t)*16+kv*8+r)*64+dq*16+l%16;
        attended[dst]=u;
        gated[dst]=u*gate[dst];
    }
}

// Bitwise copies for slot restoration, draft bookmarks and feedback rebasing.
kernel void checkpoint_copy(device const uint* src, device uint* dst,
                            uint i [[thread_position_in_grid]]) { dst[i]=src[i]; }
