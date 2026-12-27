// Q4MOE affine wire encoders. Build with -ffp-contract=off. Only the
// explicitly fused NEON reductions and rank-one updates use FMA.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
using Byte = uint8_t;
using V = float32x4_t;
struct Fit { float s, b; };

Fit stored(float s, float b) {
    return {float(_Float16(std::max(s,0x1p-24f))),float(_Float16(b))};
}
void write_half(Byte* dst, float val) {
    _Float16 h = val;
    std::memcpy(dst, &h, 2);
}

template<int B> constexpr int group = B == -4 ? 16 : B == 4 ? 128 : 64;
template<int B> constexpr int bytes = 4 + B*group<B>/8;
template<int B> constexpr float limit = B == -4 ? 7 : (1 << std::max(B,1))-1;

// Same grid as the Pareto probe. Accept improvements only after rounding
// the parameters to the actual on-disk precision. -4 is signed PLE.
template<int B>
Fit search(const float* x, const float* diag) {
    constexpr bool ple = B == -4;
    constexpr int G = group<B>, trims = ple ? 7 : 4;
    V zero = vdupq_n_f32(0), one = vdupq_n_f32(1);
    V low = vld1q_f32(x), high = low, wx = zero, sum = zero;
    for (int j=0; j<G; j+=4) {
        V w = diag ? vld1q_f32(diag+j) : one, v = vld1q_f32(x+j);
        low = vminq_f32(low,v);
        high = vmaxq_f32(high,v);
        wx = vfmaq_f32(wx,w,v);
        sum += w;
    }
    float lo = vminvq_f32(low), hi = vmaxvq_f32(high);
    if (hi==lo && (!ple || hi==0)) return stored(1,lo);
    float sw = vaddvq_f32(sum), mean = vaddvq_f32(wx)/sw;
    float best = INFINITY;
    Fit fit{}, next{};
    for (int trial=0; trial<trims+2; ++trial) {
        Fit p = next;
        if (trial<trims) {
            if constexpr (ple) {
                p = stored(std::max(-lo,hi)*(1-trial*.035f)/7,0);
            } else {
                constexpr float trim = B==4 ? .029f : B==6 ? .006f : .0015f;
                float l = lo+(hi-lo)*((trial&1) ? trim : 0);
                float h = hi-(hi-lo)*((trial&2) ? trim : 0);
                p = stored((h-l)/limit<B>,l);
            }
        }
        V err=zero, codes=zero, q2=zero, qx=zero;
        for (int j=0; j<G; j+=4) {
            V w = diag ? vld1q_f32(diag+j) : one, v = vld1q_f32(x+j);
            V a = (v-vdupq_n_f32(p.b))/p.s;
            V q = vminq_f32(vdupq_n_f32(limit<B>),
                            vmaxq_f32(vdupq_n_f32(ple ? -7 : 0),vrndnq_f32(a)));
            V diff = v-(vdupq_n_f32(p.b)+q*p.s);
            err = vfmaq_f32(err,w*diff,diff);
            codes += w*q;
            q2 = vfmaq_f32(q2,w*q,q);
            qx = vfmaq_f32(qx,w*q,v);
        }
        float score = vaddvq_f32(err);
        if (score<best) {
            best = score;
            fit = p;
            float sq = vaddvq_f32(codes), sqq = vaddvq_f32(q2), sqx = vaddvq_f32(qx);
            float den = ple ? sqq : sqq-sq*(sq/sw);
            float slope = den>0 ? (ple ? sqx : sqx-sq*mean)/den : p.s;
            next = stored(slope,ple ? 0.f : mean-slope*(sq/sw));
        } else if (trial>=trims) break;
    }
    return fit;
}

template<int B>
void emit(Byte* dst, const Byte* q) {
    if constexpr (B==8) {
        std::memcpy(dst,q,64);
    } else {
        for (int j=0; j<group<B>; j+=2)
            dst[j/2] = (q[j]&15) | (q[j+1]<<4);
        if constexpr (B==6)
            for (int j=0; j<64; j+=4)
                dst[32+j/4] = (q[j]>>4) | ((q[j+1]>>4)<<2) | ((q[j+2]>>4)<<4) | ((q[j+3]>>4)<<6);
    }
}

template<int B>
bool simple(const float* x, size_t count, Byte* dst, const float* diag, int width) {
    constexpr int G = group<B>;
    constexpr size_t chunk = 16384/G;
    std::atomic_bool valid{true};
    auto ok = &valid;
    dispatch_apply((count+chunk-1)/chunk, DISPATCH_APPLY_AUTO, ^(size_t t) {
        for (size_t i=t*chunk; i<std::min(count,(t+1)*chunk); ++i) {
            const float* a = x+i*G;
            auto [s,b] = search<B>(a,diag ? diag+(i*G)%width : nullptr);
            if (!(s>0 && std::isfinite(s) && std::isfinite(b))) {
                ok->store(false);
                return;
            }
            Byte q[G];
            for (int j=0; j<G; ++j)
                q[j] = int(std::clamp(std::nearbyint((a[j]-b)/s),B==-4 ? -7.f : 0.f,limit<B>));
            if constexpr (B==-4) {
                Byte* row = dst+(i/8)*80;
                write_half(row+2*(i%8),s);
                emit<B>(row+16+8*(i%8),q);
            } else {
                Byte* ptr = dst+i*bytes<B>;
                write_half(ptr,s);
                write_half(ptr+2,b);
                emit<B>(ptr+4,q);
            }
        }
    });
    return valid.load();
}

struct SingleThread {
    decltype(BLASGetThreading()) previous = BLASGetThreading();
    SingleThread() { BLASSetThreading(BLAS_THREADING_SINGLE_THREADED); }
    ~SingleThread() { BLASSetThreading(previous); }
};

// U is the upper Cholesky factor of H^-1. Invert the triangular factor
// of the reversed Gram matrix instead of explicitly inverting H.
int factor(int d, const float* x, int n, const float* prior, float ridge,
           float* u, float* diag) {
    // Only the reversed lower triangle is needed (column-major upper).
    if (prior)
        for (int j=0; j<d; ++j)
            std::reverse_copy(prior+(d-1-j)*d+d-1-j,prior+(d-j)*d,u+j*d);
    if (n) {
        std::vector<float> rev(size_t(n)*d);
        std::reverse_copy(x,x+rev.size(),rev.begin());
        cblas_ssyrk(CblasRowMajor,CblasLower,CblasTrans,d,n,1,rev.data(),d,1,u,d);
    }
    for (int j=0; j<d; ++j) diag[d-1-j] = (u[j*(d+1)]+=ridge);
    int info=0;
    spotrf_("U",&d,u,&d,&info);
    if (info) return info;
    strtri_("U","N",&d,u,&d,&info);
    if (info) return info;
    std::reverse(u,u+size_t(d)*d);
    for (int j=1; j<d; ++j) std::fill_n(u+j*d,j,0.f);
    return 0;
}

// Work in row tiles. Each group is fit *after* all previous groups have
// updated it. SGEMM delays only updates to columns outside the current group.
template<int B>
bool compensate(float* w, Byte* dst, int m, int d, const float* u, const float* diag) {
    constexpr int G = group<B>;
    std::vector<float> err(m*G);
    for (int p=0; p<d; p+=G) {
        for (int i=0; i<m; ++i) {
            float* row = w+i*d+p;
            Byte* ptr = dst+((i*d+p)/G)*bytes<B>;
            auto [s,b] = search<B>(row,diag+p);
            if (!(s>0 && std::isfinite(s) && std::isfinite(b))) return false;
            write_half(ptr,s);
            write_half(ptr+2,b);
            Byte q[G];
            for (int j=0; j<G; ++j) {
                q[j] = std::clamp(std::nearbyint((row[j]-b)/s),0.f,limit<B>);
                float y = b+s*q[j];
                float e = err[i*G+j] = row[j]-y;
                const float* a = u+(p+j)*d+p;
                for (int k=j&~3; k<G; k+=4)
                    vst1q_f32(row+k,vfmaq_n_f32(vld1q_f32(row+k),vld1q_f32(a+k),e));
                row[j] = y;
            }
            emit<B>(ptr+4,q);
        }
        if (p+G<d) cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,d-p-G,G,
            1,err.data(),G,u+p*d+p+G,d,1,w+p+G,d);
    }
    return true;
}

// X and dY have already been multiplied by the same student affinities.
// H = X^T X + prior + ridge I. Optional debug returns [W*, U] before GPTQ.
template<int B>
int fit(const float* w, float* y, Byte* dst, int m, int d, const float* x, int n,
        const float* dy, const float* prior, float ridge, float alpha, float* debug,
        bool parallelRows) {
    std::vector<float> u(size_t(d)*d), diag(d);
    if (int info=factor(d,x,n,prior,ridge,u.data(),diag.data())) return info;
    std::copy_n(w,size_t(m)*d,y);
    if (dy && n && alpha!=0) {
        std::vector<float> z(x,x+size_t(n)*d);
        for (auto op : {CblasTrans,CblasNoTrans})
            cblas_strmm(CblasRowMajor,CblasRight,CblasUpper,op,CblasNonUnit,
                        n,d,1,u.data(),d,z.data(),d);
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,m,d,n,alpha,dy,m,z.data(),d,1,y,d);
    }
    if (debug) {
        std::copy_n(y,size_t(m)*d,debug);
        std::copy(u.begin(),u.end(),debug+size_t(m)*d);
    }
    for (int j=0; j<d; ++j) {
        float* a = u.data()+j*d;
        float f = -1.f/a[j];
        for (int k=j; k<d; ++k) a[k] *= f;
    }
    constexpr int tile=128;
    auto update = [&](int i) {
        return compensate<B>(y+i*d,dst+size_t(i)*d/group<B>*bytes<B>,
                             std::min(tile,m-i),d,u.data(),diag.data());
    };
    if (parallelRows) {
        std::atomic_bool valid{true};
        auto ok = &valid;
        dispatch_apply((m+tile-1)/tile,DISPATCH_APPLY_AUTO,^(size_t i) {
            SingleThread scope;
            if (!update(int(i)*tile)) ok->store(false);
        });
        if (!valid) return -1;
    } else {
        for (int i=0; i<m; i+=tile) if (!update(i)) return -1;
    }
    return 0;
}
} // namespace

#define SIMPLE(NAME,B) \
extern "C" bool NAME(const float* x, size_t count, Byte* dst, const float* diag, int width) { \
    return simple<B>(x,count,dst,diag,width); \
}
SIMPLE(fit_q4_clip_ls_batch,4)
SIMPLE(fit_q6_batch,6)
SIMPLE(fit_q8_batch,8)
#undef SIMPLE

extern "C" bool fit_ple_q4_batch(const float* x, size_t rows, Byte* dst) {
    return simple<-4>(x,rows*8,dst,nullptr,128);
}

#define GPTAQ(NAME,B) \
extern "C" void NAME(const float* w, float* y, Byte* dst, int count, int m, int d, \
        const float* x, const int* bounds, const float* dy, const float* prior, \
        const float* ridge, float alpha, int* status, float* debug) { \
    dispatch_apply(count,DISPATCH_APPLY_AUTO,^(size_t t) { \
        SingleThread scope; \
        size_t k=bounds[t], off=t*m*d; \
        status[t]=fit<B>(w+off,y+off,dst+off/group<B>*bytes<B>,m,d,x+k*d,bounds[t+1]-k, \
                        dy ? dy+k*m : nullptr,prior,ridge[t],alpha,debug,count==1); \
    }); \
}
GPTAQ(fit_q4_gptaq_batch,4)
GPTAQ(fit_q6_gptq_batch,6)
#undef GPTAQ
