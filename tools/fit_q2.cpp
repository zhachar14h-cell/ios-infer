// Batched version of audit_layout.fit_q2. Vectorize across candidate trims,
// never across the source-order binary64 sum. Compile with -ffp-contract=off.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {
double half(double x) {
    // Round directly from binary64, even on CPUs which lower double -> half
    // via float. The FP16 quantum is a power of two, including for subnormals.
    if (std::abs(x) >= 65520.) return INFINITY;
    const int shift = std::max(-24, std::ilogb(std::max(std::abs(x), 0x1p-14)) - 10);
    return std::ldexp(std::nearbyint(std::ldexp(x, -shift)), shift);
}
double code(double x, double b, double s) {
    return std::clamp(std::nearbyint((x-b)/s), 0., 3.);
}
}

extern "C" bool fit_q2_batch(const double *src, std::size_t groups, unsigned char *out,
                             bool refine, const double *weights, std::size_t groupsPerRow) {
    for (std::size_t g = 0; g < groups; ++g, src += 64, out += 20) {
        const double *w = weights ? weights + (g % groupsPerRow)*64 : nullptr;
        const auto [low, high] = std::minmax_element(src, src+64);
        const double delta = *high - *low;
        double scales[33];
        for (int k = 0; k <= 32; ++k)
            scales[k] = delta == 0 ? 1. : half(std::max(0x1p-24, delta*(64-k)/192));
        double error = INFINITY, s = 0, b = 0;
        for (int i = 0; i <= (delta ? 16 : 0); ++i) {
            const double bias = half(*low + delta*i/64);
            if (!std::isfinite(bias)) continue;
            double scores[17] = {};
            for (int n = 0; n < 64; ++n) {
                for (int j = 0; j <= 16; ++j) {
                    const double scale = scales[i+j];
                    const double q = code(src[n], bias, scale);
                    const double diff = src[n] - (scale*q + bias);
                    scores[j] += (diff*diff) * (w ? w[n] : 1.);
                }
            }
            for (int j = 0; j <= 16; ++j) {
                if (scores[j] < error && std::isfinite(scales[i+j])) {
                    error = scores[j];
                    s = scales[i+j];
                    b = bias;
                }
            }
        }
        if (!s) return false;
        // Solve against the current codes. Score the codes the reader will
        // actually see after rounding both parameters to binary16.
        for (int iter = 0; refine && delta && iter < 2; ++iter) {
            double mass = 0, x = 0, q = 0, qq = 0, qx = 0;
            for (int n = 0; n < 64; ++n) {
                const double weight = w ? w[n] : 1.;
                const double c = code(src[n], b, s);
                mass += weight;
                x += weight*src[n];
                q += weight*c;
                qq += weight*c*c;
                qx += weight*c*src[n];
            }
            const double det = mass*qq - q*q;
            if (det <= 0) break;
            const double slope = (mass*qx - q*x)/det;
            const double scale = half(std::max(0x1p-24, slope));
            const double bias = half((x - slope*q)/mass);
            if (!std::isfinite(scale) || !std::isfinite(bias)) break;
            double score = 0;
            for (int n = 0; n < 64; ++n) {
                const double diff = src[n] - (scale*code(src[n], bias, scale) + bias);
                score += (diff*diff) * (w ? w[n] : 1.);
            }
            if (!(score < error)) break;
            error = score;
            s = scale;
            b = bias;
        }
        const _Float16 params[] = {static_cast<_Float16>(s), static_cast<_Float16>(b)};
        __builtin_memcpy(out, params, 4);
        for (int lane = 0; lane < 4; ++lane) {
            uint32_t word = 0;
            for (int j = 0; j < 16; ++j) {
                auto q = delta ? static_cast<uint32_t>(code(src[lane*16+j], b, s)) : 0;
                word |= q << (2*j);
            }
            __builtin_memcpy(out + 4 + lane*4, &word, 4);
        }
    }
    return true;
}

// The Hessian path is independent of fit_q2_batch, including its clip search.
// One slice (a column group) is reused across all the rows of a matrix.
namespace {
struct Params {
    double s, b;
    bool operator==(const Params &) const = default;
};
struct GridPoint {
    Params p;
    double error;
};

double diagonal_loss(const double *x, const double *d, Params p) {
    double total = 0;
    for (int i = 0; i < 64; ++i) {
        const double diff = x[i] - (p.s*code(x[i], p.b, p.s) + p.b);
        total += (diff*diff)*d[i];
    }
    return total;
}

// AArch64 converts double directly to FP16 (fcvt h, d).
double rounded(double value) {
#ifdef __aarch64__
    return static_cast<_Float16>(value);
#else
    return half(value);
#endif
}

// Crossing threshold t=b+(k+.5)s changes squared error by 2s*min(0,t-x).
// A histogram bounds each of the three sums of these hinges in O(1). Outside
// t's bin the suffix moments give the exact sum. Within that bin, replacing
// x by its weighted mean gives an upper bound by concavity. Its error is at
// most mass*width/4 (the maximum gap between a hinge and its secant).
// Re-score all possible top-four clips, including ties, in source order.
int grid_search(const double *x, const double *d, GridPoint *top, bool &constant) {
    const auto [low, high] = std::minmax_element(x, x+64);
    const double lo = *low, hi = *high, delta = hi-lo;
    if (!std::isfinite(delta)) return 0;
    constant = delta == 0;
    if (constant) {
        const double b = rounded(lo);
        if (!std::isfinite(b)) return 0;
        top[0] = {{1., b}, 0.};
        return 1;
    }
    constexpr int bins = 128;
    struct Moment { double w, wx; };
    Moment suffix[bins+1] = {};
    const double factor = bins/std::max(delta, 0x1p-900);
    const auto bin = [&](double v) {
        return static_cast<int>(std::clamp((v-lo)*factor, 0., double(bins-1)));
    };
    double xx = 0;
    for (int n = 0; n < 64; ++n) {
        if (!std::isfinite(x[n])) return 0;
        Moment &m = suffix[bin(x[n])];
        m.w += d[n];
        m.wx += d[n]*x[n];
        xx += d[n]*x[n]*x[n];
    }
    for (int n = bins-2; n >= 0; --n) {
        suffix[n].w += suffix[n+1].w;
        suffix[n].wx += suffix[n+1].wx;
    }
    double scales[33];
    for (int j = 0; j <= 32; ++j)
        scales[j] = rounded(std::max(0x1p-24, delta*(64-j)/192));
    GridPoint grid[289];
    double shortlist[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
    int count = 0;
    for (int i = 0; i <= 16; ++i) {
        const double b = rounded(lo+delta*i/64);
        if (!std::isfinite(b)) continue;
        const double initial = xx+b*(b*suffix[0].w-2*suffix[0].wx);
        for (int j = 0; j <= 16; ++j) {
            const double s = scales[i+j];
            if (!std::isfinite(s) || (j && s == scales[i+j-1])) continue;
            double change = 0, uncertain = 0;
            for (int k = 0; k < 3; ++k) {
                const double t = b+(k+.5)*s;
                const int n = bin(t);
                const Moment a = suffix[n], z = suffix[n+1];
                change += std::min(t*a.w-a.wx, t*z.w-z.wx);
                uncertain += a.w-z.w;
            }
            const double upper = initial+2*s*change;
            grid[count++] = {{s, b}, upper-s*uncertain*(delta/(2*bins))};
            if (upper < shortlist[3]) {
                int n = 3;
                while (n && upper < shortlist[n-1]) {
                    shortlist[n] = shortlist[n-1];
                    --n;
                }
                shortlist[n] = upper;
            }
        }
    }
    int used = 0;
    const double peak = std::max({std::abs(lo), std::abs(hi), 0x1p-24});
    const double guard = 1e-11*suffix[0].w*peak*peak;
    // If fewer than four distinct pairs survived (collapsed FP16 grid),
    // visit all remaining clips as well.
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < count; ++i) {
            if ((grid[i].error > shortlist[3]+guard) != (pass == 1)) continue;
            const Params p = grid[i].p;
            int n = 0;
            while (n < used && !(p == top[n].p)) ++n;
            if (n != used) continue;
            const double score = diagonal_loss(x, d, p);
            if (!std::isfinite(score) || (used == 4 && score >= top[3].error)) continue;
            n = std::min(used, 3);
            while (n && score < top[n-1].error) {
                top[n] = top[n-1];
                --n;
            }
            top[n] = {p, score};
            if (used < 4) ++used;
        }
        if (used == 4) break;
    }
    return used;
}

Params diagonal_refine(const double *x, const double *d, GridPoint base) {
    for (int iter = 0; iter < 2; ++iter) {
        double mass = 0, wx = 0, q = 0, qq = 0, qx = 0;
        for (int i = 0; i < 64; ++i) {
            const double c = code(x[i], base.p.b, base.p.s);
            mass += d[i];
            wx += d[i]*x[i];
            q += d[i]*c;
            qq += d[i]*c*c;
            qx += d[i]*c*x[i];
        }
        const double det = mass*qq-q*q;
        if (det <= 0) break;
        const double slope = (mass*qx-q*wx)/det;
        const Params p{rounded(std::max(0x1p-24, slope)), rounded((wx-slope*q)/mass)};
        if (!std::isfinite(p.s) || !std::isfinite(p.b) || p == base.p) break;
        const double score = diagonal_loss(x, d, p);
        if (!(score < base.error)) break;
        base = {p, score};
    }
    return base.p;
}

struct Solution {
    Params p;
    uint8_t q[64];
};

void independent(const double *x, Solution &sol) {
    for (int i = 0; i < 64; ++i)
        sol.q[i] = static_cast<uint8_t>(code(x[i], sol.p.b, sol.p.s));
}

// Direct quadratic form for the final monotonicity check.
double quad_loss(const double *x, const float *H, const Solution &sol) {
#ifdef __clang__
#pragma clang fp contract(fast)
#endif
    double e[64];
    for (int i = 0; i < 64; ++i)
        e[i] = x[i] - (sol.p.s*sol.q[i] + sol.p.b);
    double loss = 0;
    for (int i = 0; i < 64; ++i) {
        double he = 0;
#ifdef __clang__
#pragma clang loop vectorize(enable) interleave_count(4)
#endif
        for (int j = 0; j < 64; ++j) he += H[64*i+j]*e[j];
        loss += e[i]*he;
    }
    return loss;
}

// Advance several grid candidates in lockstep to shorten the serial dependency
// chain. Each SIMD lane still follows its own 64-column act_order solve.
template<int N>
void gptq(const float *ordered, const float *U, const int32_t *perm, Solution (&trials)[N]) {
    float v[64][N];
    for (int k = 0; k < 64; ++k)
        for (int i = 0; i < N; ++i) v[k][i] = ordered[k];
    for (int k = 0; k < 64; ++k) {
        const float *row = U+64*k;
        float err[N];
        for (int i = 0; i < N; ++i) {
            const Params p = trials[i].p;
            const double qk = code(v[k][i], p.b, p.s);
            const float wh = static_cast<float>(p.s*qk+p.b);
            trials[i].q[perm[k]] = static_cast<uint8_t>(qk);
            err[i] = (v[k][i]-wh)/row[k];
        }
        // Earlier lanes are dead. Round the start down for a SIMD-aligned
        // tail even for one trial.
        for (int j = N == 1 ? (k & ~3) : k+1; j < 64; ++j)
            for (int i = 0; i < N; ++i) v[j][i] -= err[i]*row[j];
    }
}

void pack_solution(unsigned char *out, const Solution &sol) {
    const _Float16 params[] = {static_cast<_Float16>(sol.p.s), static_cast<_Float16>(sol.p.b)};
    __builtin_memcpy(out, params, 4);
    for (int lane = 0; lane < 4; ++lane) {
        uint32_t word = 0;
        for (int j = 0; j < 16; ++j) word |= uint32_t(sol.q[16*lane+j]) << (2*j);
        __builtin_memcpy(out + 4 + lane*4, &word, 4);
    }
}
}

extern "C" bool fit_q2_hessian_batch(const double *src, std::size_t groups, unsigned char *out,
                                     const float *hessians, const int32_t *perms,
                                     const float *chol_inv_u, std::size_t groupsPerSlice) {
    if (!groupsPerSlice || !src || !out || !hessians || !perms || !chol_inv_u) return false;
    for (std::size_t loc = 0; loc < std::min(groupsPerSlice, groups); ++loc) {
        const float *H = hessians + loc*4096, *U = chol_inv_u + loc*4096;
        const int32_t *perm = perms + loc*64;
        double d[64], h1[64], trace = 0, mass = 0;
        uint64_t seen = 0;
        for (int i = 0; i < 64; ++i) {
            if (unsigned(perm[i]) >= 64 || !(U[i*65] > 0)) return false;
            seen |= uint64_t(1) << perm[i];
            trace += (d[i] = H[i*65]);
            double sum = 0;
            for (int j = 0; j < 64; ++j) sum += H[i*64+j];
            mass += (h1[i] = sum);
        }
        if (seen != UINT64_MAX) return false;
        if (trace <= 0) std::fill_n(d, 64, 1.);
        for (std::size_t g = loc; g < groups; g += groupsPerSlice) {
            const double *x = src+g*64;
            GridPoint top[4];
            bool constant;
            const int count = grid_search(x, d, top, constant);
            if (!count) return false;
            if (constant) {
                pack_solution(out+g*20, {top[0].p, {}});
                continue;
            }
            Solution base{diagonal_refine(x, d, top[0]), {}};
            independent(x, base);
            if (trace <= 0) {
                pack_solution(out+g*20, base);
                continue;
            }
            // Nearby clips typically change only a handful of codes. Reuse
            // H*e_base and H*q_base, applying one symmetric row per changed
            // column. Retain the winning H*q for both 2x2 solves.
            double he_base[64], hbase[64], hbest[64], residual[64], codes[64];
            for (int i = 0; i < 64; ++i) {
                codes[i] = base.q[i];
                residual[i] = x[i]-(base.p.s*codes[i]+base.p.b);
            }
            double baseline = 0;
            for (int i = 0; i < 64; ++i) {
                double ax = 0, aq = 0;
#ifdef __clang__
#pragma clang loop vectorize(enable) interleave_count(4)
#endif
                for (int j = 0; j < 64; ++j) {
                    ax += H[64*i+j]*residual[j];
                    aq += H[64*i+j]*codes[j];
                }
                baseline += residual[i]*ax;
                he_base[i] = ax;
                hbest[i] = hbase[i] = aq;
            }
            Solution best = base;
            double best_err = baseline;
            auto check = [&](const Solution &trial) {
                double hq[64];
                __builtin_memcpy(hq, hbase, sizeof(hq));
                for (int j = 0; j < 64; ++j) {
                    const int delta = int(trial.q[j])-int(base.q[j]);
                    if (delta)
                        for (int i = 0; i < 64; ++i) hq[i] += delta*double(H[64*j+i]);
                }
                const auto [s, b] = trial.p;
                double loss = 0;
#ifdef __clang__
#pragma clang loop vectorize(enable) interleave_count(4)
#endif
                for (int i = 0; i < 64; ++i) {
                    const double e = x[i]-(s*trial.q[i]+b);
                    const double he = he_base[i]+(base.p.s*hbase[i]-s*hq[i])+(base.p.b-b)*h1[i];
                    loss += e*he;
                }
                if (loss < best_err) {
                    best_err = loss;
                    best = trial;
                    __builtin_memcpy(hbest, hq, sizeof(hq));
                }
            };
            float ordered[64];
            for (int i = 0; i < 64; ++i) ordered[i] = static_cast<float>(x[perm[i]]);
            auto score = [&](Solution &trial) {
                check(trial);
                if (!(trial.p == base.p)) {
                    independent(x, trial);
                    check(trial);
                }
            };
            Params candidates[5] = {base.p};
            int n = 1;
            for (int i = 0; i < count; ++i)
                if (!(top[i].p == base.p)) candidates[n++] = top[i].p;
            auto try_candidates = [&]<int N>(const Params *ps) {
                Solution trials[N];
                for (int i = 0; i < N; ++i) trials[i].p = ps[i];
                gptq(ordered, U, perm, trials);
                for (auto &trial : trials) score(trial);
            };
            if (n == 5) try_candidates.operator()<5>(candidates);
            else if (n == 4) try_candidates.operator()<4>(candidates);
            else for (int i = 0; i < n; ++i) try_candidates.operator()<1>(candidates+i);

            double x1 = 0;
            for (int i = 0; i < 64; ++i) x1 += x[i]*h1[i];
            for (int iter = 0; iter < 2; ++iter) {
                double qq = 0, q1 = 0, xq = 0;
                for (int i = 0; i < 64; ++i) {
                    qq += best.q[i]*hbest[i];
                    q1 += best.q[i]*h1[i];
                    xq += x[i]*hbest[i];
                }
                const double det = mass*qq-q1*q1;
                if (!(det > 0)) break;
                const Params p{rounded(std::max(0x1p-24, (mass*xq-q1*x1)/det)),
                               rounded((qq*x1-q1*xq)/det)};
                if (!std::isfinite(p.s) || !std::isfinite(p.b) || p == best.p) break;
                const double previous = best_err;
                try_candidates.operator()<1>(&p);
                if (best_err == previous) break; // same best_q gives the same next solve
            }
            if (best_err < baseline && !(quad_loss(x, H, best) < baseline)) best = base;
            pack_solution(out+g*20, best);
        }
    }
    return true;
}
