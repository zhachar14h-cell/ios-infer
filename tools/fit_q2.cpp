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
