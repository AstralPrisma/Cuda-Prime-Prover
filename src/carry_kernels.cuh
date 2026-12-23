// SPDX-License-Identifier: MIT
// Balanced-Signed 2.5-Conv Carry, Multi-Chunk Resolve/Patch, Fused Lucas Sub, and GPU MR Helpers.
// - Zero CALL instructions (no warp==0 conditional shuffles!), zero local/stack spills.
// - Signed carry bias = 1ull << 62 -> 100% overflow-safe for ALL scale_a < 2^30 and ALL g in [16..23]!
// - Supports arbitrary nb > 1024 (>50M bits) via multi-chunk block resolver + parallel patcher.
// - Fuses Lucas V0*V1 - P*Qk and V^2 - 2*Qk directly into crt_cyclic_add_carry_signed_kernel!
#pragma once
#include "ntt_core.cuh"
#include <limits>

namespace cpprove {
namespace ntt_detail {

struct FastCarryMap { int64_t base, thresh; };

struct alignas(64) DlbSlot {
    uint64_t state;       // (epoch << 2) | (1=LOCAL, 2=PREFIX)
    uint64_t loc_base;
    uint64_t loc_thresh;
    uint64_t pref_base;
    uint64_t pref_thresh;
    uint64_t pad[3];
};

__device__ __forceinline__ uint64_t dlb_ld_acq_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
}
__device__ __forceinline__ void dlb_st_rel_u64(uint64_t* ptr, uint64_t v) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(v));
}
__device__ __forceinline__ uint64_t dlb_ld_cg_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
}

__host__ __device__ __forceinline__ int64_t eval_fcm(const FastCarryMap& m, int64_t x) {
    return m.base + static_cast<int64_t>(x >= m.thresh);
}
__host__ __device__ __forceinline__ FastCarryMap compose_fcm(const FastCarryMap& left, const FastCarryMap& right) {
    if (right.thresh <= left.base)     return FastCarryMap{right.base + 1, INT64_MAX};
    if (right.thresh >  left.base + 1) return FastCarryMap{right.base,     INT64_MAX};
    return FastCarryMap{right.base, left.thresh};
}
__device__ __forceinline__ FastCarryMap shfl_up_fcm(FastCarryMap v, int d) {
    return FastCarryMap{__shfl_up_sync(0xFFFFFFFFu, v.base, d), __shfl_up_sync(0xFFFFFFFFu, v.thresh, d)};
}
__device__ __forceinline__ FastCarryMap warp_scan_fcm(FastCarryMap v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        FastCarryMap prev = shfl_up_fcm(v, off);
        if (lane >= off) v = compose_fcm(prev, v);
    }
    return v;
}

__device__ __forceinline__ uint64_t crt2_shoup_fast(uint32_t a, uint32_t b) {
#if KBN_OPT_IMNMX
    a = min(a, a - kP0);
    b = min(b, b - kP1);
    uint32_t diff = b - a;
    diff = min(diff, diff + kP1);
    uint32_t t = diff * 15u - __umulhi(diff, 68u) * kP1;
    t = min(t, t - kP1);
#else
    if (a >= kP0) a -= kP0;
    if (b >= kP1) b -= kP1;
    const uint32_t diff = (b >= a) ? (b - a) : (b + kP1 - a);
    uint32_t t = diff * 15u - __umulhi(diff, 68u) * kP1;
    if (t >= kP1) t -= kP1;
#endif
    return static_cast<uint64_t>(a) + static_cast<uint64_t>(kP0) * static_cast<uint64_t>(t);
}

static constexpr uint64_t kSignedCrtBias = 1ull << 59;
static constexpr uint64_t kSignedValBias = 1ull << 62;

__device__ __forceinline__ uint64_t crt2_signed_biased_fast(uint32_t a, uint32_t b) {
    const uint64_t u = crt2_shoup_fast(a, b);
    const uint64_t base = u + kSignedCrtBias;
    return (u > kHalfP0P1) ? (base - kP0P1) : base;
}

__device__ __forceinline__ int swiz64_4(int k) { return k ^ ((k >> 4) & 3); }
__device__ __forceinline__ int swiz32_4(int k) { return k ^ ((k >> 5) & 3); }

__global__ void advance_bit_cursor_kernel(uint32_t* cursor, uint32_t delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *cursor += delta;
}

template<int CarryBlk, bool ThreeDigit>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : ((CarryBlk == 512) ? 6 : 8))
void crt_linear_scale_carry_signed_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int32_t* __restrict__ out_i32, FastCarryMap* __restrict__ block_maps,
    int coeff_count, int out_len, int g, uint32_t scale_a, uint32_t add0,
    const uint64_t* __restrict__ exp_msb_words = nullptr, const uint32_t* __restrict__ bit_cursor = nullptr,
    uint32_t bit_off = 0u, const uint32_t* __restrict__ scale_ptr = nullptr) {
    if (exp_msb_words != nullptr) {
        const uint32_t bidx = *bit_cursor + bit_off;
        scale_a = (((exp_msb_words[bidx >> 6] >> (bidx & 63u)) & 1ull) != 0ull) ? (*scale_ptr) : 1u;
    } else if (scale_ptr != nullptr) {
        scale_a = *scale_ptr;
    }
    constexpr int BT = CarryBlk >> 2;
    constexpr int NW = BT >> 5;
    const int b = blockIdx.x;
    const int b_start = b * CarryBlk;
    if (b_start >= out_len) return;
    const int b_len = min(CarryBlk, out_len - b_start);
    const int active_threads = b_len >> 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int32_t half_i = static_cast<int32_t>(1u << (g - 1));
    const int g2 = g << 1;
    const int g3 = ThreeDigit ? 0 : (g2 + g);
    const int64_t Bp = static_cast<int64_t>(1ull << (ThreeDigit ? (59 - g2) : (59 - g3)));
    const int64_t val_shift_carry = static_cast<int64_t>(1ull << (62 - g));

    __shared__ uint64_t shc[CarryBlk];
    __shared__ uint64_t warp_tail[NW > 1 ? NW : 1][3];
    __shared__ FastCarryMap warp_agg[NW > 1 ? NW : 1];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) {
            const int gi = b_start + k;
            shc[swiz64_4(k)] = (gi < coeff_count) ? crt2_signed_biased_fast(r0[gi], r1[gi]) : kSignedCrtBias;
        }
    }
    __syncthreads();

    uint64_t loc[4];
    uint64_t t3 = kSignedCrtBias, t2 = kSignedCrtBias, t1 = kSignedCrtBias;
    if (tid < active_threads) {
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) loc[j] = shc[swiz64_4(t4 + j)];
        t3 = loc[1]; t2 = loc[2]; t1 = loc[3];
    }
    uint64_t u3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t u2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1);
    uint64_t u1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if constexpr (NW > 1) {
        if (lane == 31 && tid < active_threads) {
            warp_tail[warp][0] = t3; warp_tail[warp][1] = t2; warp_tail[warp][2] = t1;
        }
        __syncthreads();
    }

    uint32_t ud[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            auto ld = [&](int off) {
                const int gi = b_start - off;
                return (gi >= 0 && gi < coeff_count) ? crt2_signed_biased_fast(r0[gi], r1[gi]) : kSignedCrtBias;
            };
            if constexpr (!ThreeDigit) u3 = ld(3);
            u2 = ld(2); u1 = ld(1);
        } else if constexpr (NW > 1) {
            if (lane == 0) {
                if constexpr (!ThreeDigit) u3 = warp_tail[warp - 1][0];
                u2 = warp_tail[warp - 1][1]; u1 = warp_tail[warp - 1][2];
            }
        }
        int64_t carry = (b == 0 && tid == 0) ? static_cast<int64_t>(add0) : 0ll;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint64_t u0 = loc[j];
            int64_t si;
            if constexpr (ThreeDigit) {
                si = static_cast<int64_t>(u0 & mask) + static_cast<int64_t>((u1 >> g) & mask)
                   + (static_cast<int64_t>(u2 >> g2) - Bp);
            } else {
                si = static_cast<int64_t>(u0 & mask) + static_cast<int64_t>((u1 >> g) & mask)
                   + static_cast<int64_t>((u2 >> g2) & mask) + (static_cast<int64_t>(u3 >> g3) - Bp);
                u3 = u2;
            }
            u2 = u1; u1 = u0;
            const int64_t val = si * static_cast<int64_t>(scale_a) + carry + static_cast<int64_t>(half_i);
            const uint64_t vu = static_cast<uint64_t>(val) + kSignedValBias;
            ud[j] = static_cast<uint32_t>(vu & mask);
            carry = static_cast<int64_t>(vu >> g) - val_shift_carry;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_min = (ud[3] == 0u), high_max = (ud[3] == mask);
        uint64_t low_val = static_cast<uint64_t>(ud[0]) | (static_cast<uint64_t>(ud[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(ud[2]) << g2); r_pow <<= g; }
        else { high_min &= (ud[2] == 0u); high_max &= (ud[2] == mask); }
        if (high_min)      mp = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
        else if (high_max) mp = FastCarryMap{carry,        static_cast<int64_t>(r_pow - low_val)};
        else               mp = FastCarryMap{carry,        INT64_MAX};
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NW > 1) {
        const int num_warps = (active_threads + 31) >> 5;
        const int last_lane = min(31, active_threads - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            FastCarryMap acc = warp_agg[0];
            for (int w = 1; w < num_warps; ++w) { acc = compose_fcm(acc, warp_agg[w]); warp_agg[w] = acc; }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_fcm(warp_agg[warp - 1], wscan);
    }
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    int32_t* sh32 = reinterpret_cast<int32_t*>(shc);
    if (tid < active_threads) {
        int64_t cin = 0ll;
        if (tid > 0) {
            FastCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
            cin = eval_fcm(excl, 0ll);
        }
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cin != 0ll) {
                const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(ud[j]) + cin) + kSignedValBias;
                ud[j] = static_cast<uint32_t>(vu & mask);
                cin = static_cast<int64_t>(vu >> g) - val_shift_carry;
            }
            sh32[swiz32_4(t4 + j)] = static_cast<int32_t>(ud[j]) - half_i;
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) out_i32[b_start + k] = sh32[swiz32_4(k)];
    }
}

// Single-pass Decoupled-Lookback Linear Carry (Signed, 1<<62 bias, 0 CALL, eliminates resolve_and_patch<false>!)
template<int CarryBlk, bool ThreeDigit>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : ((CarryBlk == 512) ? 6 : 8))
void crt_linear_scale_carry_dlb_signed_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int32_t* __restrict__ out_i32, uint64_t* __restrict__ dlb_ctrl, DlbSlot* __restrict__ dlb_slots,
    int coeff_count, int out_len, int nb, int g, uint32_t scale_a, uint32_t add0,
    const uint64_t* __restrict__ exp_msb_words = nullptr, const uint32_t* __restrict__ bit_cursor = nullptr,
    uint32_t bit_off = 0u, const uint32_t* __restrict__ scale_ptr = nullptr) {
    if (exp_msb_words != nullptr) {
        const uint32_t bidx = *bit_cursor + bit_off;
        scale_a = (((exp_msb_words[bidx >> 6] >> (bidx & 63u)) & 1ull) != 0ull) ? (*scale_ptr) : 1u;
    } else if (scale_ptr != nullptr) {
        scale_a = *scale_ptr;
    }
    constexpr int BT = CarryBlk >> 2;
    constexpr int NW = BT >> 5;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ int sh_b;
    __shared__ uint64_t sh_ep;
    __shared__ int64_t sh_cin_b;
    __shared__ FastCarryMap sh_blk_map;
    if (tid == 0) {
        sh_b = static_cast<int>(atomicAdd(reinterpret_cast<unsigned int*>(dlb_ctrl), 1u));
        sh_ep = dlb_ld_acq_u64(dlb_ctrl + 1);
    }
    __syncthreads();
    const int b = sh_b;
    const uint64_t ep = sh_ep;
    const int b_start = b * CarryBlk;
    const int b_len = min(CarryBlk, out_len - b_start);
    const int active_threads = b_len >> 2;
    const uint32_t mask = (1u << g) - 1u;
    const int32_t half_i = static_cast<int32_t>(1u << (g - 1));
    const int g2 = g << 1;
    const int g3 = ThreeDigit ? 0 : (g2 + g);
    const int64_t Bp = static_cast<int64_t>(1ull << (ThreeDigit ? (59 - g2) : (59 - g3)));
    const int64_t val_shift_carry = static_cast<int64_t>(1ull << (62 - g));

    __shared__ uint64_t shc[CarryBlk];
    __shared__ uint64_t warp_tail[NW > 1 ? NW : 1][3];
    __shared__ FastCarryMap warp_agg[NW > 1 ? NW : 1];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) {
            const int gi = b_start + k;
            shc[swiz64_4(k)] = (gi < coeff_count) ? crt2_signed_biased_fast(r0[gi], r1[gi]) : kSignedCrtBias;
        }
    }
    __syncthreads();

    uint64_t loc[4];
    uint64_t t3 = kSignedCrtBias, t2 = kSignedCrtBias, t1 = kSignedCrtBias;
    if (tid < active_threads) {
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) loc[j] = shc[swiz64_4(t4 + j)];
        t3 = loc[1]; t2 = loc[2]; t1 = loc[3];
    }
    uint64_t u3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t u2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1);
    uint64_t u1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if constexpr (NW > 1) {
        if (lane == 31 && tid < active_threads) {
            warp_tail[warp][0] = t3; warp_tail[warp][1] = t2; warp_tail[warp][2] = t1;
        }
        __syncthreads();
    }

    uint32_t ud[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            auto ld = [&](int off) {
                const int gi = b_start - off;
                return (gi >= 0 && gi < coeff_count) ? crt2_signed_biased_fast(r0[gi], r1[gi]) : kSignedCrtBias;
            };
            if constexpr (!ThreeDigit) u3 = ld(3);
            u2 = ld(2); u1 = ld(1);
        } else if constexpr (NW > 1) {
            if (lane == 0) {
                if constexpr (!ThreeDigit) u3 = warp_tail[warp - 1][0];
                u2 = warp_tail[warp - 1][1]; u1 = warp_tail[warp - 1][2];
            }
        }
        int64_t carry = (b == 0 && tid == 0) ? static_cast<int64_t>(add0) : 0ll;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint64_t u0 = loc[j];
            int64_t si;
            if constexpr (ThreeDigit) {
                si = static_cast<int64_t>(u0 & mask) + static_cast<int64_t>((u1 >> g) & mask)
                   + (static_cast<int64_t>(u2 >> g2) - Bp);
            } else {
                si = static_cast<int64_t>(u0 & mask) + static_cast<int64_t>((u1 >> g) & mask)
                   + static_cast<int64_t>((u2 >> g2) & mask) + (static_cast<int64_t>(u3 >> g3) - Bp);
                u3 = u2;
            }
            u2 = u1; u1 = u0;
            const int64_t val = si * static_cast<int64_t>(scale_a) + carry + static_cast<int64_t>(half_i);
            const uint64_t vu = static_cast<uint64_t>(val) + kSignedValBias;
            ud[j] = static_cast<uint32_t>(vu & mask);
            carry = static_cast<int64_t>(vu >> g) - val_shift_carry;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_min = (ud[3] == 0u), high_max = (ud[3] == mask);
        uint64_t low_val = static_cast<uint64_t>(ud[0]) | (static_cast<uint64_t>(ud[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(ud[2]) << g2); r_pow <<= g; }
        else { high_min &= (ud[2] == 0u); high_max &= (ud[2] == mask); }
        if (high_min)      mp = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
        else if (high_max) mp = FastCarryMap{carry,        static_cast<int64_t>(r_pow - low_val)};
        else               mp = FastCarryMap{carry,        INT64_MAX};
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NW > 1) {
        const int num_warps = (active_threads + 31) >> 5;
        const int last_lane = min(31, active_threads - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            FastCarryMap acc = warp_agg[0];
            for (int w = 1; w < num_warps; ++w) { acc = compose_fcm(acc, warp_agg[w]); warp_agg[w] = acc; }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_fcm(warp_agg[warp - 1], wscan);
    }
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (tid == active_threads - 1) sh_blk_map = total_incl;
    __syncthreads();

    if (tid == 0) {
        const FastCarryMap my_loc = sh_blk_map;
        if (b == 0) {
            dlb_slots[0].pref_base = static_cast<uint64_t>(my_loc.base);
            dlb_slots[0].pref_thresh = static_cast<uint64_t>(my_loc.thresh);
            dlb_st_rel_u64(&dlb_slots[0].state, (ep << 2) | 2ull);
            sh_cin_b = 0ll;
        } else {
            dlb_slots[b].loc_base = static_cast<uint64_t>(my_loc.base);
            dlb_slots[b].loc_thresh = static_cast<uint64_t>(my_loc.thresh);
            dlb_st_rel_u64(&dlb_slots[b].state, (ep << 2) | 1ull);
            bool have_agg = false;
            FastCarryMap agg{0ll, INT64_MAX};
            for (int p = b - 1; p >= 0; --p) {
                uint64_t st;
                do { st = dlb_ld_acq_u64(&dlb_slots[p].state); } while ((st >> 2) != ep);
                if ((st & 3ull) == 2ull) {
                    FastCarryMap pm{static_cast<int64_t>(dlb_ld_cg_u64(&dlb_slots[p].pref_base)),
                                    static_cast<int64_t>(dlb_ld_cg_u64(&dlb_slots[p].pref_thresh))};
                    agg = have_agg ? compose_fcm(pm, agg) : pm;
                    break;
                } else {
                    FastCarryMap lm{static_cast<int64_t>(dlb_ld_cg_u64(&dlb_slots[p].loc_base)),
                                    static_cast<int64_t>(dlb_ld_cg_u64(&dlb_slots[p].loc_thresh))};
                    agg = have_agg ? compose_fcm(lm, agg) : lm;
                    have_agg = true;
                }
            }
            const FastCarryMap my_pref = compose_fcm(agg, my_loc);
            dlb_slots[b].pref_base = static_cast<uint64_t>(my_pref.base);
            dlb_slots[b].pref_thresh = static_cast<uint64_t>(my_pref.thresh);
            dlb_st_rel_u64(&dlb_slots[b].state, (ep << 2) | 2ull);
            sh_cin_b = eval_fcm(agg, 0ll);
        }
        if (b == nb - 1) {
            dlb_st_rel_u64(dlb_ctrl, 0ull);
            dlb_st_rel_u64(dlb_ctrl + 1, ep + 1ull);
        }
    }
    __syncthreads();

    int32_t* sh32 = reinterpret_cast<int32_t*>(shc);
    if (tid < active_threads) {
        const int64_t cin_b = sh_cin_b;
        int64_t cin = (tid == 0) ? cin_b : eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, cin_b);
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cin != 0ll) {
                const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(ud[j]) + cin) + kSignedValBias;
                ud[j] = static_cast<uint32_t>(vu & mask);
                cin = static_cast<int64_t>(vu >> g) - val_shift_carry;
            }
            sh32[swiz32_4(t4 + j)] = static_cast<int32_t>(ud[j]) - half_i;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) out_i32[b_start + k] = sh32[swiz32_4(k)];
    }
}

// Half-length cyclic carry: S = (q*N + T_lo + (HasThi ? T_hi : 0) + sub_scale * sub_i32) mod (R - 1)!
//   - Standard mont(): HasThi=true, sub_i32=nullptr (sub_scale=0)
//   - Fast decode():   HasThi=false, sub_i32=nullptr (skips Conv 1 completely!)
//   - Fused Lucas:     HasThi=true, sub_i32=P_term or Qk, sub_scale in {-1, +1, -2, +2} -> ZERO addsub_mod_2n kernels!
template<int CarryBlk, bool ThreeDigit, bool HasThi, bool HasSub>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : ((CarryBlk == 512) ? 6 : 8))
void crt_cyclic_add_carry_signed_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    const int32_t* __restrict__ t_i32,
    const int32_t* __restrict__ sub_i32, int sub_scale,
    int32_t* __restrict__ out_i32, FastCarryMap* __restrict__ block_maps,
    int m_len, int g) {
    constexpr int BT = CarryBlk >> 2;
    constexpr int NW = BT >> 5;
    const int b = blockIdx.x;
    const int b_start = b * CarryBlk;
    if (b_start >= m_len) return;
    const int b_len = min(CarryBlk, m_len - b_start);
    const int active_threads = b_len >> 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int32_t half_i = static_cast<int32_t>(1u << (g - 1));
    const int g2 = g << 1;
    const int g3 = ThreeDigit ? 0 : (g2 + g);
    const int64_t Bp = static_cast<int64_t>(1ull << (ThreeDigit ? (59 - g2) : (59 - g3)));
    const int64_t val_shift_carry = static_cast<int64_t>(1ull << (62 - g));

    __shared__ uint64_t shc[CarryBlk];
    __shared__ int32_t sht[CarryBlk];
    __shared__ uint64_t warp_tail[NW > 1 ? NW : 1][3];
    __shared__ FastCarryMap warp_agg[NW > 1 ? NW : 1];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) {
            const int gi = b_start + k;
            shc[swiz64_4(k)] = crt2_signed_biased_fast(r0[gi], r1[gi]);
            int32_t tv = t_i32[gi];
            if constexpr (HasThi) tv += t_i32[m_len + gi];
            if constexpr (HasSub) tv += sub_scale * sub_i32[gi];
            sht[swiz32_4(k)] = tv;
        }
    }
    __syncthreads();

    uint64_t loc[4];
    uint64_t t3 = kSignedCrtBias, t2 = kSignedCrtBias, t1 = kSignedCrtBias;
    if (tid < active_threads) {
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) loc[j] = shc[swiz64_4(t4 + j)];
        t3 = loc[1]; t2 = loc[2]; t1 = loc[3];
    }
    uint64_t u3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t u2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1);
    uint64_t u1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if constexpr (NW > 1) {
        if (lane == 31 && tid < active_threads) {
            warp_tail[warp][0] = t3; warp_tail[warp][1] = t2; warp_tail[warp][2] = t1;
        }
        __syncthreads();
    }

    uint32_t ud[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            auto ld = [&](int off) {
                int gi = b_start - off;
                if (gi < 0) gi += m_len;
                return crt2_signed_biased_fast(r0[gi], r1[gi]);
            };
            if constexpr (!ThreeDigit) u3 = ld(3);
            u2 = ld(2); u1 = ld(1);
        } else if constexpr (NW > 1) {
            if (lane == 0) {
                if constexpr (!ThreeDigit) u3 = warp_tail[warp - 1][0];
                u2 = warp_tail[warp - 1][1]; u1 = warp_tail[warp - 1][2];
            }
        }
        const int t4 = tid << 2;
        int64_t carry = 0ll;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint64_t u0 = loc[j];
            int64_t si;
            if constexpr (ThreeDigit) {
                si = static_cast<int64_t>(u0 & mask) + static_cast<int64_t>((u1 >> g) & mask)
                   + (static_cast<int64_t>(u2 >> g2) - Bp);
            } else {
                si = static_cast<int64_t>(u0 & mask) + static_cast<int64_t>((u1 >> g) & mask)
                   + static_cast<int64_t>((u2 >> g2) & mask) + (static_cast<int64_t>(u3 >> g3) - Bp);
                u3 = u2;
            }
            u2 = u1; u1 = u0;
            const int64_t val = si + static_cast<int64_t>(sht[swiz32_4(t4 + j)]) + carry + static_cast<int64_t>(half_i);
            const uint64_t vu = static_cast<uint64_t>(val) + kSignedValBias;
            ud[j] = static_cast<uint32_t>(vu & mask);
            carry = static_cast<int64_t>(vu >> g) - val_shift_carry;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_min = (ud[3] == 0u), high_max = (ud[3] == mask);
        uint64_t low_val = static_cast<uint64_t>(ud[0]) | (static_cast<uint64_t>(ud[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(ud[2]) << g2); r_pow <<= g; }
        else { high_min &= (ud[2] == 0u); high_max &= (ud[2] == mask); }
        if (high_min)      mp = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
        else if (high_max) mp = FastCarryMap{carry,        static_cast<int64_t>(r_pow - low_val)};
        else               mp = FastCarryMap{carry,        INT64_MAX};
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NW > 1) {
        const int num_warps = (active_threads + 31) >> 5;
        const int last_lane = min(31, active_threads - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            FastCarryMap acc = warp_agg[0];
            for (int w = 1; w < num_warps; ++w) { acc = compose_fcm(acc, warp_agg[w]); warp_agg[w] = acc; }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_fcm(warp_agg[warp - 1], wscan);
    }
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (tid < active_threads) {
        int64_t cin = 0ll;
        if (tid > 0) {
            FastCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
            cin = eval_fcm(excl, 0ll);
        }
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cin != 0ll) {
                const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(ud[j]) + cin) + kSignedValBias;
                ud[j] = static_cast<uint32_t>(vu & mask);
                cin = static_cast<int64_t>(vu >> g) - val_shift_carry;
            }
            sht[swiz32_4(t4 + j)] = static_cast<int32_t>(ud[j]) - half_i;
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) out_i32[b_start + k] = sht[swiz32_4(k)];
    }
}

// Single-kernel fused resolve + patch (nb <= 1024, 0 CALL instructions!)
template<bool CyclicWrap, int CarryBlk>
__global__ void resolve_and_patch_signed_kernel(
    const FastCarryMap* __restrict__ block_maps,
    int32_t* __restrict__ out_i32,
    int out_len, int num_blocks, int g) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int num_warps = (num_blocks + 31) >> 5;
    const uint32_t mask = (1u << g) - 1u;
    const int32_t half_i = static_cast<int32_t>(1u << (g - 1));
    const int64_t val_shift_carry = static_cast<int64_t>(1ull << (62 - g));

    __shared__ FastCarryMap warp_agg[32];
    __shared__ int64_t sh_wrap;
    __shared__ uint32_t sh_full_cnt, sh_part_cnt, sh_first_stop;
    __shared__ int sh_full_blk[1024], sh_part_blk[1024];
    __shared__ int32_t sh_full_val[1024], sh_part_c[1024];

    if (tid == 0) { sh_wrap = 0ll; sh_full_cnt = 0u; sh_part_cnt = 0u; }
    __syncthreads();

    FastCarryMap v = (tid < num_blocks) ? block_maps[tid] : FastCarryMap{0ll, INT64_MAX};
    FastCarryMap wscan = warp_scan_fcm(v, lane);
    const int last_lane = min(31, num_blocks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    // Unconditional warp_scan outside if(warp==0) -> 0 CALL trampolines!
    FastCarryMap wa = (warp == 0 && lane < num_warps) ? warp_agg[lane] : FastCarryMap{0ll, INT64_MAX};
    wa = warp_scan_fcm(wa, lane);
    if (warp == 0 && lane < num_warps) warp_agg[lane] = wa;
    if constexpr (CyclicWrap) {
        if (warp == 0 && lane == num_warps - 1) {
            const int64_t w1 = eval_fcm(wa, 0ll);
            sh_wrap = eval_fcm(wa, w1);
        }
    }
    __syncthreads();

    FastCarryMap total_incl = (warp > 0 && tid < num_blocks) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (tid < num_blocks) {
        const int64_t wrap_in = CyclicWrap ? sh_wrap : 0ll;
        int64_t cin = wrap_in;
        if (tid > 0) {
            FastCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
            cin = eval_fcm(excl, wrap_in);
        }
        if (cin != 0ll) {
            const int b_start = tid * CarryBlk;
            const int b_end = min(out_len, b_start + CarryBlk);
            const int head_end = min(b_end, b_start + 4);
            int64_t c = cin;
            for (int i = b_start; i < head_end && c != 0ll; ++i) {
                const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(out_i32[i]) + static_cast<int64_t>(half_i) + c) + kSignedValBias;
                out_i32[i] = static_cast<int32_t>(vu & mask) - half_i;
                c = static_cast<int64_t>(vu >> g) - val_shift_carry;
            }
            if (c != 0ll && head_end < b_end) {
                const bool full_prop = (c > 0ll && v.thresh >= 1ll && cin >= v.thresh) ||
                                       (c < 0ll && v.thresh <= 0ll && cin < v.thresh);
                if (full_prop) {
                    const uint32_t slot = atomicAdd(&sh_full_cnt, 1u);
                    sh_full_blk[slot] = tid;
                    sh_full_val[slot] = (c > 0ll) ? (-half_i) : (half_i - 1);
                } else {
                    const uint32_t slot = atomicAdd(&sh_part_cnt, 1u);
                    sh_part_blk[slot] = tid;
                    sh_part_c[slot] = static_cast<int32_t>(c);
                }
            }
        }
    }
    __syncthreads();

    const uint32_t full_cnt = sh_full_cnt;
    if (full_cnt > 0u) {
        constexpr int RemQuads = (CarryBlk - 4) >> 2;
        const int total_quads = static_cast<int>(full_cnt) * RemQuads;
        for (int qidx = tid; qidx < total_quads; qidx += blockDim.x) {
            const int fi = qidx / RemQuads;
            const int qoff = qidx - fi * RemQuads;
            const int pos = sh_full_blk[fi] * CarryBlk + 4 + (qoff << 2);
            const int32_t fv = sh_full_val[fi];
            if (pos + 4 <= out_len) *reinterpret_cast<int4*>(out_i32 + pos) = make_int4(fv, fv, fv, fv);
            else for (int p = pos; p < out_len; ++p) out_i32[p] = fv;
        }
    }

    const uint32_t part_cnt = sh_part_cnt;
    for (uint32_t pi = 0; pi < part_cnt; ++pi) {
        const int blk = sh_part_blk[pi];
        const int32_t c_in = sh_part_c[pi];
        const int b_start = blk * CarryBlk;
        const int b_len = min(CarryBlk, out_len - b_start);
        const int active_threads = b_len >> 2;
        if (tid == 0) sh_first_stop = static_cast<uint32_t>(active_threads);
        __syncthreads();

        int32_t d[4];
        const int32_t prop_val = (c_in > 0) ? (half_i - 1) : (-half_i);
        if (tid >= 1 && tid < active_threads) {
            const int base = b_start + (tid << 2);
            bool all_prop = true;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { d[j] = out_i32[base + j]; all_prop &= (d[j] == prop_val); }
            if (!all_prop) atomicMin(&sh_first_stop, static_cast<uint32_t>(tid));
        }
        __syncthreads();

        const int stop_tid = static_cast<int>(sh_first_stop);
        if (tid >= 1 && tid < active_threads) {
            const int base = b_start + (tid << 2);
            const int32_t fill_v = (c_in > 0) ? (-half_i) : (half_i - 1);
            if (tid < stop_tid) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) out_i32[base + j] = fill_v;
            } else if (tid == stop_tid) {
                int64_t c = static_cast<int64_t>(c_in);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (c == 0ll) break;
                    const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(d[j]) + static_cast<int64_t>(half_i) + c) + kSignedValBias;
                    out_i32[base + j] = static_cast<int32_t>(vu & mask) - half_i;
                    c = static_cast<int64_t>(vu >> g) - val_shift_carry;
                }
            }
        }
        __syncthreads();
    }
}

// Multi-chunk resolver + parallel patcher for arbitrary nb > 1024 (>10.48M..188M bits, 0 CALL!)
template<bool CyclicWrap>
__global__ void resolve_signed_block_cin_kernel(
    const FastCarryMap* __restrict__ block_maps,
    int64_t* __restrict__ block_cin_out,
    int num_blocks, int chunk, int active_chunks) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int start = tid * chunk, end = min(num_blocks, start + chunk);
    const int num_warps = (active_chunks + 31) >> 5;
    __shared__ FastCarryMap warp_agg[32];
    __shared__ int64_t sh_wrap;
    FastCarryMap v{0ll, INT64_MAX};
    if (start < end) {
        v = block_maps[start];
        for (int i = start + 1; i < end; ++i) v = compose_fcm(v, block_maps[i]);
    }
    FastCarryMap wscan = warp_scan_fcm(v, lane);
    const int last_lane = min(31, active_chunks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();
    FastCarryMap wa = (warp == 0 && lane < num_warps) ? warp_agg[lane] : FastCarryMap{0ll, INT64_MAX};
    wa = warp_scan_fcm(wa, lane);
    if (warp == 0 && lane < num_warps) warp_agg[lane] = wa;
    if constexpr (CyclicWrap) {
        if (warp == 0 && lane == num_warps - 1) {
            const int64_t w1 = eval_fcm(wa, 0ll);
            sh_wrap = eval_fcm(wa, w1);
        }
    }
    __syncthreads();
    FastCarryMap total_incl = (warp > 0 && tid < active_chunks) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (start < end) {
        const int64_t wrap_in = CyclicWrap ? sh_wrap : 0ll;
        int64_t cin = wrap_in;
        if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, wrap_in);
        for (int i = start; i < end; ++i) {
            block_cin_out[i] = cin;
            if (i + 1 < end) cin = eval_fcm(block_maps[i], cin);
        }
    }
}

template<int CarryBlk>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : 6)
void patch_signed_carry_kernel(
    int32_t* __restrict__ out_i32, const int64_t* __restrict__ block_cin, int out_len, int g) {
    const int b = blockIdx.x;
    const int64_t cin0 = block_cin[b];
    if (cin0 == 0ll) return;
    const int b_start = b * CarryBlk;
    if (b_start >= out_len) return;
    const int b_len = min(CarryBlk, out_len - b_start);
    const int active_threads = b_len >> 2, tid = threadIdx.x;
    const uint32_t mask = (1u << g) - 1u;
    const int32_t half_i = static_cast<int32_t>(1u << (g - 1));
    const int64_t val_shift_carry = static_cast<int64_t>(1ull << (62 - g));

    __shared__ int32_t sh_carry_from_t0;
    __shared__ uint32_t sh_first_stop;
    if (tid == 0) {
        int64_t c = cin0;
        for (int j = 0; j < 4 && c != 0ll; ++j) {
            const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(out_i32[b_start + j]) + static_cast<int64_t>(half_i) + c) + kSignedValBias;
            out_i32[b_start + j] = static_cast<int32_t>(vu & mask) - half_i;
            c = static_cast<int64_t>(vu >> g) - val_shift_carry;
        }
        sh_carry_from_t0 = static_cast<int32_t>(c);
        sh_first_stop = static_cast<uint32_t>(active_threads);
    }
    __syncthreads();
    const int32_t c_in = sh_carry_from_t0;
    if (c_in == 0) return;

    int32_t d[4];
    const int32_t prop_val = (c_in > 0) ? (half_i - 1) : (-half_i);
    if (tid >= 1 && tid < active_threads) {
        const int base = b_start + (tid << 2);
        bool all_prop = true;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { d[j] = out_i32[base + j]; all_prop &= (d[j] == prop_val); }
        if (!all_prop) atomicMin(&sh_first_stop, static_cast<uint32_t>(tid));
    }
    __syncthreads();
    const int stop_tid = static_cast<int>(sh_first_stop);
    if (tid >= 1 && tid < active_threads) {
        const int base = b_start + (tid << 2);
        const int32_t fill_v = (c_in > 0) ? (-half_i) : (half_i - 1);
        if (tid < stop_tid) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) out_i32[base + j] = fill_v;
        } else if (tid == stop_tid) {
            int64_t c = static_cast<int64_t>(c_in);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (c == 0ll) break;
                const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(d[j]) + static_cast<int64_t>(half_i) + c) + kSignedValBias;
                out_i32[base + j] = static_cast<int32_t>(vu & mask) - half_i;
                c = static_cast<int64_t>(vu >> g) - val_shift_carry;
            }
        }
    }
}

// Fast coalesced balanced-signed linear add/sub/negate: out = scale_a * a + scale_b * b (exact in (-R/2, R/2)!)
// Used for occasional non-fused adds (e.g., 2*V1 - P*V0 or general-Q UVQ); 0 CALL, 100% coalesced!
template<int CarryBlk>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : ((CarryBlk == 512) ? 6 : 8))
void linear_comb_signed_kernel(
    const int32_t* __restrict__ a, int sa,
    const int32_t* __restrict__ b, int sb,
    int32_t* __restrict__ out_i32, FastCarryMap* __restrict__ block_maps,
    int m_len, int g) {
    constexpr int BT = CarryBlk >> 2;
    constexpr int NW = BT >> 5;
    const int blk = blockIdx.x, b_start = blk * CarryBlk;
    if (b_start >= m_len) return;
    const int b_len = min(CarryBlk, m_len - b_start);
    const int active_threads = b_len >> 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int32_t half_i = static_cast<int32_t>(1u << (g - 1));
    const int g2 = g << 1;
    const int64_t val_shift_carry = static_cast<int64_t>(1ull << (62 - g));

    __shared__ int32_t sh[CarryBlk];
    __shared__ FastCarryMap warp_agg[NW > 1 ? NW : 1];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) {
            const int gi = b_start + k;
            int32_t v = (sa != 0 && a != nullptr) ? (sa * a[gi]) : 0;
            if (sb != 0 && b != nullptr) v += sb * b[gi];
            sh[swiz32_4(k)] = v;
        }
    }
    __syncthreads();

    uint32_t ud[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        const int t4 = tid << 2;
        int64_t carry = 0ll;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t val = static_cast<int64_t>(sh[swiz32_4(t4 + j)]) + carry + static_cast<int64_t>(half_i);
            const uint64_t vu = static_cast<uint64_t>(val) + kSignedValBias;
            ud[j] = static_cast<uint32_t>(vu & mask);
            carry = static_cast<int64_t>(vu >> g) - val_shift_carry;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_min = (ud[3] == 0u), high_max = (ud[3] == mask);
        uint64_t low_val = static_cast<uint64_t>(ud[0]) | (static_cast<uint64_t>(ud[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(ud[2]) << g2); r_pow <<= g; }
        else { high_min &= (ud[2] == 0u); high_max &= (ud[2] == mask); }
        if (high_min)      mp = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
        else if (high_max) mp = FastCarryMap{carry,        static_cast<int64_t>(r_pow - low_val)};
        else               mp = FastCarryMap{carry,        INT64_MAX};
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NW > 1) {
        const int num_warps = (active_threads + 31) >> 5;
        const int last_lane = min(31, active_threads - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            FastCarryMap acc = warp_agg[0];
            for (int w = 1; w < num_warps; ++w) { acc = compose_fcm(acc, warp_agg[w]); warp_agg[w] = acc; }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_fcm(warp_agg[warp - 1], wscan);
    }
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (tid < active_threads) {
        int64_t cin = 0ll;
        if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, 0ll);
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cin != 0ll) {
                const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(ud[j]) + cin) + kSignedValBias;
                ud[j] = static_cast<uint32_t>(vu & mask);
                cin = static_cast<int64_t>(vu >> g) - val_shift_carry;
            }
            sh[swiz32_4(t4 + j)] = static_cast<int32_t>(ud[j]) - half_i;
        }
        if (tid == active_threads - 1) block_maps[blk] = total_incl;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) out_i32[b_start + k] = sh[swiz32_4(k)];
    }
}

__global__ void zero_tail_kernel(uint32_t* dst, int from, int to) {
    const int i = from + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < to) dst[i] = 0u;
}
__global__ void check_all_zero_kernel(const uint32_t* a, int m_len, uint32_t* nonzero_flag) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m_len && a[i] != 0u) atomicOr(nonzero_flag, 1u);
}

// GPU-resident Miller-Rabin exact equality test in balanced-signed Montgomery domain:
// Since |a| < N after mont(), a === +R (mod N) iff a == +R_pos or a == +R_neg (= R_pos - N),
// and a === -R (mod N) iff a == -R_pos or a == -R_neg (= N - R_pos)!
// Sets bit 0..3 of diff_mask if a != target[0..3], then kernel 2 records hit!
__global__ void mr_check_diff_kernel(
    const int32_t* __restrict__ a,
    const int32_t* __restrict__ t_pos1_a, const int32_t* __restrict__ t_pos1_b,
    const int32_t* __restrict__ t_neg1_a, const int32_t* __restrict__ t_neg1_b,
    int m_len, uint32_t* __restrict__ diff_mask) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m_len) return;
    const int32_t v = a[i];
    uint32_t m = 0u;
    if (v != t_pos1_a[i]) m |= 1u;
    if (v != t_pos1_b[i]) m |= 2u;
    if (v != t_neg1_a[i]) m |= 4u;
    if (v != t_neg1_b[i]) m |= 8u;
    if (m != 0u) atomicOr(diff_mask, m);
}

// Latch first MR hit into hit_result (0 = none yet, 1 = hit -1 mod N -> PASS, 2 = hit +1 mod N -> COMPOSITE)
__global__ void mr_latch_kernel(uint32_t* diff_mask, uint32_t* hit_result) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint32_t dm = *diff_mask;
        *diff_mask = 0u;
        if (*hit_result == 0u) {
            if (((dm & 4u) == 0u) || ((dm & 8u) == 0u)) *hit_result = 1u;      // hit -1 mod N!
            else if (((dm & 1u) == 0u) || ((dm & 2u) == 0u)) *hit_result = 2u; // hit +1 mod N -> composite!
        }
    }
}

} // namespace ntt_detail
} // namespace cpprove
