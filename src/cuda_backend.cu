// SPDX-License-Identifier: MIT
// Ultra-fast Balanced-Signed 2.5-Conv Half-Length Montgomery REDC + 3-Pass Hybrid NTT CUDA Backend
// for CudaPrimeProver v2:
//   - Balanced-Signed limbs (g <= 23, s <= 21 -> up to 188M bits / 56.8M digits, -25% NTT length!)
//   - 0-spill 4-SM (sm_86/89/100/120) tile512/1024/2048/4096 + Gu in {1..9} + C in {8,16,32} + Occ3
//   - Zero-DIF cached_sq tiles for ALL tile_log in {9,10,11,12}
//   - CarryBlk in {128,256,512,1024} + ThreeDigit specialization + 1<<62 signed bias + nb > 1024 multi-chunk
//   - Fused Lucas subtraction in crt_cyclic_add_carry_signed_kernel (ZERO addsub_mod_2n kernels!)
//   - Fast 2-conv decode() (skips Conv 1 = 2x faster)
//   - Static W=64 device-cursor exponent graph + persistent sliding-window pool + persistent Lucas graphs
//   - GPU-resident mr_square_chain() & batch_mul_mod() + SM-aware coordinate autotuner w/ atomic disk cache
#include "backend.hpp"
#include "carry_kernels.cuh"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace cpprove {
namespace {
using namespace ntt_detail;

// Fast 64-bit word-packed host <-> balanced-signed limb conversions (8x faster than byte-by-byte!)
static void z_to_balanced_limbs_into(const Z& z_in, int g, int count, int32_t* out) {
    if (z_in == 0) {
        std::memset(out, 0, static_cast<size_t>(count) * sizeof(int32_t));
        return;
    }
    const bool neg = (z_in < 0);
    Z tmp_abs;
    const Z* pz = &z_in;
    if (neg) { tmp_abs = -z_in; pz = &tmp_abs; }
    std::vector<uint64_t> words;
    words.reserve((bits(*pz) + 63u) / 64u + 1u);
    export_bits(*pz, std::back_inserter(words), 64, false);

    const uint32_t mask = (1u << g) - 1u;
    const int64_t B = 1ll << g, half = B >> 1;
    int64_t c = 0;
    int idx = 0;
    uint64_t acc = 0;
    int ab = 0;
    auto push_u = [&](uint32_t u) {
        if (idx >= count) return;
        const int64_t v = (neg ? -static_cast<int64_t>(u) : static_cast<int64_t>(u)) + c;
        if (v >= half)      { out[idx++] = static_cast<int32_t>(v - B); c = 1; }
        else if (v < -half) { out[idx++] = static_cast<int32_t>(v + B); c = -1; }
        else                { out[idx++] = static_cast<int32_t>(v);     c = 0; }
    };
    for (uint64_t w : words) {
        if (ab == 0) {
            acc = w; ab = 64;
        } else {
            // Drain enough bits so shifting w left by ab never loses high bits
            while (ab >= g) {
                push_u(static_cast<uint32_t>(acc & mask));
                acc >>= g; ab -= g;
            }
            if (ab + 64 <= 64) {
                acc |= (w << ab); ab += 64;
            } else {
                const uint32_t lo_u = static_cast<uint32_t>((acc | (w << ab)) & mask);
                push_u(lo_u);
                const int used = g - ab;
                acc = w >> used;
                ab = 64 - used;
            }
        }
        while (ab >= g) {
            push_u(static_cast<uint32_t>(acc & mask));
            acc >>= g; ab -= g;
        }
    }
    if (ab > 0) push_u(static_cast<uint32_t>(acc & mask));
    while (idx < count) push_u(0u);
}

static Z limbs_u32_to_z(const std::vector<uint32_t>& l, int g) {
    const size_t total_bits = l.size() * static_cast<size_t>(g);
    std::vector<uint64_t> words((total_bits + 63u) / 64u + 1u, 0ull);
    uint64_t acc = 0; int ab = 0; size_t pos = 0;
    for (uint32_t d : l) {
        if (ab + g < 64) {
            acc |= static_cast<uint64_t>(d) << ab;
            ab += g;
        } else {
            acc |= static_cast<uint64_t>(d) << ab;
            words[pos++] = acc;
            const int spill = 64 - ab;
            acc = (spill < 32) ? (static_cast<uint64_t>(d) >> spill) : 0ull;
            ab = g - spill;
        }
    }
    if (ab > 0) words[pos++] = acc;
    while (pos > 1 && words[pos - 1] == 0ull) --pos;
    if (pos == 0 || (pos == 1 && words[0] == 0ull)) return 0;
    Z z = 0;
    import_bits(z, words.begin(), words.begin() + static_cast<std::ptrdiff_t>(pos), 64, false);
    return z;
}

static Z balanced_limbs_to_z(const int32_t* l, int count, int g) {
    std::vector<uint32_t> pos_u(static_cast<size_t>(count), 0u), neg_u(static_cast<size_t>(count), 0u);
    bool has_neg = false, has_pos = false;
    for (int i = 0; i < count; ++i) {
        if (l[i] > 0) { pos_u[i] = static_cast<uint32_t>(l[i]); has_pos = true; }
        else if (l[i] < 0) { neg_u[i] = static_cast<uint32_t>(-static_cast<int64_t>(l[i])); has_neg = true; }
    }
    Z r = has_pos ? limbs_u32_to_z(pos_u, g) : Z(0);
    if (has_neg) r -= limbs_u32_to_z(neg_u, g);
    return r;
}

static Z mod_inverse_host(const Z& a_in, const Z& n, bool& ok) {
    Z a = mod(a_in, n);
    if (a == 0) { ok = false; return 0; }
    Z t = 0, newt = 1, r = n, newr = a;
    while (newr != 0) {
        Z q, rem;
        fast_divmod(r, newr, q, rem);
        Z tmp_t = t - fast_mul(q, newt); t = std::move(newt); newt = std::move(tmp_t);
        r = std::move(newr); newr = std::move(rem);
    }
    if (r != 1) { ok = false; return 0; }
    if (t < 0) t += n;
    ok = true;
    return t;
}

// Layout autotuner cache (atomic write, keyed by GPU + SM + shape)
struct LayoutChoice {
    int tl_full = 11; bool occ3_full = false;
    int tl_half = 11; bool occ3_half = false;
    int carry_blk = 1024; double us_per_bit = 0.0;
    int top_c_full = 0; int top_c_half = 0;
};

static std::string resolve_cache_path() {
    if (const char* env_p = std::getenv("CPPPROVER_LAYOUT_CACHE")) {
        if (*env_p) return std::string(env_p);
    }
    if (const char* nd = std::getenv("CPPPROVER_NO_CACHE"); nd && std::atoi(nd) != 0) return {};
    std::error_code ec;
    auto td = std::filesystem::temp_directory_path(ec);
    if (ec) return {};
    return (td / "cudaprimeprover_layout_cache_v2.txt").u8string();
}

static std::string make_layout_key(const std::string& gpu_name, int cc_maj, int cc_min, int sm_cnt, int om, int s, int g) {
    std::string gpu;
    for (char ch : gpu_name) {
        unsigned char c = static_cast<unsigned char>(ch);
        if (std::isalnum(c) || c == '-' || c == '_') gpu.push_back(ch);
        else if (gpu.empty() || gpu.back() != '_') gpu.push_back('_');
    }
    while (!gpu.empty() && gpu.back() == '_') gpu.pop_back();
    if (gpu.empty()) gpu = "GPU";
    std::ostringstream oss;
    oss << "cpp_v2r2|" << gpu << "|cc" << cc_maj << cc_min << "|sm" << sm_cnt
        << "|om" << om << "|s" << s << "|g" << g << "|dlb" << CPP_OPT_DLB_CARRY;
    return oss.str();
}

static std::mutex& layout_mutex() { static std::mutex m; return m; }
static std::unordered_map<std::string, LayoutChoice>& layout_mem() {
    static std::unordered_map<std::string, LayoutChoice> mp; return mp;
}

static bool parse_layout_val(const std::string& val, LayoutChoice& out) {
    std::vector<std::string> p; size_t pos = 0;
    while (pos <= val.size()) {
        size_t c = val.find(',', pos);
        if (c == std::string::npos) { p.push_back(val.substr(pos)); break; }
        p.push_back(val.substr(pos, c - pos)); pos = c + 1;
    }
    if (p.size() < 5) return false;
    try {
        int tlf = std::stoi(p[0]), o3f = std::stoi(p[1]), tlh = std::stoi(p[2]), o3h = std::stoi(p[3]), cb = std::stoi(p[4]);
        double us = (p.size() >= 6) ? std::stod(p[5]) : 0.0;
        int cf = (p.size() >= 7) ? std::stoi(p[6]) : 0;
        int ch = (p.size() >= 8) ? std::stoi(p[7]) : 0;
        if (tlf < 5 || tlf > 12 || tlh < 5 || tlh > 12 || (o3f != 0 && o3f != 1) || (o3h != 0 && o3h != 1)) return false;
        if (cb != 128 && cb != 256 && cb != 512 && cb != 1024) return false;
        if (cf != 0 && cf != 8 && cf != 16 && cf != 32) return false;
        if (ch != 0 && ch != 8 && ch != 16 && ch != 32) return false;
        out = LayoutChoice{tlf, o3f == 1, tlh, o3h == 1, cb, us, cf, ch};
        return true;
    } catch (...) { return false; }
}

static bool lookup_layout_cache(const std::string& key, LayoutChoice& out) {
    {
        std::lock_guard<std::mutex> lk(layout_mutex());
        auto it = layout_mem().find(key);
        if (it != layout_mem().end()) { out = it->second; return true; }
    }
    const std::string path = resolve_cache_path();
    if (path.empty()) return false;
    std::ifstream in(std::filesystem::u8path(path));
    if (!in) return false;
    std::string line; bool found = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        size_t eq = line.find('=');
        if (eq != std::string::npos && eq == key.size() && line.compare(0, eq, key) == 0) {
            LayoutChoice parsed{};
            if (parse_layout_val(line.substr(eq + 1), parsed)) { out = parsed; found = true; }
        }
    }
    if (found) {
        std::lock_guard<std::mutex> lk(layout_mutex());
        layout_mem()[key] = out;
    }
    return found;
}

static void save_layout_cache(const std::string& key, const LayoutChoice& lc) {
    {
        std::lock_guard<std::mutex> lk(layout_mutex());
        layout_mem()[key] = lc;
    }
    const std::string path_str = resolve_cache_path();
    if (path_str.empty()) return;
    try {
        const std::filesystem::path dst = std::filesystem::u8path(path_str);
        std::error_code ec;
        if (dst.has_parent_path()) std::filesystem::create_directories(dst.parent_path(), ec);
        std::vector<std::string> kept;
        {
            std::ifstream in(dst);
            std::string line;
            while (std::getline(in, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                size_t eq = line.find('=');
                if (eq != std::string::npos && eq == key.size() && line.compare(0, eq, key) == 0) continue;
                kept.push_back(std::move(line));
            }
        }
        std::ostringstream ent;
        ent << key << "=" << lc.tl_full << "," << (lc.occ3_full ? 1 : 0) << ","
            << lc.tl_half << "," << (lc.occ3_half ? 1 : 0) << ","
            << lc.carry_blk << "," << std::fixed << std::setprecision(3) << lc.us_per_bit
            << "," << lc.top_c_full << "," << lc.top_c_half;
        kept.push_back(ent.str());
        const uint64_t stamp = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
#ifdef _WIN32
        const uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
#else
        const uint64_t pid = static_cast<uint64_t>(getpid());
#endif
        const std::filesystem::path tmp = std::filesystem::u8path(path_str + ".tmp." + std::to_string(pid) + "." + std::to_string(stamp));
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) return;
            for (const auto& l : kept) out << l << "\n";
            out.flush();
            if (!out) { out.close(); std::filesystem::remove(tmp, ec); return; }
        }
#ifdef _WIN32
        if (!MoveFileExW(tmp.wstring().c_str(), dst.wstring().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            std::filesystem::remove(tmp, ec);
#else
        std::filesystem::rename(tmp, dst, ec);
        if (ec) std::filesystem::remove(tmp, ec);
#endif
    } catch (...) {}
}

} // namespace

struct CudaMod::Impl {
    Z modulus, r_mod_n;
    int dev_id = 0, sm_count = 24, cc_maj = 8, cc_min = 9;
    size_t l2_bytes = 0;
    std::string gpu_name;
    int g = 16, m = 32, len = 64, om = 1, s = 5;
    int carry_blk = 1024, nb_m = 1, nb_2m = 1;
    uint32_t total_r_bits = 512;
    cudaStream_t stream = nullptr;
    double squareMilliseconds = 0.0;
    bool tuned = false;

    NttPlan ntt_full, ntt_half;
    uint8_t* work_slab = nullptr;
    int32_t* h_stage = nullptr; // Reusable pinned host staging buffer (m limbs)

    uint32_t *r0 = nullptr, *r1 = nullptr;
    uint32_t *fi0 = nullptr, *fi1 = nullptr;
    uint32_t *hn0 = nullptr, *hn1 = nullptr;
    uint32_t *fr2_0 = nullptr, *fr2_1 = nullptr;
    uint32_t *cmul0 = nullptr, *cmul1 = nullptr;
    uint32_t *t_u32 = nullptr, *q_u32 = nullptr;
    uint32_t *d_a = nullptr, *d_b = nullptr, *d_dec = nullptr;
    uint32_t *d_n_raw = nullptr, *d_ninv_raw = nullptr, *d_r2_raw = nullptr;
    uint32_t *d_one_m = nullptr;
    FastCarryMap* f_maps = nullptr;
    int64_t* f_cin = nullptr;
    uint64_t* dlb_ctrl = nullptr;
    DlbSlot* dlb_slots = nullptr;
    uint32_t* d_flag = nullptr;
    uint32_t* d_scale_val = nullptr;

    // Pacing double-buffered events
    cudaEvent_t pace_ev[2]{nullptr, nullptr};
    bool pace_armed[2]{false, false};
    int pace_slot = 0;
    uint32_t pace_bits = 512;

    // Persistent core graphs (invalidated if autotuner updates layout)
    cudaGraph_t g_sq = nullptr, g_mul = nullptr;
    cudaGraphExec_t e_sq = nullptr, e_mul = nullptr;
    cudaGraph_t g_sq4 = nullptr, g_sq8 = nullptr, g_sq16 = nullptr, g_sq64 = nullptr;
    cudaGraphExec_t e_sq4 = nullptr, e_sq8 = nullptr, e_sq16 = nullptr, e_sq64 = nullptr;
    cudaGraph_t g_sq_scale = nullptr;
    cudaGraphExec_t e_sq_scale = nullptr;
    cudaGraph_t g_win64 = nullptr;
    cudaGraphExec_t e_win64 = nullptr;
    uint64_t* d_exp_msb = nullptr;
    uint32_t* d_bit_cursor = nullptr;
    size_t d_exp_words_cap = 0;

    // Persistent sliding-window pool (ZERO per-branch malloc/graph recapture!)
    uint32_t *win_w0 = nullptr, *win_w1 = nullptr;
    size_t win_entries_cap = 0;
    std::vector<cudaGraph_t> win_mg;
    std::vector<cudaGraphExec_t> win_me;

    // Persistent MR target buffers + check graph
    uint8_t* mr_slab = nullptr;
    int32_t *d_mr_p1a = nullptr, *d_mr_p1b = nullptr, *d_mr_n1a = nullptr, *d_mr_n1b = nullptr;
    uint32_t *d_mr_diff = nullptr, *d_mr_hit = nullptr;
    cudaGraph_t g_mr1 = nullptr, g_mr16 = nullptr;
    cudaGraphExec_t e_mr1 = nullptr, e_mr16 = nullptr;

    // Persistent Lucas slab & cached graphs (ZERO per-branch alloc & graph recapture!)
    uint8_t* lucas_slab = nullptr;
    uint32_t *ld_u = nullptr, *ld_v = nullptr, *ld_qk = nullptr;
    uint32_t *ld_v0 = nullptr, *ld_v1 = nullptr;
    uint32_t *ld_p = nullptr, *ld_pneg = nullptr, *ld_t0 = nullptr, *ld_t1 = nullptr;
    uint32_t *ld_2pos = nullptr, *ld_2neg = nullptr, *ld_pq = nullptr, *ld_2qk = nullptr;
    uint32_t *ld_hu0_c0 = nullptr, *ld_hu0_c1 = nullptr;
    uint32_t *ld_hv0_c0 = nullptr, *ld_hv0_c1 = nullptr;
    uint32_t *ld_hdu0_c0 = nullptr, *ld_hdu0_c1 = nullptr;
    uint32_t *ld_qb_c0 = nullptr, *ld_qb_c1 = nullptr;
    cudaGraph_t lg_v_signed[4]{}, lg_v_gen[2]{}, lg_v_dbl_pos = nullptr, lg_v_dbl_pos16 = nullptr, lg_v_dbl_pos64 = nullptr;
    cudaGraphExec_t le_v_signed[4]{}, le_v_gen[2]{}, le_v_dbl_pos = nullptr, le_v_dbl_pos16 = nullptr, le_v_dbl_pos64 = nullptr;
    cudaGraph_t lg_v_dbl_neg = nullptr;
    cudaGraphExec_t le_v_dbl_neg = nullptr;
    cudaGraph_t lg_v_pos4[16]{}, lg_v_neg3[16]{};
    cudaGraphExec_t le_v_pos4[16]{}, le_v_neg3[16]{};
    cudaGraph_t lg_uvq_s[4]{}, lg_uvq_g[2]{};
    cudaGraphExec_t le_uvq_s[4]{}, le_uvq_g[2]{};

    static size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

    void destroy_graphs() noexcept {
        auto dg = [](cudaGraph_t& gr, cudaGraphExec_t& ex) {
            if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
            if (gr) { cudaGraphDestroy(gr); gr = nullptr; }
        };
        dg(g_sq, e_sq); dg(g_mul, e_mul);
        dg(g_sq4, e_sq4); dg(g_sq8, e_sq8); dg(g_sq16, e_sq16); dg(g_sq64, e_sq64);
        dg(g_sq_scale, e_sq_scale); dg(g_win64, e_win64);
        dg(g_mr1, e_mr1); dg(g_mr16, e_mr16);
        dg(lg_v_dbl_pos, le_v_dbl_pos); dg(lg_v_dbl_pos16, le_v_dbl_pos16);
        dg(lg_v_dbl_pos64, le_v_dbl_pos64); dg(lg_v_dbl_neg, le_v_dbl_neg);
        for (int i = 0; i < 4; ++i) { dg(lg_v_signed[i], le_v_signed[i]); dg(lg_uvq_s[i], le_uvq_s[i]); }
        for (int i = 0; i < 2; ++i) { dg(lg_v_gen[i], le_v_gen[i]); dg(lg_uvq_g[i], le_uvq_g[i]); }
        for (int i = 0; i < 16; ++i) { dg(lg_v_pos4[i], le_v_pos4[i]); dg(lg_v_neg3[i], le_v_neg3[i]); }
        for (size_t i = 0; i < win_me.size(); ++i) dg(win_mg[i], win_me[i]);
        win_mg.clear(); win_me.clear();
    }

    void release() noexcept {
        destroy_graphs();
        for (int i = 0; i < 2; ++i) { if (pace_ev[i]) { cudaEventDestroy(pace_ev[i]); pace_ev[i] = nullptr; } }
        if (d_exp_msb) { cudaFree(d_exp_msb); d_exp_msb = nullptr; d_exp_words_cap = 0; }
        if (d_bit_cursor) { cudaFree(d_bit_cursor); d_bit_cursor = nullptr; }
        if (win_w0) { cudaFree(win_w0); win_w0 = nullptr; }
        if (win_w1) { cudaFree(win_w1); win_w1 = nullptr; }
        win_entries_cap = 0;
        if (mr_slab) { cudaFree(mr_slab); mr_slab = nullptr; }
        if (lucas_slab) { cudaFree(lucas_slab); lucas_slab = nullptr; }
        if (work_slab) { cudaFree(work_slab); work_slab = nullptr; }
        if (h_stage) { cudaFreeHost(h_stage); h_stage = nullptr; }
        ntt_full.release(); ntt_half.release();
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }

    ~Impl() { release(); }

    // ==================== CARRY & RESOLVE DISPATCHERS ====================
    template<bool CyclicWrap, int CB>
    static void launch_resolve_cb(FastCarryMap* maps, int64_t* cin, int32_t* out_i32,
                                  int out_len, int nb, int g_val, cudaStream_t st) {
        if (nb <= 1024) {
            const int th = std::max(std::max(128, CB >> 2), std::min(1024, ((nb + 31) / 32) * 32));
            resolve_and_patch_signed_kernel<CyclicWrap, CB><<<1, th, 0, st>>>(maps, out_i32, out_len, nb, g_val);
        } else {
            const int th = std::max(32, std::min(1024, ((nb + 31) / 32) * 32));
            const int chunk = (nb + th - 1) / th;
            const int active_chunks = (nb + chunk - 1) / chunk;
            resolve_signed_block_cin_kernel<CyclicWrap><<<1, th, 0, st>>>(maps, cin, nb, chunk, active_chunks);
            patch_signed_carry_kernel<CB><<<nb, CB >> 2, 0, st>>>(out_i32, cin, out_len, g_val);
        }
    }

    template<bool CyclicWrap>
    static void launch_resolve_on(int cb, FastCarryMap* maps, int64_t* cin, uint32_t* out_u32,
                                  int out_len, int nb, int g_val, cudaStream_t st) {
        int32_t* out_i32 = reinterpret_cast<int32_t*>(out_u32);
        if (cb == 128)      launch_resolve_cb<CyclicWrap, 128>(maps, cin, out_i32, out_len, nb, g_val, st);
        else if (cb == 256) launch_resolve_cb<CyclicWrap, 256>(maps, cin, out_i32, out_len, nb, g_val, st);
        else if (cb == 512) launch_resolve_cb<CyclicWrap, 512>(maps, cin, out_i32, out_len, nb, g_val, st);
        else                launch_resolve_cb<CyclicWrap, 1024>(maps, cin, out_i32, out_len, nb, g_val, st);
    }

    template<bool D3, int CB>
    static void launch_linear_cb(bool use_dlb, const uint32_t* r0p, const uint32_t* r1p, uint32_t* out_u32,
                                 FastCarryMap* maps, uint64_t* d_ctrl, DlbSlot* d_slots,
                                 int coeff_count, int out_len, int nb, int g_val,
                                 uint32_t scale_a, uint32_t add0, cudaStream_t st,
                                 const uint64_t* exp_msb, const uint32_t* bit_cursor,
                                 uint32_t bit_off, const uint32_t* scale_ptr) {
        if (use_dlb) {
            crt_linear_scale_carry_dlb_signed_kernel<CB, D3><<<nb, CB >> 2, 0, st>>>(
                r0p, r1p, reinterpret_cast<int32_t*>(out_u32), d_ctrl, d_slots,
                coeff_count, out_len, nb, g_val, scale_a, add0, exp_msb, bit_cursor, bit_off, scale_ptr);
        } else {
            crt_linear_scale_carry_signed_kernel<CB, D3><<<nb, CB >> 2, 0, st>>>(
                r0p, r1p, reinterpret_cast<int32_t*>(out_u32), maps, coeff_count, out_len, g_val,
                scale_a, add0, exp_msb, bit_cursor, bit_off, scale_ptr);
        }
    }

    static void launch_linear_carry_on(int cb, int g_val, const uint32_t* r0p, const uint32_t* r1p,
                                       uint32_t* out_u32, FastCarryMap* maps, int64_t* cin,
                                       uint64_t* d_ctrl, DlbSlot* d_slots,
                                       int coeff_count, int out_len, int nb, uint32_t scale_a, uint32_t add0,
                                       cudaStream_t st, const uint64_t* exp_msb = nullptr,
                                       const uint32_t* bit_cursor = nullptr, uint32_t bit_off = 0u,
                                       const uint32_t* scale_ptr = nullptr) {
#if CPP_OPT_THREE_DIGIT
        const bool d3 = (g_val >= 20);
#else
        const bool d3 = (g_val >= 22); // always avoid >=64 shift UB even in ablation!
#endif
#if CPP_OPT_DLB_CARRY
        const bool use_dlb = (nb > 1 && d_ctrl != nullptr && d_slots != nullptr);
#else
        const bool use_dlb = false;
#endif
        if (d3) {
            if (cb == 128)      launch_linear_cb<true, 128>(use_dlb, r0p, r1p, out_u32, maps, d_ctrl, d_slots, coeff_count, out_len, nb, g_val, scale_a, add0, st, exp_msb, bit_cursor, bit_off, scale_ptr);
            else if (cb == 256) launch_linear_cb<true, 256>(use_dlb, r0p, r1p, out_u32, maps, d_ctrl, d_slots, coeff_count, out_len, nb, g_val, scale_a, add0, st, exp_msb, bit_cursor, bit_off, scale_ptr);
            else if (cb == 512) launch_linear_cb<true, 512>(use_dlb, r0p, r1p, out_u32, maps, d_ctrl, d_slots, coeff_count, out_len, nb, g_val, scale_a, add0, st, exp_msb, bit_cursor, bit_off, scale_ptr);
            else                launch_linear_cb<true, 1024>(use_dlb, r0p, r1p, out_u32, maps, d_ctrl, d_slots, coeff_count, out_len, nb, g_val, scale_a, add0, st, exp_msb, bit_cursor, bit_off, scale_ptr);
        } else {
            if (cb == 128)      launch_linear_cb<false, 128>(use_dlb, r0p, r1p, out_u32, maps, d_ctrl, d_slots, coeff_count, out_len, nb, g_val, scale_a, add0, st, exp_msb, bit_cursor, bit_off, scale_ptr);
            else if (cb == 256) launch_linear_cb<false, 256>(use_dlb, r0p, r1p, out_u32, maps, d_ctrl, d_slots, coeff_count, out_len, nb, g_val, scale_a, add0, st, exp_msb, bit_cursor, bit_off, scale_ptr);
            else if (cb == 512) launch_linear_cb<false, 512>(use_dlb, r0p, r1p, out_u32, maps, d_ctrl, d_slots, coeff_count, out_len, nb, g_val, scale_a, add0, st, exp_msb, bit_cursor, bit_off, scale_ptr);
            else                launch_linear_cb<false, 1024>(use_dlb, r0p, r1p, out_u32, maps, d_ctrl, d_slots, coeff_count, out_len, nb, g_val, scale_a, add0, st, exp_msb, bit_cursor, bit_off, scale_ptr);
        }
        if (!use_dlb && nb > 1) launch_resolve_on<false>(cb, maps, cin, out_u32, out_len, nb, g_val, st);
    }

    template<bool D3, bool HasThi, bool HasSub, int CB>
    static void launch_cyclic_cb(const uint32_t* r0p, const uint32_t* r1p, const uint32_t* t_in,
                                 const uint32_t* sub_ptr, int sub_scale, uint32_t* out_u32,
                                 FastCarryMap* maps, int m_len, int nb, int g_val, cudaStream_t st) {
        crt_cyclic_add_carry_signed_kernel<CB, D3, HasThi, HasSub><<<nb, CB >> 2, 0, st>>>(
            r0p, r1p, reinterpret_cast<const int32_t*>(t_in),
            reinterpret_cast<const int32_t*>(sub_ptr), sub_scale,
            reinterpret_cast<int32_t*>(out_u32), maps, m_len, g_val);
    }

    template<bool HasThi, bool HasSub>
    static void launch_cyclic_carry_on(int cb, int g_val, const uint32_t* r0p, const uint32_t* r1p,
                                       const uint32_t* t_in, const uint32_t* sub_ptr, int sub_scale,
                                       uint32_t* out_u32, FastCarryMap* maps, int64_t* cin,
                                       int m_len, int nb, cudaStream_t st) {
#if CPP_OPT_THREE_DIGIT
        const bool d3 = (g_val >= 20);
#else
        const bool d3 = (g_val >= 22);
#endif
        if (d3) {
            if (cb == 128)      launch_cyclic_cb<true, HasThi, HasSub, 128>(r0p, r1p, t_in, sub_ptr, sub_scale, out_u32, maps, m_len, nb, g_val, st);
            else if (cb == 256) launch_cyclic_cb<true, HasThi, HasSub, 256>(r0p, r1p, t_in, sub_ptr, sub_scale, out_u32, maps, m_len, nb, g_val, st);
            else if (cb == 512) launch_cyclic_cb<true, HasThi, HasSub, 512>(r0p, r1p, t_in, sub_ptr, sub_scale, out_u32, maps, m_len, nb, g_val, st);
            else                launch_cyclic_cb<true, HasThi, HasSub, 1024>(r0p, r1p, t_in, sub_ptr, sub_scale, out_u32, maps, m_len, nb, g_val, st);
        } else {
            if (cb == 128)      launch_cyclic_cb<false, HasThi, HasSub, 128>(r0p, r1p, t_in, sub_ptr, sub_scale, out_u32, maps, m_len, nb, g_val, st);
            else if (cb == 256) launch_cyclic_cb<false, HasThi, HasSub, 256>(r0p, r1p, t_in, sub_ptr, sub_scale, out_u32, maps, m_len, nb, g_val, st);
            else if (cb == 512) launch_cyclic_cb<false, HasThi, HasSub, 512>(r0p, r1p, t_in, sub_ptr, sub_scale, out_u32, maps, m_len, nb, g_val, st);
            else                launch_cyclic_cb<false, HasThi, HasSub, 1024>(r0p, r1p, t_in, sub_ptr, sub_scale, out_u32, maps, m_len, nb, g_val, st);
        }
        launch_resolve_on<true>(cb, maps, cin, out_u32, m_len, nb, g_val, st);
    }

    void linear_comb(const uint32_t* a, int sa, const uint32_t* b, int sb, uint32_t* out) {
        auto go = [&](auto cb_tag) {
            constexpr int CB = decltype(cb_tag)::value;
            linear_comb_signed_kernel<CB><<<nb_m, CB >> 2, 0, stream>>>(
                reinterpret_cast<const int32_t*>(a), sa, reinterpret_cast<const int32_t*>(b), sb,
                reinterpret_cast<int32_t*>(out), f_maps, m, g);
        };
        if (carry_blk == 128)      go(std::integral_constant<int, 128>{});
        else if (carry_blk == 256) go(std::integral_constant<int, 256>{});
        else if (carry_blk == 512) go(std::integral_constant<int, 512>{});
        else                       go(std::integral_constant<int, 1024>{});
        if (nb_m > 1) launch_resolve_on<false>(carry_blk, f_maps, f_cin, out, m, nb_m, g, stream);
    }

    void full_mul_mod_R(const uint32_t* x_u32, const uint32_t* c0, const uint32_t* c1,
                        uint32_t* out_u32, uint32_t add0 = 0u) {
        ntt_full.convolve<false, 3>(x_u32, r0, r1, c0, c1, m, stream, m);
        launch_linear_carry_on(carry_blk, g, r0, r1, out_u32, f_maps, f_cin, dlb_ctrl, dlb_slots, 2 * m - 1, m, nb_m, 1u, add0, stream);
    }

    // Core 2.5-Conv Balanced-Signed Montgomery Multiply/Square with optional fused Lucas linear add/sub!
    void mont_on(const NttPlan& npf, const NttPlan& nph, int cb,
                 const uint32_t* x, const uint32_t* y, uint32_t* out,
                 bool square, uint32_t scale_a,
                 const uint32_t* cached0, const uint32_t* cached1,
                 const uint32_t* sub_ptr = nullptr, int sub_scale = 0,
                 const uint64_t* exp_msb = nullptr, const uint32_t* bit_cursor = nullptr,
                 uint32_t bit_off = 0u, const uint32_t* scale_ptr = nullptr) {
        const int l_nb_m  = (m + cb - 1) / cb;
        const int l_nb_2m = (2 * m + cb - 1) / cb;
        if (square && cached0 != nullptr && npf.convolve_cached_sq(r0, r1, cached0, cached1, stream, 2 * m - 1)) {
            // Zero-DIF cached square!
        } else if (square) {
            npf.convolve<true, 3>(x, r0, r1, nullptr, nullptr, m, stream, 2 * m - 1);
        } else if (cached0 != nullptr) {
            npf.convolve<false, 3>(x, r0, r1, cached0, cached1, m, stream, 2 * m - 1);
        } else {
            npf.cache<3>(y, cmul0, cmul1, m, stream);
            npf.convolve<false, 3>(x, r0, r1, cmul0, cmul1, m, stream, 2 * m - 1);
        }
        launch_linear_carry_on(cb, g, r0, r1, t_u32, f_maps, f_cin, dlb_ctrl, dlb_slots, 2 * m - 1, 2 * m, l_nb_2m,
                               scale_a, 0u, stream, exp_msb, bit_cursor, bit_off, scale_ptr);
        npf.convolve<false, 3>(t_u32, r0, r1, fi0, fi1, m, stream, m);
        launch_linear_carry_on(cb, g, r0, r1, q_u32, f_maps, f_cin, dlb_ctrl, dlb_slots, 2 * m - 1, m, l_nb_m, 1u, 0u, stream);
        nph.convolve<false, 4>(q_u32, r0, r1, hn0, hn1, m, stream, m);
        if (sub_ptr != nullptr && sub_scale != 0) {
            launch_cyclic_carry_on<true, true>(cb, g, r0, r1, t_u32, sub_ptr, sub_scale, out, f_maps, f_cin, m, l_nb_m, stream);
        } else {
            launch_cyclic_carry_on<true, false>(cb, g, r0, r1, t_u32, nullptr, 0, out, f_maps, f_cin, m, l_nb_m, stream);
        }
    }

    void mont(const uint32_t* x, const uint32_t* y, uint32_t* out,
              bool square = false, uint32_t scale_a = 1u,
              const uint32_t* cached0 = nullptr, const uint32_t* cached1 = nullptr,
              const uint32_t* sub_ptr = nullptr, int sub_scale = 0) {
        mont_on(ntt_full, ntt_half, carry_blk, x, y, out, square, scale_a, cached0, cached1, sub_ptr, sub_scale);
    }

    void put_raw(uint32_t* dst, const Z& z) {
        ck(cudaStreamSynchronize(stream), "put_raw pre");
        z_to_balanced_limbs_into(z, g, m, h_stage);
        ck(cudaMemcpyAsync(dst, h_stage, static_cast<size_t>(m) * 4, cudaMemcpyHostToDevice, stream), "put_raw");
    }

    void encode(uint32_t* dst, const Z& z) {
        put_raw(dst, mod(z, modulus));
        mont(dst, nullptr, dst, false, 1u, fr2_0, fr2_1);
    }

    Z get_raw(const uint32_t* src) {
        ck(cudaMemcpyAsync(h_stage, src, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToHost, stream), "get_raw");
        ck(cudaStreamSynchronize(stream), "get_raw sync");
        return balanced_limbs_to_z(h_stage, m, g);
    }

    // Fast 2-conv decode (skips Conv 1 completely -> 2.0x faster, zero aliasing via dedicated d_dec!)
    Z decode(const uint32_t* src) {
        ntt_full.convolve<false, 3>(src, r0, r1, fi0, fi1, m, stream, m);
        launch_linear_carry_on(carry_blk, g, r0, r1, q_u32, f_maps, f_cin, dlb_ctrl, dlb_slots, 2 * m - 1, m, nb_m, 1u, 0u, stream);
        ntt_half.convolve<false, 4>(q_u32, r0, r1, hn0, hn1, m, stream, m);
        launch_cyclic_carry_on<false, false>(carry_blk, g, r0, r1, src, nullptr, 0, d_dec, f_maps, f_cin, m, nb_m, stream);
        Z v = get_raw(d_dec);
        while (v < 0) v += modulus;
        while (v >= modulus) v -= modulus;
        return v;
    }

    void pace() {
        ck(cudaEventRecord(pace_ev[pace_slot], stream), "pace rec");
        pace_armed[pace_slot] = true;
        const int prev = pace_slot ^ 1;
        if (pace_armed[prev]) {
            ck(cudaEventSynchronize(pace_ev[prev]), "pace sync");
            pace_armed[prev] = false;
        }
        pace_slot = prev;
    }

    void sync_all() {
        pace_armed[0] = pace_armed[1] = false;
        ck(cudaGetLastError(), "last launch");
        ck(cudaStreamSynchronize(stream), "sync_all");
    }

    void recache_modulus_ntts() {
        ntt_full.cache<3>(d_ninv_raw, fi0, fi1, m, stream);
        ntt_half.cache<4>(d_n_raw, hn0, hn1, m, stream);
        ntt_full.cache<3>(d_r2_raw, fr2_0, fr2_1, m, stream);
    }

    void ensure_base_graphs() {
        if (!e_sq) {
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap sq");
            mont(d_a, d_a, d_a, true);
            ck(cudaStreamEndCapture(stream, &g_sq), "end sq");
            ck(cudaGraphInstantiate(&e_sq, g_sq, nullptr, nullptr, 0), "inst sq");
        }
        if (!e_mul) {
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap mul");
            mont(d_a, d_b, d_a, false);
            ck(cudaStreamEndCapture(stream, &g_mul), "end mul");
            ck(cudaGraphInstantiate(&e_mul, g_mul, nullptr, nullptr, 0), "inst mul");
        }
    }

    void ensure_sq_chain_graphs(unsigned need_bits) {
        ensure_base_graphs();
        auto cap_n = [&](int n, cudaGraph_t& gr, cudaGraphExec_t& ex) {
            if (ex) return;
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap sqN");
            for (int i = 0; i < n; ++i) mont(d_a, d_a, d_a, true, 1u);
            ck(cudaStreamEndCapture(stream, &gr), "end sqN");
            ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "inst sqN");
        };
        if (need_bits >= 4)   cap_n(4, g_sq4, e_sq4);
        if (need_bits >= 8)   cap_n(8, g_sq8, e_sq8);
        if (need_bits >= 16)  cap_n(16, g_sq16, e_sq16);
        if (need_bits >= 64)  cap_n(64, g_sq64, e_sq64);
    }

    // Lazy SM-aware coordinate autotuner + atomic disk cache (0 ms overhead on selftest/multiply!)
    void ensure_tuned() {
        if (tuned) return;
        tuned = true;
        if (s < 9) return;
        const bool no_auto = (std::getenv("CPPPROVER_NO_AUTOTUNE") && std::atoi(std::getenv("CPPPROVER_NO_AUTOTUNE")) != 0);
        int forced_tlf = 0, forced_tlh = 0, forced_cb = 0, forced_o3 = -1;
        if (const char* v = std::getenv("CPPPROVER_FORCE_TILE_FULL")) { int x = std::atoi(v); if (x >= 9 && x <= 12 && x <= s + 1) forced_tlf = x; }
        if (const char* v = std::getenv("CPPPROVER_FORCE_TILE_HALF")) { int x = std::atoi(v); if (x >= 9 && x <= 12 && x <= s) forced_tlh = x; }
        if (const char* v = std::getenv("CPPPROVER_FORCE_CARRY_BLK")) { int x = std::atoi(v); if (x == 128 || x == 256 || x == 512 || x == 1024) forced_cb = x; }
        if (const char* v = std::getenv("CPPPROVER_FORCE_OCC3"))      { forced_o3 = (std::atoi(v) != 0) ? 1 : 0; }

        struct NttCand { int tl; bool occ3; int top_c; };
        auto build_ntt_cands = [&](int ps, int forced_tl) {
            std::vector<NttCand> out;
            if (ps < 9) { out.push_back({ps, false, 32}); return out; }
            const int plen = om * (1 << ps);
            std::vector<int> tls;
            if (forced_tl != 0) tls.push_back(forced_tl);
            else {
                bool any_3p = false;
                for (int tl : {9, 10, 11, 12}) {
                    if (tl > ps) continue;
                    const int Gu = ps - tl;
                    if (Gu == 0 || top_fused_supported(om, Gu, tl)) any_3p = true;
                }
                for (int tl : {9, 10, 11, 12}) {
                    if (tl > ps) continue;
                    const int Gu = ps - tl;
                    if (any_3p && !(Gu == 0 || top_fused_supported(om, Gu, tl))) continue;
                    const int t_ctas = (plen >> tl) * 2;
                    if (t_ctas > sm_count * 16 && tl < 12) continue;
                    if (tl == 12 && t_ctas < sm_count / 2) continue;
                    if (tl == 9 && plen > std::max(98304, sm_count * 1152)) continue;
                    if (tl == 10 && plen > 327680) continue;
                    tls.push_back(tl);
                }
                if (tls.empty()) tls.push_back(std::min(ps, 11));
            }
            for (int tl : tls) {
                const int Gu = ps - tl;
                std::vector<bool> occs;
                if (tl <= 10 || !KBN_OPT_TILE_LB) occs.push_back(false);
                else if (forced_o3 != -1) occs.push_back(forced_o3 == 1);
                else {
                    occs.push_back(false);
                    if (((plen >> tl) * 2) > sm_count * 2) occs.push_back(true);
                }
                std::vector<int> cs;
                if (Gu > 0 && top_fused_supported(om, Gu, tl)) {
#if RGFPS_OPT_TUNE_TOPC
                    cs = valid_top_fused_Cs(om, Gu, tl, sm_count);
#else
                    cs = {select_top_fused_C(om, Gu, tl, sm_count, false)};
#endif
                } else {
                    cs = {32};
                }
                for (bool o3 : occs) for (int c : cs) out.push_back({tl, o3, c});
            }
            return out;
        };

        std::vector<int> cb_cands;
        if (forced_cb != 0) cb_cands.push_back(forced_cb);
        else {
            for (int cb : {128, 256, 512, 1024}) {
                if (m < cb) continue;
                if (m <= 32768 && cb > 512) continue;
                if (m > 32768 && m <= 131072 && cb < 256 && !(cb == 128 && sm_count >= 128 && (2 * m) / 128 <= 1024)) continue;
                if (m > 131072 && cb < 512) continue;
                if (cb == 512 && (2 * m) > 512 * 1024 && (2 * m) <= 1024 * 1024) continue;
                cb_cands.push_back(cb);
            }
            if (cb_cands.empty()) cb_cands.push_back(1024);
        }

        auto full_cands = build_ntt_cands(s + 1, forced_tlf);
        auto half_cands = build_ntt_cands(s, forced_tlh);
        const bool fully_auto = (forced_tlf == 0 && forced_tlh == 0 && forced_cb == 0 && forced_o3 == -1);
        const std::string ckey = make_layout_key(gpu_name, cc_maj, cc_min, sm_count, om, s, g);
        LayoutChoice chosen{full_cands[0].tl, full_cands[0].occ3, half_cands[0].tl, half_cands[0].occ3,
                            cb_cands[0], 0.0, full_cands[0].top_c, half_cands[0].top_c};

        auto in_cands = [&](const LayoutChoice& lc) {
            bool ok_cb = std::find(cb_cands.begin(), cb_cands.end(), lc.carry_blk) != cb_cands.end();
            bool ok_f = false, ok_h = false;
            for (auto& x : full_cands) if (x.tl == lc.tl_full && x.occ3 == lc.occ3_full && (lc.top_c_full == 0 || x.top_c == lc.top_c_full)) ok_f = true;
            for (auto& x : half_cands) if (x.tl == lc.tl_half && x.occ3 == lc.occ3_half && (lc.top_c_half == 0 || x.top_c == lc.top_c_half)) ok_h = true;
            return ok_cb && ok_f && ok_h;
        };

        bool need_tune = !no_auto && (cb_cands.size() > 1 || full_cands.size() > 1 || half_cands.size() > 1);
        if (need_tune && fully_auto && lookup_layout_cache(ckey, chosen) && in_cands(chosen))
            need_tune = false;

        if (need_tune) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            ck(cudaEventCreate(&ev0), "t ev0"); ck(cudaEventCreate(&ev1), "t ev1");
            try {
                std::unordered_map<int, NttPlan> full_pool, half_pool;
                for (auto& fc : full_cands) if (full_pool.find(fc.tl) == full_pool.end()) full_pool[fc.tl].init(om, s + 1, fc.tl, false, fc.occ3 ? 1 : 0, stream, fc.top_c);
                for (auto& hc : half_cands) if (half_pool.find(hc.tl) == half_pool.end()) half_pool[hc.tl].init(om, s, hc.tl, false, hc.occ3 ? 1 : 0, stream, hc.top_c);
                auto apply_c = [](NttPlan& np, const NttCand& c) {
                    np.tile_occ3 = c.occ3;
                    if (np.top_fuse_G > 0 && (c.top_c == 8 || c.top_c == 16 || c.top_c == 32)) np.top_fuse_C = c.top_c;
                };
                int ctlf = -1, ctlh = -1;
                auto ensure_c = [&](const NttPlan& npf, const NttPlan& nph) {
                    if (ctlf != npf.tile_log) { npf.cache<3>(d_ninv_raw, fi0, fi1, m, stream); ctlf = npf.tile_log; }
                    if (ctlh != nph.tile_log) { nph.cache<4>(d_n_raw, hn0, hn1, m, stream); ctlh = nph.tile_log; }
                    ck(cudaStreamSynchronize(stream), "t cache sync");
                };
                ck(cudaMemcpyAsync(d_a, d_one_m, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "t init");
                const int meas_g = (len <= 98304) ? 10 : ((len <= 327680) ? 6 : 4);
                auto time_cand = [&](const NttPlan& npf, const NttPlan& nph, int cb) -> double {
                    ensure_c(npf, nph);
                    cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
                    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "t cap");
                    for (int b = 0; b < 4; ++b) mont_on(npf, nph, cb, d_a, d_a, d_a, true, (b & 1) ? 3u : 1u, nullptr, nullptr);
                    ck(cudaStreamEndCapture(stream, &gr), "t end");
                    ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "t inst");
                    for (int w = 0; w < 2; ++w) ck(cudaGraphLaunch(ex, stream), "t w");
                    ck(cudaStreamSynchronize(stream), "t ws");
                    ck(cudaEventRecord(ev0, stream), "t e0");
                    for (int it = 0; it < meas_g; ++it) ck(cudaGraphLaunch(ex, stream), "t m");
                    ck(cudaEventRecord(ev1, stream), "t e1");
                    ck(cudaEventSynchronize(ev1), "t s1");
                    float ms = 0.0f; ck(cudaEventElapsedTime(&ms, ev0, ev1), "t el");
                    cudaGraphExecDestroy(ex); cudaGraphDestroy(gr);
                    return static_cast<double>(ms);
                };
                const double tot_bits = 2.0 * static_cast<double>(meas_g) * 4.0;
                int best_cb = cb_cands[0];
                if (cb_cands.size() > 1) {
                    const auto& rf = full_cands[full_cands.size() / 2];
                    const auto& rh = half_cands[half_cands.size() / 2];
                    apply_c(full_pool[rf.tl], rf); apply_c(half_pool[rh.tl], rh);
                    std::vector<double> cs(cb_cands.size(), 0.0);
                    for (size_t i = 0; i < cb_cands.size(); ++i) cs[i] += time_cand(full_pool[rf.tl], half_pool[rh.tl], cb_cands[i]);
                    for (size_t i = cb_cands.size(); i-- > 0;) cs[i] += time_cand(full_pool[rf.tl], half_pool[rh.tl], cb_cands[i]);
                    size_t bi = 0; for (size_t i = 1; i < cb_cands.size(); ++i) if (cs[i] < cs[bi]) bi = i;
                    best_cb = cb_cands[bi];
                }
                size_t best_fi = 0;
                if (full_cands.size() > 1) {
                    const auto& rh = half_cands[half_cands.size() / 2];
                    apply_c(half_pool[rh.tl], rh);
                    std::vector<double> fs(full_cands.size(), 0.0);
                    for (size_t i = 0; i < full_cands.size(); ++i) { apply_c(full_pool[full_cands[i].tl], full_cands[i]); fs[i] += time_cand(full_pool[full_cands[i].tl], half_pool[rh.tl], best_cb); }
                    for (size_t i = full_cands.size(); i-- > 0;) { apply_c(full_pool[full_cands[i].tl], full_cands[i]); fs[i] += time_cand(full_pool[full_cands[i].tl], half_pool[rh.tl], best_cb); }
                    for (size_t i = 1; i < full_cands.size(); ++i) if (fs[i] < fs[best_fi]) best_fi = i;
                }
                size_t best_hi = 0; double best_us = 0.0;
                apply_c(full_pool[full_cands[best_fi].tl], full_cands[best_fi]);
                if (half_cands.size() > 1) {
                    std::vector<double> hs(half_cands.size(), 0.0);
                    for (size_t i = 0; i < half_cands.size(); ++i) { apply_c(half_pool[half_cands[i].tl], half_cands[i]); hs[i] += time_cand(full_pool[full_cands[best_fi].tl], half_pool[half_cands[i].tl], best_cb); }
                    for (size_t i = half_cands.size(); i-- > 0;) { apply_c(half_pool[half_cands[i].tl], half_cands[i]); hs[i] += time_cand(full_pool[full_cands[best_fi].tl], half_pool[half_cands[i].tl], best_cb); }
                    for (size_t i = 1; i < half_cands.size(); ++i) if (hs[i] < hs[best_hi]) best_hi = i;
                    best_us = (hs[best_hi] * 1000.0) / tot_bits;
                } else {
                    apply_c(half_pool[half_cands[0].tl], half_cands[0]);
                    best_us = (time_cand(full_pool[full_cands[best_fi].tl], half_pool[half_cands[0].tl], best_cb) * 2000.0) / tot_bits;
                }
                chosen = LayoutChoice{full_cands[best_fi].tl, full_cands[best_fi].occ3, half_cands[best_hi].tl, half_cands[best_hi].occ3,
                                      best_cb, best_us, full_cands[best_fi].top_c, half_cands[best_hi].top_c};
                if (fully_auto) save_layout_cache(ckey, chosen);
                cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            } catch (...) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); throw; }
        }

        const bool changed = (carry_blk != chosen.carry_blk) ||
                             (ntt_full.tile_log != chosen.tl_full || ntt_full.tile_occ3 != chosen.occ3_full ||
                              (chosen.top_c_full > 0 && ntt_full.top_fuse_G > 0 && ntt_full.top_fuse_C != chosen.top_c_full)) ||
                             (ntt_half.tile_log != chosen.tl_half || ntt_half.tile_occ3 != chosen.occ3_half ||
                              (chosen.top_c_half > 0 && ntt_half.top_fuse_G > 0 && ntt_half.top_fuse_C != chosen.top_c_half));
        if (changed) {
            destroy_graphs();
            carry_blk = chosen.carry_blk;
            nb_m  = (m + carry_blk - 1) / carry_blk;
            nb_2m = (2 * m + carry_blk - 1) / carry_blk;
            ntt_full.init(om, s + 1, chosen.tl_full, false, chosen.occ3_full ? 1 : 0, stream, chosen.top_c_full);
            ntt_half.init(om, s, chosen.tl_half, false, chosen.occ3_half ? 1 : 0, stream, chosen.top_c_half);
            recache_modulus_ntts();
            ck(cudaStreamSynchronize(stream), "tune apply sync");
        }
        if (chosen.us_per_bit > 0.5) {
            uint32_t pb = static_cast<uint32_t>(30000.0 / chosen.us_per_bit);
            pace_bits = std::max<uint32_t>(64u, std::min<uint32_t>(2048u, (pb + 63u) & ~63u));
        }
    }

    // ==================== CONSTRUCTOR (SINGLE SLAB + GPU NEWTON + R^2) ====================
    Impl(const Z& N, int device) : modulus(N), dev_id(device) {
        if (N < 3 || (N & 1) == 0)
            throw std::runtime_error("CUDA Montgomery modulus must be odd and >=3");
        const unsigned nbits = bits(N);
        if (nbits > 33554432u)
            throw std::runtime_error("CUDA maximum is 33554432 bits");
        ck(cudaSetDevice(device), "cudaSetDevice");
        ck(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device), "attr sm");
        ck(cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, device), "attr maj");
        ck(cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, device), "attr min");
        int l2_i = 0;
        if (cudaDeviceGetAttribute(&l2_i, cudaDevAttrL2CacheSize, device) == cudaSuccess && l2_i > 0)
            l2_bytes = static_cast<size_t>(l2_i);
        {
            static std::mutex nm_mtx;
            static std::unordered_map<int, std::string> nm_cache;
            std::lock_guard<std::mutex> lk(nm_mtx);
            auto it = nm_cache.find(device);
            if (it != nm_cache.end()) gpu_name = it->second;
            else {
                cudaDeviceProp prop{};
                ck(cudaGetDeviceProperties(&prop, device), "dev prop");
                gpu_name = prop.name;
                nm_cache[device] = gpu_name;
            }
        }

        // Balanced-Signed optimal shape selection (g in 16..23, s <= 21 -> up to 188M bits!)
        const uint64_t req_bits = static_cast<uint64_t>(nbits) + 34ull;
        int best_m = std::numeric_limits<int>::max(), best_g = 16, best_om = 1, best_s = 5;
        for (int cg = 16; cg <= 23; ++cg) {
            const uint64_t min_m = (req_bits + cg - 1) / cg;
            const uint64_t max_d = 1ull << (cg - 1);
            const uint64_t sq_d = max_d * max_d;
            const int oms[3] = {1, 3, 5};
            for (int oi = 0; oi < 3; ++oi) {
                int cand_om = oms[oi], cand_s = 5;
                while (static_cast<uint64_t>(cand_om) * (1ull << cand_s) < min_m) ++cand_s;
                if (cand_s > 21) continue;
                const uint64_t cm = static_cast<uint64_t>(cand_om) * (1ull << cand_s);
                if (cm > kHalfP0P1 / sq_d) continue;
                if (static_cast<int>(cm) < best_m ||
                    (static_cast<int>(cm) == best_m && cand_om < best_om) ||
                    (static_cast<int>(cm) == best_m && cand_om == best_om && cg < best_g)) {
                    best_m = static_cast<int>(cm); best_g = cg; best_om = cand_om; best_s = cand_s;
                }
            }
        }
        if (best_m == std::numeric_limits<int>::max())
            throw std::runtime_error("CRT coefficient range exceeded");
        g = best_g; m = best_m; len = 2 * m; om = best_om; s = best_s;
        total_r_bits = static_cast<uint32_t>(g) * static_cast<uint32_t>(m);

        // Initial CarryBlk (sized to avoid starvation even before autotuner runs)
        carry_blk = (m <= 16384) ? 128 : ((m <= 65536) ? 256 : ((m <= 131072) ? 512 : 1024));
        if (carry_blk > m) carry_blk = 128;
        if (m < 128) carry_blk = 128;
        nb_m  = (m + carry_blk - 1) / carry_blk;
        nb_2m = (2 * m + carry_blk - 1) / carry_blk;
        const int max_nb_2m = (2 * m + 127) / 128;

        try {
            ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
            for (int i = 0; i < 2; ++i) ck(cudaEventCreateWithFlags(&pace_ev[i], cudaEventDisableTiming), "pace ev");
            ck(cudaHostAlloc(&h_stage, static_cast<size_t>(m) * sizeof(int32_t), cudaHostAllocDefault), "h_stage");

            // Single aligned workspace slab!
            const size_t sz_len = align256(static_cast<size_t>(len) * 4);
            const size_t sz_m   = align256(static_cast<size_t>(m) * 4);
            const size_t sz_2m  = align256(static_cast<size_t>(2 * m) * 4);
            const size_t sz_map = align256(static_cast<size_t>(max_nb_2m) * sizeof(FastCarryMap));
            const size_t sz_cin = align256(static_cast<size_t>(max_nb_2m) * sizeof(int64_t));
            const size_t sz_dctrl = align256(16);
            const size_t sz_dslot = align256(static_cast<size_t>(max_nb_2m) * sizeof(DlbSlot));
            const size_t sz_sm  = align256(16);
            const size_t total_slab = 8 * sz_len + 2 * sz_m + sz_2m + 8 * sz_m + sz_map + sz_cin + sz_dctrl + sz_dslot + sz_sm;
            ck(cudaMalloc(&work_slab, total_slab), "work_slab");
            uint8_t* ptr = work_slab;
            auto take_u32 = [&](size_t bytes) { uint32_t* p = reinterpret_cast<uint32_t*>(ptr); ptr += bytes; return p; };
            r0 = take_u32(sz_len); r1 = take_u32(sz_len);
            fi0 = take_u32(sz_len); fi1 = take_u32(sz_len);
            fr2_0 = take_u32(sz_len); fr2_1 = take_u32(sz_len);
            cmul0 = take_u32(sz_len); cmul1 = take_u32(sz_len);
            hn0 = take_u32(sz_m); hn1 = take_u32(sz_m);
            t_u32 = take_u32(sz_2m);
            q_u32 = take_u32(sz_m);
            d_a = take_u32(sz_m); d_b = take_u32(sz_m); d_dec = take_u32(sz_m);
            d_n_raw = take_u32(sz_m); d_ninv_raw = take_u32(sz_m); d_r2_raw = take_u32(sz_m);
            d_one_m = take_u32(sz_m);
            f_maps = reinterpret_cast<FastCarryMap*>(ptr); ptr += sz_map;
            f_cin = reinterpret_cast<int64_t*>(ptr); ptr += sz_cin;
            dlb_ctrl = reinterpret_cast<uint64_t*>(ptr); ptr += sz_dctrl;
            dlb_slots = reinterpret_cast<DlbSlot*>(ptr); ptr += sz_dslot;
            d_flag = take_u32(sz_sm);
            d_scale_val = d_flag + 1;
            static constexpr uint64_t init_dlb[2] = {0ull, 1ull};
            ck(cudaMemcpyAsync(dlb_ctrl, init_dlb, 16, cudaMemcpyHostToDevice, stream), "dlb ctrl init");
            ck(cudaMemsetAsync(dlb_slots, 0, sz_dslot, stream), "dlb slots clr");

            // Check layout disk cache immediately so we init the optimal plan on first try!
            LayoutChoice cached_lc{};
            const std::string ckey = make_layout_key(gpu_name, cc_maj, cc_min, sm_count, om, s, g);
            if (s >= 9 && lookup_layout_cache(ckey, cached_lc) && cached_lc.tl_full <= s + 1 && cached_lc.tl_half <= s) {
                carry_blk = cached_lc.carry_blk;
                nb_m  = (m + carry_blk - 1) / carry_blk;
                nb_2m = (2 * m + carry_blk - 1) / carry_blk;
                ntt_half.init(om, s, cached_lc.tl_half, false, cached_lc.occ3_half ? 1 : 0, stream, cached_lc.top_c_half);
                ntt_full.init(om, s + 1, cached_lc.tl_full, false, cached_lc.occ3_full ? 1 : 0, stream, cached_lc.top_c_full);
                if (cached_lc.us_per_bit > 0.5) {
                    uint32_t pb = static_cast<uint32_t>(30000.0 / cached_lc.us_per_bit);
                    pace_bits = std::max<uint32_t>(64u, std::min<uint32_t>(2048u, (pb + 63u) & ~63u));
                }
                tuned = true;
            } else {
                ntt_half.init(om, s, 0, false, -1, stream);
                ntt_full.init(om, s + 1, 0, false, -1, stream);
            }

            // Upload N and cache NTT_full(N) (temporarily in fr2_0/fr2_1) & NTT_half(N)
            put_raw(d_n_raw, N);
            ntt_full.cache<3>(d_n_raw, fr2_0, fr2_1, m, stream);
            ntt_half.cache<4>(d_n_raw, hn0, hn1, m, stream);

            auto compute_neg_inv = [](const Z& mod_n, unsigned n_bits) -> Z {
                Z inv = 1;
                for (unsigned k = 1; k < n_bits;) {
                    unsigned next = std::min(n_bits, k * 2u);
                    Z mod_k = Z(1) << next;
                    Z mk = mod_k - 1;
                    Z t = ((mod_n & mk) * inv) & mk;
                    Z fac = (t <= 2) ? Z(2 - t) : Z(mod_k + 2 - t);
                    inv = (inv * fac) & mk;
                    k = next;
                }
                return (inv == 0) ? Z(0) : ((Z(1) << n_bits) - inv);
            };

            if (total_r_bits <= 2048u) {
                Z mask = (Z(1) << total_r_bits) - 1;
                Z negInv = compute_neg_inv(N, total_r_bits);
                if (((N * negInv + 1) & mask) != 0) throw std::runtime_error("Montgomery inverse validation failed");
                put_raw(d_ninv_raw, negInv);
            } else {
                const unsigned seed_limbs = 16u, seed_bits = static_cast<unsigned>(g) * seed_limbs;
                put_raw(d_ninv_raw, compute_neg_inv(N, seed_bits));
                int cur = static_cast<int>(seed_limbs);
                while (cur < m) {
                    const int next = std::min(m, cur * 2);
                    full_mul_mod_R(d_ninv_raw, fr2_0, fr2_1, d_a, 2u);
                    ntt_full.cache<3>(d_a, cmul0, cmul1, m, stream);
                    full_mul_mod_R(d_ninv_raw, cmul0, cmul1, d_ninv_raw, 0u);
                    if (next < m) zero_tail_kernel<<<(m - next + 255) / 256, 256, 0, stream>>>(d_ninv_raw, next, m);
                    cur = next;
                }
                full_mul_mod_R(d_ninv_raw, fr2_0, fr2_1, d_a, 1u);
                ck(cudaMemsetAsync(d_flag, 0, 4, stream), "inv chk clr");
                check_all_zero_kernel<<<(m + 255) / 256, 256, 0, stream>>>(d_a, m, d_flag);
                uint32_t bad = 0;
                ck(cudaMemcpyAsync(&bad, d_flag, 4, cudaMemcpyDeviceToHost, stream), "inv chk rd");
                ck(cudaStreamSynchronize(stream), "inv chk sync");
                if (bad != 0u) throw std::runtime_error("GPU Montgomery inverse validation failed");
            }
            ntt_full.cache<3>(d_ninv_raw, fi0, fi1, m, stream);

            // Fast O(n log n) pow2_mod for R % N (eliminates 0.5-1.5s Boost division stall at 4M bits!)
            r_mod_n = fast_bigmul::pow2_mod(static_cast<uint64_t>(total_r_bits), N);
            put_raw(d_one_m, r_mod_n);

            // Compute R^2 mod N on GPU in ~22 fused scale_a=2 squarings (1.35x faster than tilde2!)
            ck(cudaMemcpyAsync(d_r2_raw, d_one_m, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "r2 init");
            int top = 31;
            while (top > 0 && ((total_r_bits >> top) & 1u) == 0u) --top;
            for (int bit = top; bit >= 0; --bit) {
                mont(d_r2_raw, d_r2_raw, d_r2_raw, true, ((total_r_bits >> bit) & 1u) ? 2u : 1u);
            }
            ntt_full.cache<3>(d_r2_raw, fr2_0, fr2_1, m, stream);
            ck(cudaStreamSynchronize(stream), "init sync");
        } catch (...) {
            release();
            throw;
        }
    }

    // ==================== BASIC ARITHMETIC & BENCHMARK ====================
    Z multiply(const Z& a, const Z& b) {
        ensure_base_graphs();
        encode(d_a, a);
        encode(d_b, b);
        ck(cudaGraphLaunch(e_mul, stream), "mul launch");
        return decode(d_a);
    }

    Z squares(const Z& a, unsigned count) {
        if (count >= 64) ensure_tuned();
        ensure_sq_chain_graphs(count);
        encode(d_a, a);
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        ck(cudaEventCreate(&ev0), "ev0"); ck(cudaEventCreate(&ev1), "ev1");
        try {
            ck(cudaStreamSynchronize(stream), "sq pre sync");
            ck(cudaEventRecord(ev0, stream), "rec0");
            unsigned rem = count;
            if (e_sq64) while (rem >= 64) { ck(cudaGraphLaunch(e_sq64, stream), "sq64"); rem -= 64; }
            if (e_sq16) while (rem >= 16) { ck(cudaGraphLaunch(e_sq16, stream), "sq16"); rem -= 16; }
            if (e_sq4)  while (rem >= 4)  { ck(cudaGraphLaunch(e_sq4, stream), "sq4");   rem -= 4; }
            while (rem-- > 0) ck(cudaGraphLaunch(e_sq, stream), "sq1");
            ck(cudaEventRecord(ev1, stream), "rec1");
            ck(cudaEventSynchronize(ev1), "ev1 sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            squareMilliseconds = static_cast<double>(ms);
            cudaEventDestroy(ev1); cudaEventDestroy(ev0);
        } catch (...) {
            cudaEventDestroy(ev1); cudaEventDestroy(ev0);
            throw;
        }
        return decode(d_a);
    }

    // ==================== POWER (W=64 STATIC DEVICE GRAPH + PERSISTENT SLIDING WINDOW) ====================
    void ensure_win64_graph(const std::vector<uint64_t>& exp_msb, uint32_t start_bit, uint32_t a32) {
        if (exp_msb.size() > d_exp_words_cap) {
            if (e_win64) { cudaGraphExecDestroy(e_win64); e_win64 = nullptr; }
            if (g_win64) { cudaGraphDestroy(g_win64); g_win64 = nullptr; }
            if (d_exp_msb) { cudaFree(d_exp_msb); d_exp_msb = nullptr; }
            d_exp_words_cap = std::max(exp_msb.size(), static_cast<size_t>((total_r_bits + 63u) / 64u + 1u));
            ck(cudaMalloc(&d_exp_msb, d_exp_words_cap * sizeof(uint64_t)), "d_exp_msb");
        }
        if (!d_bit_cursor) ck(cudaMalloc(&d_bit_cursor, sizeof(uint32_t)), "d_bit_cursor");
        ck(cudaMemcpyAsync(d_exp_msb, exp_msb.data(), exp_msb.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream), "up exp_msb");
        ck(cudaMemcpyAsync(d_bit_cursor, &start_bit, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "up cursor");
        ck(cudaMemcpyAsync(d_scale_val, &a32, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "up scale");
        if (!e_win64) {
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap win64");
            for (uint32_t k = 0; k < 64u; ++k) {
                mont_on(ntt_full, ntt_half, carry_blk, d_a, d_a, d_a, true, 1u, nullptr, nullptr,
                        nullptr, 0, d_exp_msb, d_bit_cursor, k, d_scale_val);
            }
            advance_bit_cursor_kernel<<<1, 1, 0, stream>>>(d_bit_cursor, 64u);
            ck(cudaStreamEndCapture(stream, &g_win64), "end win64");
            ck(cudaGraphInstantiate(&e_win64, g_win64, nullptr, nullptr, 0), "inst win64");
        }
    }

    void ensure_sq_scale_graph() {
        if (e_sq_scale) return;
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap sqs");
        mont_on(ntt_full, ntt_half, carry_blk, d_a, d_a, d_a, true, 1u, nullptr, nullptr,
                nullptr, 0, nullptr, nullptr, 0u, d_scale_val);
        ck(cudaStreamEndCapture(stream, &g_sq_scale), "end sqs");
        ck(cudaGraphInstantiate(&e_sq_scale, g_sq_scale, nullptr, nullptr, 0), "inst sqs");
    }

    void ensure_window_pool(size_t entries) {
        if (entries > win_entries_cap) {
            for (size_t i = 0; i < win_me.size(); ++i) {
                if (win_me[i]) cudaGraphExecDestroy(win_me[i]);
                if (win_mg[i]) cudaGraphDestroy(win_mg[i]);
            }
            win_mg.clear(); win_me.clear();
            if (win_w0) { cudaFree(win_w0); win_w0 = nullptr; }
            if (win_w1) { cudaFree(win_w1); win_w1 = nullptr; }
            ck(cudaMalloc(&win_w0, entries * static_cast<size_t>(len) * 4), "win_w0");
            ck(cudaMalloc(&win_w1, entries * static_cast<size_t>(len) * 4), "win_w1");
            win_entries_cap = entries;
        }
        if (win_me.size() < entries) {
            const size_t old = win_me.size();
            win_mg.resize(entries, nullptr);
            win_me.resize(entries, nullptr);
            for (size_t k = old; k < entries; ++k) {
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap wm");
                mont(d_a, nullptr, d_a, false, 1u, win_w0 + k * len, win_w1 + k * len);
                ck(cudaStreamEndCapture(stream, &win_mg[k]), "end wm");
                ck(cudaGraphInstantiate(&win_me[k], win_mg[k], nullptr, nullptr, 0), "inst wm");
            }
        }
    }

    Z power(const Z& a_in, const Z& e, Progress progress) {
        if (e < 0) throw std::runtime_error("negative modular exponent");
        Z a_mod = mod(a_in, modulus);
        if (e == 0) return Z(1) % modulus;
        if (a_mod == 0) return Z(0);
        if (a_mod == 1) return Z(1);
        const unsigned total = bits(e);
        if (total >= 512) ensure_tuned();
        ensure_sq_chain_graphs(total);

        // FAST PATH 1: Small base a < 2^30 -> ZERO extra NTTs + static W=64 device-cursor graph!
        if (a_mod < (Z(1) << 30)) {
            const uint32_t a32 = a_mod.convert_to<uint32_t>();
            ck(cudaMemcpyAsync(d_a, d_one_m, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "pow init 1");
            ck(cudaMemcpyAsync(d_scale_val, &a32, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "up scale");
            ensure_sq_scale_graph();

#if CSPS_OPT_WIN64_GRAPH
            if (total >= 128) {
                // Pack MSB-first exponent bitset (64 bits/word) -> 1 graph launch per 64 bits, ZERO recapture!
                std::vector<uint64_t> lsb_words;
                lsb_words.reserve((total + 63u) / 64u + 1u);
                export_bits(e, std::back_inserter(lsb_words), 64, false);
                const size_t nwords = (total + 63u) / 64u;
                std::vector<uint64_t> msb_words(nwords, 0ull);
                for (unsigned idx = 0; idx < total; ++idx) {
                    const unsigned src_b = total - 1u - idx;
                    const size_t sw = src_b >> 6;
                    if (sw < lsb_words.size() && ((lsb_words[sw] >> (src_b & 63u)) & 1ull) != 0ull) {
                        msb_words[idx >> 6] |= (1ull << (idx & 63u));
                    }
                }
                ensure_win64_graph(msb_words, 0u, a32);
                unsigned done = 0, since_pace = 0;
                const unsigned full64 = total & ~63u;
                while (done < full64) {
                    // Pure all-zero 64-bit word -> e_sq64 (skips bit-lookup + advances cursor lazily!)
                    if (msb_words[done >> 6] == 0ull) {
                        unsigned run64 = 1;
                        while (done + run64 * 64u < full64 && msb_words[(done >> 6) + run64] == 0ull) ++run64;
                        for (unsigned r = 0; r < run64; ++r) {
                            ck(cudaGraphLaunch(e_sq64, stream), "sq64 z");
                            done += 64u; since_pace += 64u;
                            if (since_pace >= pace_bits) {
                                pace(); since_pace = 0;
                                if (progress) progress(done, total);
                            }
                        }
                        if (done < full64) {
                            ck(cudaMemcpyAsync(d_bit_cursor, &done, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "set cur");
                        }
                    } else {
                        ck(cudaGraphLaunch(e_win64, stream), "launch win64");
                        done += 64u; since_pace += 64u;
                        if (since_pace >= pace_bits) {
                            pace(); since_pace = 0;
                            if (progress) progress(done, total);
                        }
                    }
                }
                while (done < total) {
                    const bool b1 = boost::multiprecision::bit_test(e, total - 1u - done);
                    ck(cudaGraphLaunch(b1 ? e_sq_scale : e_sq, stream), "tail bit");
                    ++done;
                }
                sync_all();
                if (progress) progress(total, total);
                return decode(d_a);
            }
#endif
            // Short exponent (< 128 bits) or WIN64 ablation off: direct e_sq / e_sq_scale
            unsigned done = 0, since_pace = 0;
            while (done < total) {
                const unsigned bit = total - 1u - done;
                if (!boost::multiprecision::bit_test(e, bit)) {
                    unsigned run = 1;
                    while (done + run < total && !boost::multiprecision::bit_test(e, total - 1u - (done + run))) ++run;
                    unsigned rem = run;
                    if (e_sq64) while (rem >= 64) { ck(cudaGraphLaunch(e_sq64, stream), "sq64"); rem -= 64; }
                    if (e_sq8)  while (rem >= 8)  { ck(cudaGraphLaunch(e_sq8, stream), "sq8");   rem -= 8; }
                    if (e_sq4)  while (rem >= 4)  { ck(cudaGraphLaunch(e_sq4, stream), "sq4");   rem -= 4; }
                    while (rem-- > 0) ck(cudaGraphLaunch(e_sq, stream), "sq1");
                    done += run; since_pace += run;
                } else {
                    ck(cudaGraphLaunch(e_sq_scale, stream), "sqa");
                    ++done; ++since_pace;
                }
                if (since_pace >= pace_bits || done == total) {
                    pace(); since_pace = 0;
                    if (progress) progress(done, total);
                }
            }
            sync_all();
            return decode(d_a);
        }

        // FAST PATH 1.5: Tiny exponent (< 16 bits) -> pre-captured e_sq/e_mul
        if (total < 16) {
            encode(d_b, a_mod);
            ck(cudaMemcpyAsync(d_a, d_b, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "pow tiny");
            for (int bit = static_cast<int>(total) - 2; bit >= 0; --bit) {
                ck(cudaGraphLaunch(e_sq, stream), "tiny sq");
                if (boost::multiprecision::bit_test(e, static_cast<unsigned>(bit)))
                    ck(cudaGraphLaunch(e_mul, stream), "tiny mul");
            }
            sync_all();
            if (progress) progress(total, total);
            return decode(d_a);
        }

        // FAST PATH 2: Large base -> L2-aware persistent sliding-window pool (w in 2..7, ZERO per-branch alloc/capture!)
        int wbits = 2;
        const size_t max_table_bytes = (l2_bytes > 0) ? std::max<size_t>(l2_bytes / 2u, 32ull << 20) : (64ull << 20);
        for (int cand : {7, 6, 5, 4, 3, 2}) {
            const size_t ent = size_t(1) << (cand - 1);
            const size_t bytes = ent * static_cast<size_t>(len) * 8u;
            if (bytes <= max_table_bytes && total >= ent * 10u) { wbits = cand; break; }
        }
        const size_t entries = size_t(1) << (wbits - 1);
        ensure_window_pool(entries);

        encode(d_b, a_mod);
        ntt_full.cache<3>(d_b, win_w0, win_w1, m, stream);
        if (entries > 1) {
            mont(d_b, d_b, d_a, true);
            ntt_full.cache<3>(d_a, cmul0, cmul1, m, stream);
            ck(cudaMemcpyAsync(d_a, d_b, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "win seed");
            for (size_t k = 1; k < entries; ++k) {
                mont(d_a, nullptr, d_a, false, 1u, cmul0, cmul1);
                ntt_full.cache<3>(d_a, win_w0 + k * len, win_w1 + k * len, m, stream);
            }
        }
        ck(cudaMemcpyAsync(d_a, d_one_m, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "win init 1");
        auto do_sqs = [&](unsigned cnt) {
            if (e_sq64) while (cnt >= 64) { ck(cudaGraphLaunch(e_sq64, stream), "sq64"); cnt -= 64; }
            if (e_sq16) while (cnt >= 16) { ck(cudaGraphLaunch(e_sq16, stream), "sq16"); cnt -= 16; }
            if (e_sq4)  while (cnt >= 4)  { ck(cudaGraphLaunch(e_sq4, stream), "sq4");   cnt -= 4; }
            while (cnt-- > 0) ck(cudaGraphLaunch(e_sq, stream), "sq1");
        };

        int bit = static_cast<int>(total) - 1;
        unsigned since_pace = 0;
        bool first_window = true;
        while (bit >= 0) {
            unsigned step_bits = 0;
            if (!boost::multiprecision::bit_test(e, static_cast<unsigned>(bit))) {
                unsigned zrun = 1;
                while (bit - static_cast<int>(zrun) >= 0 &&
                       !boost::multiprecision::bit_test(e, static_cast<unsigned>(bit - static_cast<int>(zrun)))) ++zrun;
                if (!first_window) do_sqs(zrun);
                bit -= static_cast<int>(zrun);
                step_bits = zrun;
            } else {
                int low = std::max(0, bit - wbits + 1);
                while (low < bit && !boost::multiprecision::bit_test(e, static_cast<unsigned>(low))) ++low;
                unsigned wlen = static_cast<unsigned>(bit - low + 1);
                unsigned wval = 0;
                for (int j = bit; j >= low; --j)
                    wval = (wval << 1) | static_cast<unsigned>(boost::multiprecision::bit_test(e, static_cast<unsigned>(j)));
                if (!first_window) do_sqs(wlen);
                ck(cudaGraphLaunch(win_me[(wval - 1u) >> 1], stream), "launch wm");
                first_window = false;
                bit = low - 1;
                step_bits = wlen;
            }
            since_pace += step_bits;
            const unsigned done = static_cast<unsigned>(static_cast<int>(total) - 1 - bit);
            if (since_pace >= pace_bits || bit < 0) {
                pace(); since_pace = 0;
                if (progress) progress(done, total);
            }
        }
        sync_all();
        return decode(d_a);
    }

    // ==================== PERSISTENT LUCAS SLAB + FUSED ZERO-ADDSUB V-LADDER ====================
    void ensure_lucas_scratch() {
        if (lucas_slab) return;
        const size_t sz_m = align256(static_cast<size_t>(m) * 4);
        const size_t sz_len = align256(static_cast<size_t>(len) * 4);
        const size_t tot = 13 * sz_m + 8 * sz_len;
        ck(cudaMalloc(&lucas_slab, tot), "lucas_slab");
        uint8_t* ptr = lucas_slab;
        auto take = [&](size_t bytes) { uint32_t* p = reinterpret_cast<uint32_t*>(ptr); ptr += bytes; return p; };
        ld_u = take(sz_m); ld_v = take(sz_m); ld_qk = take(sz_m);
        ld_v0 = take(sz_m); ld_v1 = take(sz_m);
        ld_p = take(sz_m); ld_pneg = take(sz_m);
        ld_t0 = take(sz_m); ld_t1 = take(sz_m);
        ld_2pos = take(sz_m); ld_2neg = take(sz_m);
        ld_pq = take(sz_m); ld_2qk = take(sz_m);
        ld_hu0_c0 = take(sz_len); ld_hu0_c1 = take(sz_len);
        ld_hv0_c0 = take(sz_len); ld_hv0_c1 = take(sz_len);
        ld_hdu0_c0 = take(sz_len); ld_hdu0_c1 = take(sz_len);
        ld_qb_c0 = take(sz_len); ld_qb_c1 = take(sz_len);
        encode(ld_2pos, Z(2) % modulus);
        linear_comb(ld_2pos, -1, nullptr, 0, ld_2neg);
        ck(cudaStreamSynchronize(stream), "lucas init sync");
    }

    void ensure_lucas_v_signed_graphs() {
        ensure_lucas_scratch();
        if (le_v_signed[0]) return;
        // 4 persistent graphs indexed by (qk_neg << 1) | bit1!
        // Note: Q = -1 -> qk_next_neg = (qk_neg ^ 1) when bit1=1, else 0; handled per graph!
        // Wait: for Q = +1, qk_neg is ALWAYS 0, so bit1=1 has two_q_next = ld_2pos!
        // For Q = -1, bit1=1 has two_q_next = (qk_neg ? ld_2pos : ld_2neg)!
        // Let's index 4 graphs cleanly:
        //   0: bit1=0, qk_neg=0 -> V1 = V0*V1 - P, V0 = V0^2 - 2
        //   1: bit1=1, qk_neg=0, Q=+1 -> V0 = V0*V1 - P, V1 = V1^2 - 2
        //   2: bit1=0, qk_neg=1 -> V1 = V0*V1 + P, V0 = V0^2 + 2
        //   3: bit1=1, qk_neg=0, Q=-1 -> V0 = V0*V1 - P, V1 = V1^2 + 2
        // Notice: when Q=-1 and qk_neg=1 and bit1=1: V0 = V0*V1 + P, V1 = V1^2 - 2!
        // Let's handle all 4 (qk_neg, next_neg) combos cleanly with 4 + 1? Even cleaner:
        //   bit1=0: qk_neg in {0,1} -> 2 cases (0, 2)
        //   bit1=1: (qk_neg, q_is_neg1) -> 3 cases: (0, +1)->(sub P, sub 2); (0, -1)->(sub P, add 2); (1, -1)->(add P, sub 2)!
        // Wait: (1, -1) is just (add P, sub 2) = graph index 3? We have 5 cases total -> let's capture 4+1 or separate Q=+1 / Q=-1!
        // Actually even simpler: for Q=+1 we ONLY use {0, 1}; for Q=-1 we use {0, 2, 3, and dbl_neg/4}!
        // Let's capture exact 4 cases by storing qk_neg in ld_p / ld_2pos? No, 5 tiny graphs total! Wait:
        // lg_v_signed[0]: bit1=0, qk_neg=0 (V1 = V0*V1 - P, V0 = V0^2 - 2)
        // lg_v_signed[1]: bit1=1, p_sub=-1, two_sub=-1 (Q=+1: V0 = V0*V1 - P, V1 = V1^2 - 2)
        // lg_v_signed[2]: bit1=0, qk_neg=1 (V1 = V0*V1 + P, V0 = V0^2 + 2)
        // lg_v_signed[3]: bit1=1, p_sub=-1, two_sub=+1 (Q=-1, qk_neg=0: V0 = V0*V1 - P, V1 = V1^2 + 2)
        // lg_v_dbl_neg:   bit1=1, p_sub=+1, two_sub=-1 (Q=-1, qk_neg=1: V0 = V0*V1 + P, V1 = V1^2 - 2)
        // ALL 5 CASES COVERED WITH ZERO AMBIGUITY AND FUSED CYCLIC SUBTRACTION!
        auto cap_step = [&](bool bit1, int p_s, int t_s, cudaGraph_t& gr, cudaGraphExec_t& ex) {
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap vs");
            if (!bit1) {
                ntt_full.cache<3>(ld_v0, cmul0, cmul1, m, stream);
#if CPP_OPT_FUSED_LUCAS_SUB
                mont(ld_v1, nullptr, ld_v1, false, 1u, cmul0, cmul1, ld_p, p_s);
                mont(ld_v0, nullptr, ld_v0, true, 1u, cmul0, cmul1, ld_2pos, t_s);
#else
                mont(ld_v1, nullptr, ld_t1, false, 1u, cmul0, cmul1);
                linear_comb(ld_t1, 1, ld_p, p_s, ld_v1);
                mont(ld_v0, nullptr, ld_t0, true, 1u, cmul0, cmul1);
                linear_comb(ld_t0, 1, ld_2pos, t_s, ld_v0);
#endif
            } else {
                ntt_full.cache<3>(ld_v1, cmul0, cmul1, m, stream);
#if CPP_OPT_FUSED_LUCAS_SUB
                mont(ld_v0, nullptr, ld_v0, false, 1u, cmul0, cmul1, ld_p, p_s);
                mont(ld_v1, nullptr, ld_v1, true, 1u, cmul0, cmul1, ld_2pos, t_s);
#else
                mont(ld_v0, nullptr, ld_t0, false, 1u, cmul0, cmul1);
                linear_comb(ld_t0, 1, ld_p, p_s, ld_v0);
                mont(ld_v1, nullptr, ld_t1, true, 1u, cmul0, cmul1);
                linear_comb(ld_t1, 1, ld_2pos, t_s, ld_v1);
#endif
            }
            ck(cudaStreamEndCapture(stream, &gr), "end vs");
            ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "inst vs");
        };
        cap_step(false, -1, -1, lg_v_signed[0], le_v_signed[0]);
        cap_step(true,  -1, -1, lg_v_signed[1], le_v_signed[1]);
        cap_step(false, +1, +1, lg_v_signed[2], le_v_signed[2]);
        cap_step(true,  -1, +1, lg_v_signed[3], le_v_signed[3]);
        cap_step(true,  +1, -1, lg_v_dbl_neg,   le_v_dbl_neg);

        // Pure 1.0-mont/bit trailing-zero doublings: V0 <- V0^2 - 2 (1, 16, 64 steps!)
        auto cap_dbl = [&](int n, cudaGraph_t& gr, cudaGraphExec_t& ex) {
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap vdbl");
            for (int i = 0; i < n; ++i) {
#if CPP_OPT_FUSED_LUCAS_SUB
                mont(ld_v0, ld_v0, ld_v0, true, 1u, nullptr, nullptr, ld_2pos, -1);
#else
                mont(ld_v0, ld_v0, ld_t0, true, 1u);
                linear_comb(ld_t0, 1, ld_2pos, -1, ld_v0);
#endif
            }
            ck(cudaStreamEndCapture(stream, &gr), "end vdbl");
            ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "inst vdbl");
        };
        cap_dbl(1,  lg_v_dbl_pos,   le_v_dbl_pos);
        cap_dbl(16, lg_v_dbl_pos16, le_v_dbl_pos16);
        cap_dbl(64, lg_v_dbl_pos64, le_v_dbl_pos64);
    }

    void emit_v_signed_step(bool bit1, int p_s, int t_s) {
        if (!bit1) {
            ntt_full.cache<3>(ld_v0, cmul0, cmul1, m, stream);
#if CPP_OPT_FUSED_LUCAS_SUB
            mont(ld_v1, nullptr, ld_v1, false, 1u, cmul0, cmul1, ld_p, p_s);
            mont(ld_v0, nullptr, ld_v0, true, 1u, cmul0, cmul1, ld_2pos, t_s);
#else
            mont(ld_v1, nullptr, ld_t1, false, 1u, cmul0, cmul1);
            linear_comb(ld_t1, 1, ld_p, p_s, ld_v1);
            mont(ld_v0, nullptr, ld_t0, true, 1u, cmul0, cmul1);
            linear_comb(ld_t0, 1, ld_2pos, t_s, ld_v0);
#endif
        } else {
            ntt_full.cache<3>(ld_v1, cmul0, cmul1, m, stream);
#if CPP_OPT_FUSED_LUCAS_SUB
            mont(ld_v0, nullptr, ld_v0, false, 1u, cmul0, cmul1, ld_p, p_s);
            mont(ld_v1, nullptr, ld_v1, true, 1u, cmul0, cmul1, ld_2pos, t_s);
#else
            mont(ld_v0, nullptr, ld_t0, false, 1u, cmul0, cmul1);
            linear_comb(ld_t0, 1, ld_p, p_s, ld_v0);
            mont(ld_v1, nullptr, ld_t1, true, 1u, cmul0, cmul1);
            linear_comb(ld_t1, 1, ld_2pos, t_s, ld_v1);
#endif
        }
    }

    void ensure_lucas_v_batch_graphs(bool q_is_neg1) {
#if CPP_OPT_LUCAS_BATCH3
        if (!q_is_neg1) {
            if (le_v_pos4[0]) return;
            for (int pat = 0; pat < 16; ++pat) {
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap vp4");
                for (int b = 3; b >= 0; --b) emit_v_signed_step(((pat >> b) & 1) != 0, -1, -1);
                ck(cudaStreamEndCapture(stream, &lg_v_pos4[pat]), "end vp4");
                ck(cudaGraphInstantiate(&le_v_pos4[pat], lg_v_pos4[pat], nullptr, nullptr, 0), "inst vp4");
            }
        } else {
            if (le_v_neg3[0]) return;
            for (int idx = 0; idx < 16; ++idx) {
                bool k_odd = ((idx >> 3) & 1) != 0;
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap vn3");
                for (int b = 2; b >= 0; --b) {
                    const bool bit1 = ((idx >> b) & 1) != 0;
                    const int p_s = k_odd ? +1 : -1;
                    const int t_s = bit1 ? (k_odd ? -1 : +1) : (k_odd ? +1 : -1);
                    emit_v_signed_step(bit1, p_s, t_s);
                    k_odd = bit1;
                }
                ck(cudaStreamEndCapture(stream, &lg_v_neg3[idx]), "end vn3");
                ck(cudaGraphInstantiate(&le_v_neg3[idx], lg_v_neg3[idx], nullptr, nullptr, 0), "inst vn3");
            }
        }
#else
        (void)q_is_neg1;
#endif
    }

    void ensure_lucas_v_gen_graphs() {
        ensure_lucas_scratch();
        if (le_v_gen[0]) return;
        // Cached persistent graphs for general Q (reads ld_hv0_c0/c1 = NTT(P) and ld_qb_c0/c1 = NTT(Q))
        for (int gi = 0; gi < 2; ++gi) {
            const bool bit1 = (gi != 0);
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap vg");
            mont(ld_qk, nullptr, ld_pq, false, 1u, ld_hv0_c0, ld_hv0_c1); // ld_pq = P * Qk
            if (!bit1) {
                ntt_full.cache<3>(ld_v0, cmul0, cmul1, m, stream);
                mont(ld_v1, nullptr, ld_v1, false, 1u, cmul0, cmul1, ld_pq, -1);  // V1 = V0*V1 - P*Qk
                mont(ld_v0, nullptr, ld_v0, true,  1u, cmul0, cmul1, ld_qk, -2);  // V0 = V0^2 - 2*Qk
                mont(ld_qk, ld_qk, ld_qk, true, 1u);                              // Qk = Qk^2
            } else {
                mont(ld_qk, nullptr, ld_2qk, false, 1u, ld_qb_c0, ld_qb_c1);      // ld_2qk = Qk * Q
                ntt_full.cache<3>(ld_v1, cmul0, cmul1, m, stream);
                mont(ld_v0, nullptr, ld_v0, false, 1u, cmul0, cmul1, ld_pq, -1);  // V0 = V0*V1 - P*Qk
                mont(ld_v1, nullptr, ld_v1, true,  1u, cmul0, cmul1, ld_2qk, -2); // V1 = V1^2 - 2*Qk*Q
                mont(ld_qk, ld_qk, ld_t0, true, 1u);
                mont(ld_t0, nullptr, ld_qk, false, 1u, ld_qb_c0, ld_qb_c1);       // Qk = Qk^2 * Q
            }
            ck(cudaStreamEndCapture(stream, &lg_v_gen[gi]), "end vg");
            ck(cudaGraphInstantiate(&le_v_gen[gi], lg_v_gen[gi], nullptr, nullptr, 0), "inst vg");
        }
    }

    LucasVResult lucas_v_power(const Z& baseV_in, const Z& baseQ_in, const Z& index,
                               bool need_v1, Progress progress) {
        if (index < 0) throw std::runtime_error("negative Lucas exponent");
        const Z baseV = mod(baseV_in, modulus);
        const Z baseQ = mod(baseQ_in, modulus);
        if (index == 0) return {Z(2) % modulus, baseV, Z(1) % modulus};
        if (index == 1) {
            Z v2 = need_v1 ? mod(multiply(baseV, baseV) - 2 * baseQ, modulus) : Z(0);
            return {baseV, v2, baseQ};
        }
        const unsigned total = bits(index);
        if (total >= 512) ensure_tuned();
        ensure_lucas_scratch();

        const bool q_is_pos1 = (baseQ == 1);
        const bool q_is_neg1 = (baseQ == modulus - 1);
        const bool q_is_signed1 = q_is_pos1 || q_is_neg1;

        // Trailing-zero 1.0-mont/bit fast path when !need_v1 && Q == +-1!
        const unsigned tz = (!need_v1 && q_is_signed1) ? boost::multiprecision::lsb(index) : 0u;
        const Z odd_idx = (tz > 0u) ? (index >> tz) : index;
        const unsigned odd_bits = bits(odd_idx);

        if (q_is_signed1) {
            ensure_lucas_v_signed_graphs();
            encode(ld_p, baseV);
            if (odd_idx == 1) {
                ck(cudaMemcpyAsync(ld_v0, ld_p, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "lv0=p");
            } else {
                ck(cudaMemcpyAsync(ld_v0, ld_2pos, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "lv0=2");
                ck(cudaMemcpyAsync(ld_v1, ld_p, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "lv1=p");
                bool k_odd = false;
                unsigned since_pace = 0;
                unsigned done = 0;
#if CPP_OPT_LUCAS_BATCH3
                const bool use_batch = (odd_bits >= 2048u);
                if (use_batch) {
                    ensure_lucas_v_batch_graphs(q_is_neg1);
                    if (q_is_pos1) {
                        while (done + 4u <= odd_bits) {
                            int pat = 0;
                            for (unsigned b = 0; b < 4u; ++b)
                                pat = (pat << 1) | (boost::multiprecision::bit_test(odd_idx, odd_bits - 1u - (done + b)) ? 1 : 0);
                            ck(cudaGraphLaunch(le_v_pos4[pat], stream), "launch vp4");
                            done += 4u; since_pace += 4u;
                            if (since_pace >= pace_bits) {
                                pace(); since_pace = 0;
                                if (progress) progress(done, total);
                            }
                        }
                    } else {
                        while (done + 3u <= odd_bits) {
                            int pat = 0;
                            for (unsigned b = 0; b < 3u; ++b)
                                pat = (pat << 1) | (boost::multiprecision::bit_test(odd_idx, odd_bits - 1u - (done + b)) ? 1 : 0);
                            const int idx = (k_odd ? 8 : 0) | pat;
                            ck(cudaGraphLaunch(le_v_neg3[idx], stream), "launch vn3");
                            k_odd = (pat & 1) != 0;
                            done += 3u; since_pace += 3u;
                            if (since_pace >= pace_bits) {
                                pace(); since_pace = 0;
                                if (progress) progress(done, total);
                            }
                        }
                    }
                }
#endif
                for (; done < odd_bits; ++done) {
                    const bool bit1 = boost::multiprecision::bit_test(odd_idx, odd_bits - 1u - done);
                    const bool qk_neg = q_is_neg1 && k_odd;
                    cudaGraphExec_t ex;
                    if (!bit1) ex = qk_neg ? le_v_signed[2] : le_v_signed[0];
                    else if (q_is_pos1) ex = le_v_signed[1];
                    else ex = qk_neg ? le_v_dbl_neg : le_v_signed[3];
                    ck(cudaGraphLaunch(ex, stream), "launch vs");
                    k_odd = bit1;
                    if (++since_pace >= pace_bits) {
                        pace(); since_pace = 0;
                        if (progress) progress(done + 1u, total);
                    }
                }
            }
            // Execute tz pure 1.0-mont/bit doublings!
            if (tz > 0u) {
                unsigned rem = tz;
                // First doubling starts from ODD index odd_idx -> Q^odd_idx = -1 if q_is_neg1!
                if (q_is_neg1) {
                    mont(ld_v0, ld_v0, ld_v0, true, 1u, nullptr, nullptr, ld_2pos, +1); // V_{2m} = V_m^2 + 2
                    --rem;
                }
                unsigned done_tz = tz - rem;
                unsigned since_pace = 0;
                while (rem >= 64u) {
                    ck(cudaGraphLaunch(le_v_dbl_pos64, stream), "vdbl64");
                    rem -= 64u; done_tz += 64u; since_pace += 64u;
                    if (since_pace >= pace_bits) { pace(); since_pace = 0; if (progress) progress(odd_bits + done_tz, total); }
                }
                while (rem >= 16u) {
                    ck(cudaGraphLaunch(le_v_dbl_pos16, stream), "vdbl16");
                    rem -= 16u; done_tz += 16u;
                }
                while (rem-- > 0u) ck(cudaGraphLaunch(le_v_dbl_pos, stream), "vdbl1");
            }
            sync_all();
            if (progress) progress(total, total);
            Z V0 = decode(ld_v0);
            Z V1 = need_v1 ? decode(ld_v1) : Z(0);
            const bool idx_odd = boost::multiprecision::bit_test(index, 0);
            Z Q_res = q_is_pos1 ? (Z(1) % modulus) : (idx_odd ? (modulus - 1) : Z(1));
            return {V0, V1, Q_res};
        }

        // General Q V-ladder (3.0-4.0 mont/bit, cached persistent graphs, ZERO addsub_mod_2n!)
        ensure_lucas_v_gen_graphs();
        ck(cudaMemcpyAsync(ld_v0, ld_2pos, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "lv0=2");
        encode(ld_v1, baseV);
        ntt_full.cache<3>(ld_v1, ld_hv0_c0, ld_hv0_c1, m, stream);
        encode(ld_t0, baseQ);
        ntt_full.cache<3>(ld_t0, ld_qb_c0, ld_qb_c1, m, stream);
        ck(cudaMemcpyAsync(ld_qk, d_one_m, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "lqk=1");

        unsigned since_pace = 0;
        for (unsigned done = 0; done < total; ++done) {
            const bool bit1 = boost::multiprecision::bit_test(index, total - 1u - done);
            ck(cudaGraphLaunch(le_v_gen[bit1 ? 1 : 0], stream), "launch vg");
            if (++since_pace >= pace_bits) {
                pace(); since_pace = 0;
                if (progress) progress(done + 1u, total);
            }
        }
        sync_all();
        if (progress) progress(total, total);
        Z V0 = decode(ld_v0);
        Z V1 = need_v1 ? decode(ld_v1) : Z(0);
        Z Q_res = decode(ld_qk);
        return {V0, V1, Q_res};
    }

    // Persistent-graph (U,V,Q) fallback for lucas_pair_power when gcd(D*baseU, N) > 1 or huge baseU
    void ensure_uvq_graphs(bool q_signed) {
        ensure_lucas_scratch();
        auto do_double = [&](bool q_s, bool qk_neg) {
            ntt_full.cache<3>(ld_v, cmul0, cmul1, m, stream);
            mont(ld_u, nullptr, ld_u, false, 1u, cmul0, cmul1); // U' = U*V
            if (q_s) {
                mont(ld_v, nullptr, ld_v, true, 1u, cmul0, cmul1, ld_2pos, qk_neg ? +1 : -1); // V' = V^2 - 2*Qk (cached_sq!)
            } else {
                mont(ld_v, nullptr, ld_v, true, 1u, cmul0, cmul1, ld_qk, -2); // V' = V^2 - 2*Qk
                mont(ld_qk, ld_qk, ld_qk, true, 1u);
            }
        };
        auto do_add = [&](bool q_s) {
            mont(ld_u, nullptr, ld_t0, false, 1u, ld_hv0_c0, ld_hv0_c1);
            mont(ld_v, nullptr, ld_pq, false, 1u, ld_hu0_c0, ld_hu0_c1, ld_t0, +1); // ld_pq = U*hV0 + V*hU0 (fused!)
            mont(ld_v, nullptr, ld_t0, false, 1u, ld_hv0_c0, ld_hv0_c1);
            mont(ld_u, nullptr, ld_v,  false, 1u, ld_hdu0_c0, ld_hdu0_c1, ld_t0, +1); // V'' = V*hV0 + U*hDU0 (fused!)
            ck(cudaMemcpyAsync(ld_u, ld_pq, static_cast<size_t>(m) * 4, cudaMemcpyDeviceToDevice, stream), "uvq u");
            if (!q_s) mont(ld_qk, nullptr, ld_qk, false, 1u, ld_qb_c0, ld_qb_c1);
        };
        if (q_signed && !le_uvq_s[0]) {
            for (int gi = 0; gi < 4; ++gi) {
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap uvqs");
                do_double(true, (gi & 2) != 0);
                if (gi & 1) do_add(true);
                ck(cudaStreamEndCapture(stream, &lg_uvq_s[gi]), "end uvqs");
                ck(cudaGraphInstantiate(&le_uvq_s[gi], lg_uvq_s[gi], nullptr, nullptr, 0), "inst uvqs");
            }
        } else if (!q_signed && !le_uvq_g[0]) {
            for (int gi = 0; gi < 2; ++gi) {
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap uvqg");
                do_double(false, false);
                if (gi & 1) do_add(false);
                ck(cudaStreamEndCapture(stream, &lg_uvq_g[gi]), "end uvqg");
                ck(cudaGraphInstantiate(&le_uvq_g[gi], lg_uvq_g[gi], nullptr, nullptr, 0), "inst uvqg");
            }
        }
    }

    LucasPairResult lucas_pair_uvq_gpu(const Z& baseU, const Z& baseV, const Z& baseQ,
                                       const Z& index, const Z& D, Progress progress) {
        const unsigned total = bits(index);
        if (total >= 512) ensure_tuned();
        ensure_lucas_scratch();
        const bool q_is_pos1 = (baseQ == 1), q_is_neg1 = (baseQ == modulus - 1);
        const bool q_is_signed1 = q_is_pos1 || q_is_neg1;
        ensure_uvq_graphs(q_is_signed1);

        auto half_host = [&](const Z& x) -> Z {
            Z y = mod(x, modulus);
            if ((y & 1) != 0) y += modulus;
            return Z(y >> 1);
        };
        encode(ld_u, baseU);
        encode(ld_v, baseV);
        if (!q_is_signed1) {
            encode(ld_qk, baseQ);
            ntt_full.cache<3>(ld_qk, ld_qb_c0, ld_qb_c1, m, stream);
        }
        bool need_add = false;
        for (int b = static_cast<int>(total) - 2; b >= 0; --b)
            if (boost::multiprecision::bit_test(index, static_cast<unsigned>(b))) { need_add = true; break; }
        if (need_add) {
            encode(ld_t0, half_host(baseU)); ntt_full.cache<3>(ld_t0, ld_hu0_c0, ld_hu0_c1, m, stream);
            encode(ld_t1, half_host(baseV)); ntt_full.cache<3>(ld_t1, ld_hv0_c0, ld_hv0_c1, m, stream);
            encode(ld_p, D);
            mont(ld_p, nullptr, ld_p, false, 1u, ld_hu0_c0, ld_hu0_c1);
            ntt_full.cache<3>(ld_p, ld_hdu0_c0, ld_hdu0_c1, m, stream);
        }
        bool k_odd = true;
        unsigned since_pace = 0;
        for (unsigned done = 1; done < total; ++done) {
            const bool bit1 = boost::multiprecision::bit_test(index, total - 1u - done);
            const bool qk_neg = q_is_neg1 && k_odd;
            if (q_is_signed1) ck(cudaGraphLaunch(le_uvq_s[(qk_neg ? 2 : 0) | (bit1 ? 1 : 0)], stream), "uvqs");
            else              ck(cudaGraphLaunch(le_uvq_g[bit1 ? 1 : 0], stream), "uvqg");
            k_odd = bit1;
            if (++since_pace >= pace_bits) {
                pace(); since_pace = 0;
                if (progress) progress(done + 1u, total);
            }
        }
        sync_all();
        if (progress) progress(total, total);
        Z U_res = decode(ld_u);
        Z V_res = decode(ld_v);
        Z Q_res = q_is_pos1 ? (Z(1) % modulus) : (q_is_neg1 ? (k_odd ? (modulus - 1) : Z(1)) : decode(ld_qk));
        return {U_res, V_res, Q_res};
    }

    LucasPairResult lucas_pair_power(const Z& baseU_in, const Z& baseV_in, const Z& baseQ_in,
                                     const Z& index, const Z& D_in, Progress progress) {
        if (index < 0) throw std::runtime_error("negative Lucas exponent");
        const Z baseU = mod(baseU_in, modulus);
        const Z baseV = mod(baseV_in, modulus);
        const Z baseQ = mod(baseQ_in, modulus);
        const Z D = mod(D_in, modulus);
        if (index == 0) return {Z(0), Z(2) % modulus, Z(1) % modulus};
        if (index == 1) return {baseU, baseV, baseQ};

        const unsigned total = bits(index);
        // Handle both small positive AND small negative D_in (e.g. Morrison negative discriminants)!
        const Z abs_D_in = (D_in < 0) ? Z(-D_in) : D_in;
        const bool tiny_du = (baseU != 0 && bits(baseU) <= 32 && bits(abs_D_in) <= 32);
        if (baseU != 0 && (!tiny_du || total < 64)) {
            return lucas_pair_uvq_gpu(baseU, baseV, baseQ, index, D, progress);
        }
        bool inv_ok = false;
        Z inv_du = 0;
        if (baseU != 0) {
            const Z du = mod(D_in * baseU, modulus);
            inv_du = mod_inverse_host(du, modulus, inv_ok);
            if (!inv_ok) return lucas_pair_uvq_gpu(baseU, baseV, baseQ, index, D, progress);
        }
        auto vr = lucas_v_power(baseV, baseQ, index, baseU != 0, std::move(progress));
        Z U_res = 0;
        if (baseU != 0) {
            Z pv0 = multiply(baseV, vr.v0);
            Z num = mod(2 * vr.v1 - pv0, modulus);
            U_res = multiply(num, inv_du);
        }
        return {U_res, vr.v0, vr.q};
    }

    // ==================== GPU-RESIDENT MILLER-RABIN SQUARING CHAIN ====================
    void ensure_mr_scratch() {
        if (!mr_slab) {
            const size_t sz_m = align256(static_cast<size_t>(m) * 4);
            const size_t sz_f = align256(16);
            ck(cudaMalloc(&mr_slab, 4 * sz_m + sz_f), "mr_slab");
            uint8_t* ptr = mr_slab;
            auto take = [&](size_t bytes) { int32_t* p = reinterpret_cast<int32_t*>(ptr); ptr += bytes; return p; };
            d_mr_p1a = take(sz_m); d_mr_p1b = take(sz_m);
            d_mr_n1a = take(sz_m); d_mr_n1b = take(sz_m);
            d_mr_diff = reinterpret_cast<uint32_t*>(ptr);
            d_mr_hit = d_mr_diff + 1;

            // Upload all 4 canonical balanced-signed representations of +-R mod N in (-N, N)!
            put_raw(reinterpret_cast<uint32_t*>(d_mr_p1a), r_mod_n);
            put_raw(reinterpret_cast<uint32_t*>(d_mr_p1b), r_mod_n - modulus);
            put_raw(reinterpret_cast<uint32_t*>(d_mr_n1a), modulus - r_mod_n);
            put_raw(reinterpret_cast<uint32_t*>(d_mr_n1b), -r_mod_n);
            ck(cudaStreamSynchronize(stream), "mr init sync");
        }
        if (!e_mr1) {
            const int gchk = (m + 255) / 256;
            auto cap_mr = [&](int n, cudaGraph_t& gr, cudaGraphExec_t& ex) {
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap mr");
                for (int i = 0; i < n; ++i) {
                    mont(d_a, d_a, d_a, true, 1u);
                    mr_check_diff_kernel<<<gchk, 256, 0, stream>>>(
                        reinterpret_cast<const int32_t*>(d_a), d_mr_p1a, d_mr_p1b, d_mr_n1a, d_mr_n1b, m, d_mr_diff);
                    mr_latch_kernel<<<1, 1, 0, stream>>>(d_mr_diff, d_mr_hit);
                }
                ck(cudaStreamEndCapture(stream, &gr), "end mr");
                ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "inst mr");
            };
            cap_mr(1,  g_mr1,  e_mr1);
            cap_mr(16, g_mr16, e_mr16);
        }
    }

    int mr_square_chain(const Z& x, unsigned s_val, const std::function<bool()>& check_stop) {
        if (s_val <= 1u) return 0;
        if (s_val >= 512u) ensure_tuned();
        ensure_mr_scratch();
        encode(d_a, x);
        ck(cudaMemsetAsync(d_mr_diff, 0, 8, stream), "mr clr");
        unsigned rem = s_val - 1u;
        unsigned chunk_poll = 0;
        const unsigned poll_stride = std::max<unsigned>(64u, pace_bits);
        while (rem > 0u) {
            if (check_stop && check_stop()) return -1;
            if (rem >= 16u) {
                ck(cudaGraphLaunch(e_mr16, stream), "mr16");
                rem -= 16u; chunk_poll += 16u;
            } else {
                ck(cudaGraphLaunch(e_mr1, stream), "mr1");
                rem -= 1u; chunk_poll += 1u;
            }
            if (chunk_poll >= poll_stride || rem == 0u) {
                uint32_t hit = 0u;
                ck(cudaMemcpyAsync(&hit, d_mr_hit, 4, cudaMemcpyDeviceToHost, stream), "mr hit rd");
                ck(cudaStreamSynchronize(stream), "mr poll sync");
                if (hit == 1u) return 1; // hit -1 mod N -> probable prime
                if (hit == 2u) return 0; // hit +1 mod N -> composite
                chunk_poll = 0;
            }
        }
        return 0;
    }

    // GPU-resident batch modular product: 1 decode, zero intermediate PCIe!
    Z batch_mul_mod(const std::vector<Z>& vals, size_t l, size_t h) {
        if (l >= h) return Z(1) % modulus;
        if (h - l == 1) return mod(vals[l], modulus);
        ensure_base_graphs();
        encode(d_a, vals[l]);
        for (size_t i = l + 1; i < h; ++i) {
            encode(d_b, vals[i]);
            ck(cudaGraphLaunch(e_mul, stream), "bmul");
        }
        return decode(d_a);
    }
};

CudaMod::CudaMod(const Z& n, int device) : p(new Impl(n, device)) {}
CudaMod::~CudaMod() = default;
unsigned CudaMod::length() const { return static_cast<unsigned>(p->len); }
Z CudaMod::multiply(const Z& a, const Z& b) { return p->multiply(a, b); }
Z CudaMod::power(const Z& a, const Z& e, Progress progress) { return p->power(a, e, std::move(progress)); }
LucasPairResult CudaMod::lucas_pair_power(const Z& baseU, const Z& baseV, const Z& baseQ,
                                          const Z& index, const Z& D, Progress progress) {
    return p->lucas_pair_power(baseU, baseV, baseQ, index, D, std::move(progress));
}
LucasVResult CudaMod::lucas_v_power(const Z& baseV, const Z& baseQ, const Z& index,
                                    bool need_v1, Progress progress) {
    return p->lucas_v_power(baseV, baseQ, index, need_v1, std::move(progress));
}
int CudaMod::mr_square_chain(const Z& x, unsigned s, const std::function<bool()>& check_stop) {
    return p->mr_square_chain(x, s, check_stop);
}
Z CudaMod::batch_mul_mod(const std::vector<Z>& vals, size_t l, size_t h) {
    return p->batch_mul_mod(vals, l, h);
}
Z CudaMod::squares(const Z& a, unsigned count) { return p->squares(a, count); }
double CudaMod::last_square_milliseconds() const { return p->squareMilliseconds; }
std::string device_name(int device) {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "device_name");
    return prop.name;
}

} // namespace cpprove
