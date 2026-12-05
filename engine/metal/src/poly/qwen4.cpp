// metal/src/poly/qwen4.cpp - Native Metal host launchers for Qwen4 (qwen4_kernels.hpp, qwen4.metal).
#include "qwen4_kernels.hpp"
#include "launch.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int kWarp = 32;
constexpr int kQsaChunk = 64;
constexpr int kIdxRawRing = 32;

struct Q4Args {
    const void* p[14]{};
    int64_t pos = 0;
    int64_t turn0 = 0;
    uint64_t stride = 0;
    uint64_t kv_rs = 0;
    uint64_t v_rs = 0;
    int n[12]{};
    uint32_t snaps = 0;
    float f[4]{};
    int pad = 0;
};
static_assert(sizeof(Q4Args) == 224);

inline uint32_t grid_div(size_t n, uint32_t per) {
    return uint32_t((n + size_t(per) - 1) / size_t(per));
}

inline size_t q8_bytes(int cols, int rows) {
    return size_t(cols >> 5) * 36ULL * size_t(rows);
}

const std::string& qwen4_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_QWEN4_SOURCE);
    return src;
}

void run(const char* name, const Q4Args& a, void* stream, gpu::metal::Grid groups, uint32_t threads,
         gpu::metal::Resources res) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_qwen4", qwen4_source(), name, a, stream, groups, threads, res);
}

}  // namespace

// ---- 1. Fused Gated Residual Kernels ----

void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_norm_quant: quantized path requires n_embd % 32 == 0");
    Q4Args a;
    a.p[0] = r;
    a.p[3] = w_norm;
    a.p[4] = xn;
    a.p[5] = xq;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const void* refs[4] = {r, w_norm, xn, xq};
    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t hc_rows = size_t(rows) * size_t(hc);
    const size_t sizes[4] = {4ULL * hc_rows * size_t(n_embd), 4ULL * size_t(hc) * size_t(n_embd),
                             4ULL * hc_rows * size_t(n_embd), xq ? q8_bytes(n_embd, int(hc_rows)) : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = 8ULL * hc_rows * uint64_t(n_embd) + 4ULL * uint64_t(hc) * uint64_t(n_embd) +
                           (xq ? uint64_t(sizes[3]) : 0ULL);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b, 4ULL * hc_rows * uint64_t(n_embd)});
    }
    run(xq ? "q4_gr_norm_0_1" : "q4_gr_norm_0_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
        {refs, xq ? 4u : 3u, true, nullptr, modes, sizes});
}

void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    Q4Args a;
    a.p[0] = r;
    a.p[1] = block_out;
    a.p[2] = inject;
    a.n[0] = n_embd;
    a.n[1] = hc;

    const gpu::metal::Access modes[3] = {gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R};
    const size_t sizes[3] = {4ULL * size_t(rows) * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(hc)};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    8ULL * uint64_t(rows) * uint64_t(hc) * uint64_t(n_embd) + sizes[1],
                                    2ULL * uint64_t(rows) * uint64_t(hc) * uint64_t(n_embd)});
    }
    run("q4_gr_write_kernel", a, stream, {uint32_t(rows * hc), 1, 1}, 256, {a.p, 3, true, nullptr, modes, sizes});
}

void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_write_norm_quant: quantized path requires n_embd % 32 == 0");
    Q4Args a;
    a.p[0] = r;
    a.p[1] = block_out;
    a.p[2] = prev_inject;
    a.p[3] = w_norm;
    a.p[4] = xn;
    a.p[5] = xq;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const gpu::metal::Access modes[6] = {gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t hc_rows = size_t(rows) * size_t(hc);
    const size_t sizes[6] = {4ULL * hc_rows * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             4ULL * hc_rows,
                             4ULL * size_t(hc) * size_t(n_embd),
                             4ULL * hc_rows * size_t(n_embd),
                             xq ? q8_bytes(n_embd, int(hc_rows)) : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    12ULL * hc_rows * uint64_t(n_embd) + sizes[1] + sizes[3] + sizes[5],
                                    6ULL * hc_rows * uint64_t(n_embd)});
    }
    run(xq ? "q4_gr_norm_1_1" : "q4_gr_norm_1_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
        {a.p, xq ? 6u : 5u, true, nullptr, modes, sizes});
}

void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_split_silu_quant: quantized path requires hc_lr % 32 == 0");
    Q4Args a;
    a.p[0] = lo_inj;
    a.p[1] = lo;
    a.p[2] = lo_xq;
    a.p[3] = inject;
    a.n[0] = hc_lr;
    a.n[1] = hc;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(hc_lr + hc),
                             4ULL * size_t(rows) * size_t(hc_lr),
                             lo_xq ? q8_bytes(hc_lr, rows) : 0ULL,
                             inject ? 4ULL * size_t(rows) * size_t(hc) : 0ULL};
    run(lo_xq ? "q4_gr_silu_1_1" : "q4_gr_silu_1_0", a, stream, {uint32_t(rows), 1, 1}, 256,
        {a.p, 4, true, nullptr, modes, sizes});
}

void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_silu_quant: quantized path requires hc_lr % 32 == 0");
    Q4Args a;
    a.p[1] = lo;
    a.p[2] = lo_xq;
    a.n[0] = hc_lr;
    a.n[1] = hc;

    const void* refs[2] = {lo, lo_xq};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::RW, gpu::metal::Access::W};
    const size_t sizes[2] = {4ULL * size_t(rows) * size_t(hc_lr), lo_xq ? q8_bytes(hc_lr, rows) : 0ULL};
    run(lo_xq ? "q4_gr_silu_0_1" : "q4_gr_silu_0_0", a, stream, {uint32_t(rows), 1, 1}, 256,
        {refs, lo_xq ? 2u : 1u, true, nullptr, modes, sizes});
}

void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_quant: quantized path requires n_embd % 32 == 0");
    Q4Args a;
    a.p[0] = xn;
    a.p[1] = gate;
    a.p[2] = mixed;
    a.p[3] = mixed_xq;
    a.n[0] = n_embd;
    a.n[1] = hc;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             mixed_xq ? q8_bytes(n_embd, rows) : 0ULL};
    const char* name = mixed_xq ? (hc == 4 ? "q4_gr_gate_mean_1_4" : "q4_gr_gate_mean_1_0")
                                : (hc == 4 ? "q4_gr_gate_mean_0_4" : "q4_gr_gate_mean_0_0");
    run(name, a, stream, {uint32_t(rows), 1, 1}, 256, {a.p, mixed_xq ? 4u : 3u, true, nullptr, modes, sizes});
}

// ---- 2. PLE N-gram Engram (blk.1) ----

void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    Q4Args a;
    a.p[0] = ple_k;
    a.p[1] = ple_v;
    a.p[2] = hidden;
    a.p[3] = w_norm_key;
    a.p[4] = w_norm_query;
    a.p[5] = w_norm_conv;
    a.p[6] = gated;
    a.p[7] = conv_in;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const gpu::metal::Access modes[8] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t full = 4ULL * size_t(rows) * size_t(hc) * size_t(n_embd);
    const size_t w_sz = 4ULL * size_t(hc) * size_t(n_embd);
    const size_t sizes[8] = {full, 4ULL * size_t(rows) * size_t(n_embd), full, w_sz, w_sz, w_sz, full, full};
    run("q4_ple_gate_norm_kernel", a, stream, {uint32_t(rows * hc), 1, 1}, 256, {a.p, 8, true, nullptr, modes, sizes});
}

void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, float* snap, size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res: hist_len must be 1..16");
    Q4Args a;
    a.p[0] = conv_in;
    a.p[1] = gated;
    a.p[2] = w_conv;
    a.p[3] = hist;
    a.p[4] = hidden;
    a.p[5] = snap;
    a.stride = stride;
    a.n[0] = channels;
    a.n[1] = conv_k;
    a.n[2] = dil;
    a.n[3] = rows;
    a.snaps = snaps;

    const size_t ch_rows = 4ULL * size_t(rows) * size_t(channels);
    const size_t hist_b = 4ULL * size_t(channels) * size_t(hlen);
    const size_t w_b = 4ULL * size_t(channels) * size_t(conv_k);
    if (rows >= 32 && (!snap || !snaps)) {
        const gpu::metal::Access m1[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::RW};
        const size_t s1[5] = {ch_rows, ch_rows, w_b, hist_b, ch_rows};
        run("q4_ple_conv_res_batch_kernel", a, stream, {grid_div(size_t(channels), 256), uint32_t(rows), 1}, 256,
            {a.p, 5, true, nullptr, m1, s1});
        Q4Args ah = a;
        ah.n[1] = hlen;
        const void* r2[2] = {conv_in, hist};
        const gpu::metal::Access m2[2] = {gpu::metal::Access::R, gpu::metal::Access::RW};
        const size_t s2[2] = {ch_rows, hist_b};
        run("q4_ple_hist_update_kernel", ah, stream, {grid_div(size_t(channels), 256), 1, 1}, 256,
            {r2, 2, true, nullptr, m2, s2});
    } else {
        const gpu::metal::Access m[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::RW, gpu::metal::Access::RW, gpu::metal::Access::W};
        const size_t sz[6] = {ch_rows, ch_rows, w_b, hist_b, ch_rows, 0ULL};
        run("q4_ple_conv_res_kernel", a, stream, {grid_div(size_t(channels), 256), 1, 1}, 256,
            {a.p, snap ? 6u : 5u, true, nullptr, m, sz});
    }
}

void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream) {
    if (seqs.n < 1 || seqs.n > SeqStates::kMax)
        throw std::invalid_argument("q4_ple_conv_res_seqs: 1 to 32 sequences");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_seqs: hist_len must be 1..16");
    for (int k = 0; k < seqs.n; ++k) {
        const size_t off = size_t(seqs.first[k]) * size_t(channels);
        q4_ple_conv_res(conv_in + off, gated + off, w_conv, seqs.state[k], hidden + off,
                        channels, conv_k, dil, seqs.rows[k], stream, seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u);
    }
}

// ---- 3. QSA Indexer & Sparse GQA Attention ----

void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % kWarp) != 0)
        throw std::invalid_argument("q4_idx_store_pool: idx_dim must be a multiple of 32 up to 256");
    Q4Args a;
    a.p[0] = idx_kraw;
    a.p[1] = w_k_norm;
    a.p[2] = idx_raw_ring;
    a.p[3] = idx_pool;
    a.p[4] = at;
    a.p[5] = block_axes;
    a.pos = pos;
    a.turn0 = turn0;
    a.n[0] = idx_dim;
    a.n[1] = idx_block;
    a.n[2] = n_rot;
    a.n[3] = sections;
    a.n[4] = rows;
    a.f[0] = theta_scale;
    a.f[1] = eps;

    const size_t kraw_b = 4ULL * size_t(rows) * size_t(idx_dim);
    const size_t norm_b = 4ULL * size_t(idx_dim);
    const size_t ring_b = 4ULL * size_t(kIdxRawRing) * size_t(idx_dim);
    const size_t at_b = at ? 16ULL : 0ULL;
    const size_t ax_b = block_axes ? 12ULL * size_t(rows) : 0ULL;

    if (rows <= kIdxRawRing - idx_block) {
        const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW,
                                             gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sizes[6] = {kraw_b, norm_b, ring_b, 0ULL, at_b, ax_b};
        run("q4_idx_store_pool_small_kernel", a, stream, {uint32_t(rows), 1, 1}, uint32_t(idx_dim),
            {a.p, 6, true, nullptr, modes, sizes});
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool: device `at` is only for small decode/window rows");
        const gpu::metal::Access m1[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t s1[6] = {kraw_b, norm_b, ring_b, 0ULL, 0ULL, ax_b};
        run("q4_idx_pool_only_kernel", a, stream, {uint32_t(rows), 1, 1}, uint32_t(idx_dim),
            {a.p, 6, true, nullptr, m1, s1});
        const void* r2[2] = {idx_kraw, idx_raw_ring};
        const gpu::metal::Access m2[2] = {gpu::metal::Access::R, gpu::metal::Access::RW};
        const size_t s2[2] = {kraw_b, ring_b};
        run("q4_idx_save_tail_kernel", a, stream, {1, 1, 1}, uint32_t(idx_dim), {r2, 2, true, nullptr, m2, s2});
    }
}

void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqs::kMax) throw std::invalid_argument("q4_idx_store_pool_seqs: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % kWarp) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs: bad idx_dim");
    for (int i = 0, m = 0; i < rows; i += m) {
        m = (i + 1 < rows && seqs.raw_ring[i + 1] == seqs.raw_ring[i]) ? 2 : 1;
        q4_idx_store_pool(idx_kraw + size_t(i) * size_t(idx_dim), w_k_norm, seqs.raw_ring[i], seqs.pool[i],
                          idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, m, eps, stream, at + 2 * i, nullptr);
    }
}

void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
    Q4Args a;
    a.p[0] = idx_q;
    a.p[1] = idx_pool;
    a.p[2] = score;
    a.p[3] = at;
    a.pos = pos;
    a.n[0] = score_stride;
    a.n[1] = max_blocks;
    a.n[2] = idx_heads;
    a.n[3] = idx_dim;
    a.n[4] = idx_block;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(idx_heads) * size_t(idx_dim),
                             0ULL,
                             4ULL * size_t(rows) * size_t(score_stride),
                             at ? 8ULL : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = sizes[0] + 4ULL * uint64_t(max_blocks) * uint64_t(idx_dim) + sizes[2];
        const uint64_t fl = 2ULL * uint64_t(rows) * uint64_t(max_blocks) * uint64_t(idx_heads) * uint64_t(idx_dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, b, fl});
    }
    run("q4_qsa_score_kernel", a, stream, {grid_div(size_t(max_blocks), 8), uint32_t(rows), 1}, 256,
        {a.p, 4, true, nullptr, modes, sizes});
}

void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0) return;
    Q4Args a;
    a.p[0] = score;
    a.p[1] = sel_ids;
    a.p[2] = sel_count;
    a.p[3] = at;
    a.pos = pos;
    a.n[0] = score_stride;
    a.n[1] = sel_cap;
    a.n[2] = top_blocks;
    a.n[3] = idx_block;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(score_stride),
                             4ULL * size_t(rows) * size_t(sel_cap),
                             4ULL * size_t(rows),
                             at ? 8ULL : 0ULL};
    run("q4_qsa_topk_kernel", a, stream, {uint32_t(rows), 1, 1}, 256, {a.p, 4, true, nullptr, modes, sizes});
}

void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16 || n_head % n_kv != 0)
        throw std::invalid_argument("q4_qsa_attend: unsupported head geometry");
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
    const size_t need_floats = acc_floats + 2 * ml_floats;

    Q4Args a;
    a.p[0] = q;
    a.p[1] = is_q8 ? nullptr : keys;
    a.p[2] = is_q8 ? nullptr : vals;
    a.p[3] = is_q8 ? kq8.codes : nullptr;
    a.p[4] = is_q8 ? kq8.scales : nullptr;
    a.p[5] = is_q8 ? vq8.codes : nullptr;
    a.p[6] = is_q8 ? vq8.scales : nullptr;
    a.p[7] = sel_ids;
    a.p[8] = sel_count;
    a.kv_rs = is_q8 ? (kq8.rs ? kq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.v_rs = is_q8 ? (vq8.rs ? vq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.n[0] = sel_cap;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.f[0] = scale;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_b = is_q8 ? (2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim + dim / 16))
                                    : (4ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * q_b + kv_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * uint64_t(dim)});
    }

    if (rows <= 16 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        a.p[9] = part_acc;
        a.p[10] = part_m;
        a.p[11] = part_l;
        a.p[12] = out;

        const gpu::metal::Access m1[12] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W
        };
        const size_t s1[12] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b,
                               4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats};
        const char* ksplit = is_q8 ? (G <= 8 ? "q4_qsa_attend_split_q8_8" : "q4_qsa_attend_split_q8_16")
                                   : (G <= 8 ? "q4_qsa_attend_split_f16_8" : "q4_qsa_attend_split_f16_16");
        run(ksplit, a, stream, {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256,
            {a.p, 12, true, nullptr, m1, s1});

        const void* r2[4] = {part_acc, part_m, part_l, out};
        const gpu::metal::Access m2[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t s2[4] = {4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats, q_b};
        run("q4_qsa_merge_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
            {r2, 4, true, nullptr, m2, s2});
    } else {
        a.p[9] = out;
        const gpu::metal::Access m[10] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W
        };
        const size_t s[10] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b, q_b};
        const bool use_mma = (dim == 256 && G <= 8 && gpu::metal::optimize());
        const char* kbatch = use_mma
            ? (is_q8 ? "q4_qsa_attend_batch_mma_q8_8" : "q4_qsa_attend_batch_mma_f16_8")
            : (is_q8 ? (G <= 8 ? "q4_qsa_attend_batch_q8_8" : "q4_qsa_attend_batch_q8_16")
                     : (G <= 8 ? "q4_qsa_attend_batch_f16_8" : "q4_qsa_attend_batch_f16_16"));
        run(kbatch, a, stream, {uint32_t(n_kv), uint32_t(rows), 1}, use_mma ? 128 : 256, {a.p, 10, true, nullptr, m, s});
    }
}

// ---- 4. MTP (blk.40) Input Fusion & Split ----

void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    Q4Args a;
    a.p[0] = e;
    a.p[1] = h;
    a.p[2] = w_enorm;
    a.p[3] = w_hnorm;
    a.p[4] = eh_in;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[5] = {4ULL * size_t(rows) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(n_embd),
                             4ULL * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(hc) * size_t(2 * n_embd)};
    run("q4_mtp_eh_concat_kernel", a, stream, {uint32_t(rows * hc), 1, 1}, 256, {a.p, 5, true, nullptr, modes, sizes});
}

void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream) {
    if (rows <= 0) return;
    Q4Args a;
    a.p[0] = in;
    a.p[1] = out_a;
    a.p[2] = out_b;
    a.n[0] = na;
    a.n[1] = nb;
    a.n[2] = rows;

    const size_t total = size_t(rows) * size_t(na + nb);
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[3] = {4ULL * total, 4ULL * size_t(rows) * size_t(na), 4ULL * size_t(rows) * size_t(nb)};
    run("q4_split_2d_kernel", a, stream, {grid_div(total, 256), 1, 1}, 256, {a.p, 3, true, nullptr, modes, sizes});
}

// ---- 5. Fused GDN Decode ----

void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a_vec, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, float* snap_past, float* snap_state,
                         size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t gate_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t head_b = 4ULL * size_t(v_heads);
    const size_t state_b = 4ULL * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t norm_b = 4ULL * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, rows) : 0ULL;

    Q4Args a;
    a.p[0] = qkv_gate;
    a.p[1] = beta_alpha;
    a.p[2] = conv_w;
    a.p[3] = past;
    a.p[4] = qkv_tmp;
    a.p[5] = alpha_tmp;
    a.p[6] = beta_tmp;
    a.p[7] = dt;
    a.p[8] = a_vec;
    a.p[9] = state;
    a.p[10] = o_norm;
    a.p[11] = out;
    a.p[12] = out_xq;
    a.p[13] = snap_past;
    a.stride = stride;
    a.n[0] = s_dim;
    a.n[1] = v_heads;
    a.n[2] = k_heads;
    a.n[3] = rows;
    a.n[4] = conv_dim;
    a.snaps = snap_past ? snaps : 0u;
    a.f[0] = eps;

    // 1) Conv4+SiLU + Q/K L2 norm + alpha/beta gates
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, qg_b + qkv_b + past_b * 2ULL,
                                    10ULL * uint64_t(rows) * uint64_t(conv_dim)});
    }
    {
        const void* r1[10] = {qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a_vec, snap_past};
        const gpu::metal::Access m1[10] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                           gpu::metal::Access::RW, gpu::metal::Access::W, gpu::metal::Access::W,
                                           gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R,
                                           gpu::metal::Access::W};
        const size_t s1[10] = {qg_b, ba_b, cw_b, past_b, qkv_b, gate_b, gate_b, head_b, head_b, 0ULL};
        run("q4_gdn_conv_l2_gates_kernel", a, stream, {uint32_t(conv_heads + 1), 1, 1}, uint32_t(s_dim),
            {r1, snap_past ? 10u : 9u, true, nullptr, m1, s1});
    }

    // 2) Register-resident state update (4 columns = 128 threads per TG)
    a.p[13] = snap_state;
    a.snaps = snap_state ? snaps : 0u;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, state_b * 2ULL + qkv_b + out_b,
                                    6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    {
        const void* r2[6] = {qkv_tmp, alpha_tmp, beta_tmp, state, out, snap_state};
        const gpu::metal::Access m2[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t s2[6] = {qkv_b, gate_b, gate_b, state_b, out_b, 0ULL};
        run("q4_gdn_state_reg_128_kernel", a, stream, {uint32_t(v_heads * (s_dim / 4)), 1, 1}, 128,
            {r2, snap_state ? 6u : 5u, true, nullptr, m2, s2});
    }

    // 3) Per-head RMSNorm + strided sigmoid(z) gate + optional Q8_1 quantization
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, out_b * 2ULL + qg_b + xq_b,
                                    6ULL * uint64_t(rows) * uint64_t(d_inner)});
    }
    {
        const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
        const gpu::metal::Access m3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW, gpu::metal::Access::W};
        const size_t s3[4] = {qg_b, norm_b, out_b, xq_b};
        run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a, stream,
            {uint32_t(rows * v_heads), 1, 1}, uint32_t(s_dim),
            {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
    }
}

void q4_shexp_gate_mul(const float* w_gate, const float* xn, float* fo, int n_embd, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    Q4Args a;
    a.p[0] = w_gate;
    a.p[1] = xn;
    a.p[2] = fo;
    a.n[0] = n_embd;
    const size_t w_b = 4ULL * size_t(n_embd);
    const size_t row_b = 4ULL * size_t(rows) * size_t(n_embd);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, w_b + row_b * 3ULL,
                                    3ULL * uint64_t(rows) * uint64_t(n_embd)});
    }
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW};
    const size_t sizes[3] = {w_b, row_b, row_b};
    run("q4_shexp_gate_mul_kernel", a, stream, {uint32_t(rows), 1, 1}, 256, {a.p, 3, true, nullptr, modes, sizes});
}

bool q4_gr_up_gate_mean_quant(const void* w_up, int w_type, const void* lo_q8, const float* gr_xn,
                              float* out, void* out_xq, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (rows <= 0 || rows > 8 || hc != 4 || hc_lr != 256 || n_embd <= 0 || (n_embd % 32) != 0) return false;
    if (!w_up || !lo_q8 || !gr_xn || !out) return false;
    const bool r8 = rows > 4;
    const char* name = nullptr;
    size_t row_bytes = 0;
    if (w_type == 14) {
        name = r8 ? (out_xq ? "q4_gr_up_q6_K_r8_1" : "q4_gr_up_q6_K_r8_0")
                  : (out_xq ? "q4_gr_up_q6_K_1" : "q4_gr_up_q6_K_0");
        row_bytes = 210ULL;
    } else if (w_type == 8) {
        name = r8 ? (out_xq ? "q4_gr_up_q8_0_r8_1" : "q4_gr_up_q8_0_r8_0")
                  : (out_xq ? "q4_gr_up_q8_0_1" : "q4_gr_up_q8_0_0");
        row_bytes = 8ULL * 34ULL;
    } else if (w_type == 12) {
        name = r8 ? (out_xq ? "q4_gr_up_q4_K_r8_1" : "q4_gr_up_q4_K_r8_0")
                  : (out_xq ? "q4_gr_up_q4_K_1" : "q4_gr_up_q4_K_0");
        row_bytes = 144ULL;
    } else {
        return false;
    }
    Q4Args a;
    a.p[0] = w_up;
    a.p[1] = lo_q8;
    a.p[2] = gr_xn;
    a.p[3] = out;
    a.p[4] = out_xq;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.n[2] = hc_lr;
    a.n[3] = rows;

    const size_t w_b = row_bytes * size_t(hc) * size_t(n_embd);
    const size_t lo_b = size_t(rows) * size_t(hc_lr / 32) * 36ULL;
    const size_t xn_b = 4ULL * size_t(rows) * size_t(hc) * size_t(n_embd);
    const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
    const size_t xq_b = out_xq ? size_t(rows) * size_t(n_embd / 32) * 36ULL : 0ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, w_b + lo_b + xn_b + out_b + xq_b,
                                    2ULL * uint64_t(rows) * uint64_t(hc) * uint64_t(n_embd) * uint64_t(hc_lr)});
    }
    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[5] = {w_b, lo_b, xn_b, out_b, xq_b};
    run(name, a, stream, {uint32_t(n_embd / 32), 1, 1}, 512,
        {a.p, out_xq ? 5u : 4u, true, nullptr, modes, sizes});
    return true;
}

}  // namespace strata::poly
