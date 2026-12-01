// metal/src/poly/inkling.cpp - Inkling 2's kernels on Metal (inkling2_kernels.hpp, inkling.metal), and the shared
// entry points only its layers call here: rms_norm_many(), gemv_set() and situ_rows().  A row quantized in the launch
// that makes it (inkling2.cu's fusions) has the bytes native_quantize_q8_1() gives it here, and a fused norm is
// poly_norm's arithmetic, so that native_add_rms_norm_q8_1() and the launches it stands for agree.
#include "inkling2_kernels.hpp"

#include "launch.hpp"
#include "quantized.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

struct Args {
    const void* p[72]{};
    int64_t pos = 0;
    uint64_t stride = 0;
    int n[24]{};
    float f[16]{};
};
static_assert(sizeof(Args) == 752);

const std::string& source() {
    static const std::string s = metal_detail::read_source(STRATA_POLY_INKLING_SOURCE);
    return s;
}

const std::string& flash_source() {
    static const std::string s = metal_detail::read_source(STRATA_POLY_INKLING_FLASH_SOURCE);
    return s;
}

template <class A>
void run(const char* name, const A& a, void* stream, gpu::metal::Grid groups, uint32_t threads, size_t shared = 0,
         gpu::metal::Resources res = {}) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_inkling", source(), name, a, stream, groups, threads, res, shared);
}

uint32_t blocks(size_t n, uint32_t per) { return uint32_t((n + per - 1) / per); }

uint32_t pipe_max_threads(const char* name) {
    std::string err;
    return gpu::metal::max_threads(gpu::metal::pipeline("poly_inkling", source().c_str(), name, err));
}

// The mix kernels stride by the threadgroup width over at least 3 slots a thread up to 3,072 values (4 above), so a
// GPU whose pipeline allows fewer than 1,024 threads (M1 Max: 832) runs them narrower, in whole SIMD groups.
uint32_t mix_threads(const char* name, int n_embd) {
    const uint32_t t = std::min<uint32_t>(1024, pipe_max_threads(name)) & ~31u;
    if (t * (n_embd <= 3072 ? 3u : 4u) < uint32_t(n_embd))
        throw std::invalid_argument(std::string(name) + ": the GPU's threadgroup limit cannot cover the row");
    return t;
}

[[noreturn]] void unported(const char* what) { throw std::invalid_argument(std::string("Metal has no ") + what); }

void elem(Args& a, int kind, size_t n, void* stream, gpu::metal::Resources res = {}) {
    if (!n) return;
    a.n[0] = kind;
    a.stride = n;
    run("ink_elem", a, stream, {blocks(n, 256), 1, 1}, 256, 0, res);
}

}  // namespace

// ---- shared entry points ----

void rms_norm_many(const float* const* x, const float* const* w, float* const* y, int count, int n, int rows, float eps,
                   void* stream) {
    for (int j = 0; j < count; ++j) rms_norm(x[j], w[j], y[j], n, rows, eps, stream);
}

namespace {
void gemv_many(const void* const* w, const float* const* x, float* const* y, const int* n_out, int count, int n_in,
               int rows, bool bf16, void* stream) {
    if (count < 1 || count > 6) throw std::invalid_argument("gemv_set: 1 to 6 matrices");
    if (rows <= 0) return;
    Args a;
    int total = 0;
    for (int j = 0; j < count; ++j) {
        a.p[j] = w[j], a.p[6 + j] = x[j], a.p[12 + j] = y[j], a.n[j] = n_out[j];
        total += n_out[j];
    }
    a.n[7] = n_in, a.n[8] = rows, a.n[9] = bf16;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = (bf16 ? 2ULL : 4ULL) * uint64_t(total) * n_in + 4ULL * uint64_t(n_in) * rows + 4ULL * uint64_t(total) * rows;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, b, 2ULL * uint64_t(rows) * total * n_in});
    }
    run("ink_gemv_set", a, stream, {uint32_t(total), uint32_t(rows), 1}, n_in < 128 ? 32 : sum_threads(n_in) / 4, 0,
        [&]() -> gpu::metal::Resources {
            static thread_local const void* refs[18];
            static thread_local gpu::metal::Access modes[18];
            static thread_local size_t sizes[18];
            for (int j = 0; j < count; ++j) {
                refs[3 * j] = w[j];
                refs[3 * j + 1] = x[j];
                refs[3 * j + 2] = y[j];
                modes[3 * j] = gpu::metal::Access::R;
                modes[3 * j + 1] = gpu::metal::Access::R;
                modes[3 * j + 2] = gpu::metal::Access::W;
                sizes[3 * j] = (bf16 ? 2ULL : 4ULL) * size_t(n_out[j]) * size_t(n_in);
                sizes[3 * j + 1] = 4ULL * size_t(n_in) * size_t(rows);
                sizes[3 * j + 2] = 4ULL * size_t(n_out[j]) * size_t(rows);
            }
            return {refs, size_t(3 * count), true, nullptr, modes, sizes};
        }());
}
}  // namespace

void gemv_set(const float* const* w, const float* const* x, float* const* y, const int* n_out, int count, int n_in,
              int rows, void* stream) {
    const void* m[6];
    std::copy(w, w + count, m);
    gemv_many(m, x, y, n_out, count, n_in, rows, false, stream);
}

void situ_rows(const float* gate_up, float* out, int n, int rows, float beta, float lb, void* stream, void* q8,
               const ExpertScales* scales) {
    if (rows <= 0) return;
    if (q8 && n % 32 != 0) throw std::invalid_argument("situ_rows: quantized rows of a multiple of 32");
    struct SituArgs {
        const void* p[6]{};
        int n = 0, rows = 0;
        float beta = 0, lb = 0;
        int e[32]{};
    } a;
    static_assert(sizeof(SituArgs) == 192);
    a.p[0] = gate_up;
    a.p[1] = out;
    if (scales) {
        a.p[2] = scales->gate;
        a.p[3] = scales->up;
        a.p[4] = scales->ids;
        if ((scales->gate || scales->up) && !scales->ids && rows > 32)
            throw std::invalid_argument("situ_rows: more than 32 rows of experts named on the host");
        std::copy(scales->e, scales->e + 32, a.e);
    }
    a.p[5] = q8;   // the rows back to back, as one vector
    a.n = n;
    a.rows = rows;
    a.beta = beta;
    a.lb = lb;
    const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R,
                                       gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[6] = {8ULL * size_t(n) * size_t(rows), 4ULL * size_t(n) * size_t(rows), 0ULL, 0ULL,
                             (scales && scales->ids) ? 4ULL * size_t(rows) : 0ULL,
                             q8 ? kernels::native_q8_1_bytes(n, rows) : 0ULL};
    run("ink_situ", a, stream, {blocks(n, 64), uint32_t(rows), 1}, 64, 0, {a.p, 6, true, nullptr, modes, sizes});
}
bool situ_half_rows(const float* gate_up, void* out_h, int n, int rows, float beta, float lb, void* stream,
                    const ExpertScales* scales) {
    if (!metal_detail::mm_rows(n)) return false;
    if (rows <= 0) return true;
    struct SituArgs {
        const void* p[6]{};
        int n = 0, rows = 0;
        float beta = 0, lb = 0;
        int e[32]{};
    } a;
    static_assert(sizeof(SituArgs) == 192);
    a.p[0] = gate_up;
    a.p[1] = out_h;
    if (scales) {
        a.p[2] = scales->gate;
        a.p[3] = scales->up;
        a.p[4] = scales->ids;
        if ((scales->gate || scales->up) && !scales->ids && rows > 32)
            throw std::invalid_argument("situ_half_rows: more than 32 rows of experts named on the host");
        std::copy(scales->e, scales->e + 32, a.e);
    }
    a.n = n;
    a.rows = rows;
    a.beta = beta;
    a.lb = lb;
    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R,
                                       gpu::metal::Access::R, gpu::metal::Access::R};
    const size_t sizes[5] = {8ULL * size_t(n) * size_t(rows), 2ULL * size_t(n) * size_t(rows), 0ULL, 0ULL,
                             (scales && scales->ids) ? 4ULL * size_t(rows) : 0ULL};
    run("ink_situ_half", a, stream, {blocks(n, 64), uint32_t(rows), 1}, 64, 0, {a.p, 5, true, nullptr, modes, sizes});
    return true;
}

// ---- the mixes ----

namespace {
void mix(const InkStates& states, const float* const* query, int n_query, float* const* out, int jobs, int n_embd,
         int rows, const float* norm_w, float* norm_out, float eps, void* stream, void* q8 = nullptr) {
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > 4 || jobs < 1 || jobs > 12)
        throw std::invalid_argument("ink_mix: 1 to 6 states, 1 to 4 queries, 1 to 12 jobs");
    if (rows <= 0) return;
    if (n_embd > 4 * 1024) throw std::invalid_argument("ink_mix: rows of up to 4,096 values");
    Args a;
    for (int s = 0; s < states.n; ++s) a.p[s] = states.p[s];
    for (int k = 0; k < jobs; ++k) {
        a.p[6 + k] = query[k];
        for (int j = 0; j < n_query; ++j) a.p[18 + 4 * k + j] = out[k * n_query + j];
    }
    a.p[66] = norm_w;
    a.p[67] = norm_out;
    a.p[68] = q8;
    a.n[0] = states.n;
    a.n[1] = n_query;
    a.n[2] = n_embd;
    a.f[0] = eps;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = 4ULL * uint64_t(rows) * jobs * uint64_t(n_embd) * (states.n + n_query + (norm_out ? 1 : 0));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::ConvMix, b, 2ULL * uint64_t(rows) * jobs * n_embd * states.n * n_query});
    }
    const void* refs[70];
    gpu::metal::Access modes[70];
    size_t sizes[70];
    size_t k = 0;
    const size_t vec_b = 4ULL * size_t(rows) * size_t(n_embd);
    for (int s = 0; s < states.n; ++s) {
        refs[k] = states.p[s]; modes[k] = gpu::metal::Access::R; sizes[k] = vec_b; ++k;
    }
    for (int j = 0; j < jobs; ++j) {
        refs[k] = query[j]; modes[k] = gpu::metal::Access::R; sizes[k] = 4ULL * size_t(n_embd) * size_t(n_query); ++k;
        for (int q = 0; q < n_query; ++q) {
            refs[k] = out[j * n_query + q]; modes[k] = gpu::metal::Access::W; sizes[k] = vec_b; ++k;
        }
    }
    if (norm_w) { refs[k] = norm_w; modes[k] = gpu::metal::Access::R; sizes[k] = 4ULL * size_t(n_embd); ++k; }
    if (norm_out) { refs[k] = norm_out; modes[k] = gpu::metal::Access::W; sizes[k] = vec_b; ++k; }
    if (q8) { refs[k] = q8; modes[k] = gpu::metal::Access::W; sizes[k] = kernels::native_q8_1_bytes(n_embd, rows); ++k; }
    run("ink_mix", a, stream, {uint32_t(rows), uint32_t(jobs), 1}, mix_threads("ink_mix", n_embd), 0,
        {refs, k, true, nullptr, modes, sizes});
}
}  // namespace

void ink_mix(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
             void* stream) {
    mix(states, &query, n_query, out, 1, n_embd, rows, nullptr, nullptr, 0.f, stream);
}

void ink_mix_many(const InkStates& states, const float* const* query, int n_query, float* const* out, int jobs,
                  int n_embd, void* stream, int rows) {
    mix(states, query, n_query, out, jobs, n_embd, rows, nullptr, nullptr, 0.f, stream);
}

void ink_mix_norm(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
                  const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) {
    if ((q8 || ffn) && (!norm_out || (ffn && (!q8 || !norm_w))))
        throw std::invalid_argument("ink_mix_norm: quantized norm needs norm_out (and norm_w/q8 for ffn)");
    mix(states, &query, n_query, out, 1, n_embd, rows, norm_w, norm_out, eps, stream, q8);
}

void ink_norm_many_q8_rows(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count,
                           int n, int rows, float eps, void* stream) {
    if (count < 1 || count > 3 || n % 32 != 0 || rows <= 0)
        throw std::invalid_argument("ink_norm_many_q8_rows: 1 to 3 inputs of 32k");
    Args a;
    for (int j = 0; j < count; ++j) a.p[j] = x[j], a.p[3 + j] = w[j], a.p[6 + j] = y[j], a.p[9 + j] = q8[j];
    a.n[0] = n;
    a.f[0] = eps;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = uint64_t(count) * (8ULL * uint64_t(n) * rows + kernels::native_q8_1_bytes(n, rows));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, b, 4ULL * uint64_t(count) * n * rows});
    }
    const size_t vec_b = 4ULL * size_t(n) * size_t(rows);
    const size_t w_b = 4ULL * size_t(n);
    const size_t q8_b = kernels::native_q8_1_bytes(n, rows);
    const void* refs[12];
    gpu::metal::Access modes[12];
    size_t sizes[12];
    for (int j = 0; j < count; ++j) {
        refs[4 * j] = x[j]; modes[4 * j] = gpu::metal::Access::R; sizes[4 * j] = vec_b;
        refs[4 * j + 1] = w[j]; modes[4 * j + 1] = gpu::metal::Access::R; sizes[4 * j + 1] = w_b;
        refs[4 * j + 2] = y[j]; modes[4 * j + 2] = gpu::metal::Access::W; sizes[4 * j + 2] = vec_b;
        refs[4 * j + 3] = q8[j]; modes[4 * j + 3] = gpu::metal::Access::W; sizes[4 * j + 3] = q8_b;
    }
    run("ink_norm_q8", a, stream, {uint32_t(rows), uint32_t(count), 1}, sum_threads(n), 0,
        {refs, size_t(4 * count), true, nullptr, modes, sizes});
}

void ink_norm_many_q8(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count, int n,
                      float eps, void* stream) {
    ink_norm_many_q8_rows(x, w, y, q8, count, n, 1, eps, stream);
}

void ink_add_norm_q8_rows(float* x, const float* add, const float* w, float* y, void* q8, int n, int rows, float eps,
                          void* stream) {
    if (n % 32 != 0 || rows <= 0) throw std::invalid_argument("ink_add_norm_q8_rows: rows of 32k");
    Args a;
    a.p[0] = x, a.p[3] = w, a.p[6] = y, a.p[9] = q8, a.p[12] = add;
    a.n[0] = n, a.n[1] = 2;
    a.f[0] = eps;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = 12ULL * uint64_t(n) * rows + kernels::native_q8_1_bytes(n, rows);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, b, 5ULL * uint64_t(n) * rows});
    }
    const size_t vec_b = 4ULL * size_t(n) * size_t(rows);
    const void* refs[5] = {x, w, y, q8, add};
    const gpu::metal::Access modes[5] = {gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::W,
                                       gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[5] = {vec_b, 4ULL * size_t(n), vec_b, kernels::native_q8_1_bytes(n, rows), add ? vec_b : 0ULL};
    run("ink_norm_q8", a, stream, {uint32_t(rows), 1, 1}, sum_threads(n), 0, {refs, 5, true, nullptr, modes, sizes});
}

// ---- the loop controllers ----

void ink_cat_norm_set(const float* const* cur, const float* const* msg, float* const* out, int count, int n_embd,
                      int rows, void* stream) {
    if (count < 1 || count > 3) throw std::invalid_argument("ink_cat_norm_set: 1 to 3 pairs");
    if (rows <= 0) return;
    Args a;
    const void* refs[9];
    gpu::metal::Access modes[9];
    size_t sizes[9];
    const size_t vec_b = 4ULL * size_t(n_embd) * size_t(rows);
    for (int j = 0; j < count; ++j) {
        a.p[j] = cur[j];
        a.p[3 + j] = msg[j];
        a.p[6 + j] = out[j];
        refs[3 * j] = cur[j]; modes[3 * j] = gpu::metal::Access::R; sizes[3 * j] = vec_b;
        refs[3 * j + 1] = msg[j]; modes[3 * j + 1] = gpu::metal::Access::R; sizes[3 * j + 1] = vec_b;
        refs[3 * j + 2] = out[j]; modes[3 * j + 2] = gpu::metal::Access::W; sizes[3 * j + 2] = 2ULL * vec_b;
    }
    a.n[0] = n_embd;
    run("ink_cat_norm", a, stream, {uint32_t(rows), uint32_t(count), 1}, 256, 0,
        {refs, size_t(3 * count), true, nullptr, modes, sizes});
}

void ink_cat_norm(const float* cur, const float* msg, float* out, int n_embd, int rows, void* stream) {
    ink_cat_norm_set(&cur, &msg, &out, 1, n_embd, rows, stream);
}

bool ink_ctrl_down(const float* const* cur, const float* const* msg, const void* const* down, float* const* ch,
                   int count, int n_embd, int rank, int rows, void* stream, bool bf16) {
    if (count < 1 || count > 3) throw std::invalid_argument("ink_ctrl_down: 1 to 3 controllers");
    static const int env_pg = [] {   // STRATA_INK_DOWN_ROWS: outputs a threadgroup (1, 2, 4 or 8; 0: auto)
        const char* v = std::getenv("STRATA_INK_DOWN_ROWS");
        const int n = v ? std::atoi(v) : 0;
        return n == 1 || n == 2 || n == 4 || n == 8 ? n : 0;
    }();
    const int per_group = env_pg ? env_pg : (count == 1 && rows == 1 ? 1 : 2);
    if (rank % per_group != 0 || 2 * n_embd > 24 * 256) return false;   // 24 values a thread
    if (rows <= 0) return true;
    Args a;
    const void* refs[12];
    gpu::metal::Access modes[12];
    size_t sizes[12];
    const size_t vec_b = 4ULL * size_t(n_embd) * size_t(rows);
    const size_t down_b = (bf16 ? 2ULL : 4ULL) * 2ULL * size_t(n_embd) * size_t(rank);
    const size_t ch_b = 4ULL * size_t(rank) * size_t(rows);
    for (int j = 0; j < count; ++j) {
        a.p[j] = cur[j], a.p[3 + j] = msg[j], a.p[6 + j] = down[j], a.p[9 + j] = ch[j];
        refs[4 * j] = cur[j]; modes[4 * j] = gpu::metal::Access::R; sizes[4 * j] = vec_b;
        refs[4 * j + 1] = msg[j]; modes[4 * j + 1] = gpu::metal::Access::R; sizes[4 * j + 1] = vec_b;
        refs[4 * j + 2] = down[j]; modes[4 * j + 2] = gpu::metal::Access::R; sizes[4 * j + 2] = down_b;
        refs[4 * j + 3] = ch[j]; modes[4 * j + 3] = gpu::metal::Access::W; sizes[4 * j + 3] = ch_b;
    }
    a.n[0] = n_embd, a.n[1] = rank, a.n[2] = bf16, a.n[3] = per_group;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = uint64_t(count) * ((bf16 ? 4ULL : 8ULL) * uint64_t(n_embd) * rank + 8ULL * uint64_t(n_embd) * rows);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b, 4ULL * uint64_t(count) * rows * n_embd * rank});
    }
    run(bf16 ? "ink_ctrl_down_bf16" : "ink_ctrl_down_f32", a, stream, {uint32_t(count * rank / per_group), uint32_t(rows), 1}, 256,
        0, {refs, size_t(4 * count), true, nullptr, modes, sizes});
    return true;
}

void ink_gate_set(const float* const* cur, const float* const* msg, const float* const* gain,
                  const float* const* forget, float* const* out, int count, size_t n, void* stream) {
    if (count < 1 || count > 3) throw std::invalid_argument("ink_gate_set: 1 to 3 controllers");
    if (!n) return;
    Args a;
    const void* refs[15];
    gpu::metal::Access modes[15];
    size_t sizes[15];
    const size_t vec_b = 4ULL * n;
    for (int j = 0; j < count; ++j) {
        a.p[j] = cur[j];
        a.p[3 + j] = msg[j];
        a.p[6 + j] = gain[j];
        a.p[9 + j] = forget[j];
        a.p[12 + j] = out[j];
        refs[5 * j] = cur[j]; modes[5 * j] = gpu::metal::Access::R; sizes[5 * j] = vec_b;
        refs[5 * j + 1] = msg[j]; modes[5 * j + 1] = gpu::metal::Access::R; sizes[5 * j + 1] = vec_b;
        refs[5 * j + 2] = gain[j]; modes[5 * j + 2] = gpu::metal::Access::R; sizes[5 * j + 2] = vec_b;
        refs[5 * j + 3] = forget[j]; modes[5 * j + 3] = gpu::metal::Access::R; sizes[5 * j + 3] = vec_b;
        refs[5 * j + 4] = out[j]; modes[5 * j + 4] = gpu::metal::Access::W; sizes[5 * j + 4] = vec_b;
    }
    a.n[0] = count;
    a.stride = n;
    run("ink_gate", a, stream, {blocks(n, 256), 1, 1}, 256, 0, {refs, size_t(5 * count), true, nullptr, modes, sizes});
}

void ink_gate(const float* cur, const float* msg, const float* gain, const float* forget, float* out, size_t n,
              void* stream) {
    ink_gate_set(&cur, &msg, &gain, &forget, &out, 1, n, stream);
}

void ink_gate_norm_q8_rows(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                           const float* w, float* y, void* q8, int n, int rows, float eps, void* stream) {
    if (n % 32 != 0 || rows <= 0) throw std::invalid_argument("ink_gate_norm_q8: rows of 32k");
    Args a;
    a.p[0] = cur, a.p[3] = w, a.p[6] = y, a.p[9] = q8, a.p[12] = msg, a.p[13] = gain, a.p[14] = forget, a.p[15] = out;
    a.n[0] = n, a.n[1] = 1;
    a.f[0] = eps;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = 20ULL * uint64_t(n) * rows + kernels::native_q8_1_bytes(n, rows);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, b, 6ULL * uint64_t(n) * rows});
    }
    const size_t vec_b = 4ULL * size_t(n) * size_t(rows);
    const void* refs[8] = {cur, w, y, q8, msg, gain, forget, out};
    const gpu::metal::Access modes[8] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                                       gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R,
                                       gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[8] = {vec_b, 4ULL * size_t(n), vec_b, kernels::native_q8_1_bytes(n, rows), vec_b, vec_b, vec_b, vec_b};
    run("ink_norm_q8", a, stream, {uint32_t(rows), 1, 1}, sum_threads(n), 0, {refs, 8, true, nullptr, modes, sizes});
}

void ink_gate_norm_q8(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                      const float* w, float* y, void* q8, int n, float eps, void* stream) {
    ink_gate_norm_q8_rows(cur, msg, gain, forget, out, w, y, q8, n, 1, eps, stream);
}

void ink_control3_gate_rows(const float* const* cur, const float* const* msg, const float* const* ch,
                            const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank,
                            int rows, void* stream, int count, bool bf16) {
    if (rank >= 128) throw std::invalid_argument("ink_control3_gate: gemv_set() takes products this wide otherwise");
    if (count < 1 || count > 3) throw std::invalid_argument("ink_control3_gate: 1 to 3 controllers");
    if (rows <= 0) return;
    Args a;
    const void* refs[18];
    gpu::metal::Access modes[18];
    size_t sizes[18];
    const size_t vec_b = 4ULL * size_t(n) * size_t(rows);
    const size_t ch_b = 4ULL * size_t(rank) * size_t(rows);
    const size_t w_b = (bf16 ? 2ULL : 4ULL) * size_t(n) * size_t(rank);
    for (int j = 0; j < count; ++j) {
        a.p[j] = cur[j];
        a.p[3 + j] = msg[j];
        a.p[6 + j] = ch[j];
        a.p[9 + j] = gain_w[j];
        a.p[12 + j] = forget_w[j];
        a.p[15 + j] = out[j];
        refs[6 * j] = cur[j]; modes[6 * j] = gpu::metal::Access::R; sizes[6 * j] = vec_b;
        refs[6 * j + 1] = msg[j]; modes[6 * j + 1] = gpu::metal::Access::R; sizes[6 * j + 1] = vec_b;
        refs[6 * j + 2] = ch[j]; modes[6 * j + 2] = gpu::metal::Access::R; sizes[6 * j + 2] = ch_b;
        refs[6 * j + 3] = gain_w[j]; modes[6 * j + 3] = gpu::metal::Access::R; sizes[6 * j + 3] = w_b;
        refs[6 * j + 4] = forget_w[j]; modes[6 * j + 4] = gpu::metal::Access::R; sizes[6 * j + 4] = w_b;
        refs[6 * j + 5] = out[j]; modes[6 * j + 5] = gpu::metal::Access::W; sizes[6 * j + 5] = vec_b;
    }
    a.n[0] = n;
    a.n[1] = rank;
    a.n[2] = count;
    a.n[3] = bf16;
    a.n[4] = 1;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = uint64_t(count) * ((bf16 ? 4ULL : 8ULL) * uint64_t(n) * rank + 12ULL * uint64_t(n) * rows);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b, 4ULL * uint64_t(count) * rows * n * rank});
    }
    run(bf16 ? "ink_control3_gate_bf16" : "ink_control3_gate_f32", a, stream, {blocks((size_t) n, 8), uint32_t(rows), 1},
        256, 0, {refs, size_t(6 * count), true, nullptr, modes, sizes});
}

void ink_control3_gate(const float* const* cur, const float* const* msg, const float* const* ch,
                       const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank,
                       void* stream, int count, bool bf16) {
    ink_control3_gate_rows(cur, msg, ch, gain_w, forget_w, out, n, rank, 1, stream, count, bf16);
}

// ---- the convolutions ----

namespace {
float conv_norm(const float* dyn, int taps) { return 1.0f / std::sqrt((float) ((dyn ? 2 : 1) * taps + 1)); }
}  // namespace

void ink_conv_few(const InkConv& a, const InkConv& b, int channels, int heads, int taps, int rows, void* stream,
                  size_t snap_stride, unsigned snap_bits) {
    if (taps < 2 || taps > 8 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_conv_few: 2 to 8 taps, 1 to 8 rows");
    Args g;
    const InkConv* jobs[2] = {&a, &b};
    for (int j = 0; j < 2; ++j) {
        const InkConv& c = *jobs[j];
        const void* p[8] = {c.x, c.state, c.w, c.dyn, c.out, snap_bits ? c.snap : nullptr, c.acc, c.keep};
        std::copy(p, p + 8, g.p + 8 * j);
        g.n[4 + j] = c.mode;
        g.f[j] = c.a;
        g.f[2 + j] = conv_norm(c.dyn, taps);
    }
    g.n[0] = channels;
    g.n[1] = heads;
    g.n[2] = taps;
    g.n[3] = rows;
    g.n[6] = (int) snap_bits;
    g.stride = snap_stride;
    gpu::metal::Access modes[16];
    size_t sizes[16];
    const int nj = b.x ? 2 : 1;
    const size_t row_b = 4ULL * size_t(channels) * size_t(rows);
    const size_t st_b = 4ULL * size_t(channels) * size_t(taps);
    const size_t w_b = 4ULL * size_t(channels) * size_t(taps);
    const size_t dyn_b = 4ULL * size_t(rows) * size_t(heads) * size_t(taps);
    for (int j = 0; j < nj; ++j) {
        modes[8 * j] = gpu::metal::Access::R; sizes[8 * j] = row_b;
        modes[8 * j + 1] = gpu::metal::Access::RW; sizes[8 * j + 1] = st_b;
        modes[8 * j + 2] = gpu::metal::Access::R; sizes[8 * j + 2] = w_b;
        modes[8 * j + 3] = gpu::metal::Access::R; sizes[8 * j + 3] = jobs[j]->dyn ? dyn_b : 0ULL;
        modes[8 * j + 4] = gpu::metal::Access::W; sizes[8 * j + 4] = row_b;
        modes[8 * j + 5] = gpu::metal::Access::W; sizes[8 * j + 5] = 0ULL;
        modes[8 * j + 6] = jobs[j]->acc ? gpu::metal::Access::RW : gpu::metal::Access::R; sizes[8 * j + 6] = row_b;
        modes[8 * j + 7] = jobs[j]->keep ? gpu::metal::Access::RW : gpu::metal::Access::R; sizes[8 * j + 7] = row_b;
    }
    run("ink_conv_few", g, stream, {blocks((size_t) channels, 32), b.x ? 2u : 1u, 1}, 32, 0,
        {g.p, size_t(8 * nj), true, nullptr, modes, sizes});
}

void ink_conv(const float* x, float* state, const float* w, const float* dyn, float* out, int channels, int heads,
              int taps, int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_conv: 2 to 8 taps");
    if (rows <= 0) return;
    if (rows <= kConvFew) {
        InkConv j;
        j.x = x, j.state = state, j.w = w, j.dyn = dyn, j.out = out, j.snap = snap_bits ? snap : nullptr;
        ink_conv_few(j, InkConv{}, channels, heads, taps, rows, stream, snap_stride, snap_bits);
        return;
    }
    const size_t row_b = 4ULL * size_t(channels) * size_t(rows);
    const size_t st_b = 4ULL * size_t(channels) * size_t(taps);
    Args a;
    a.p[0] = x, a.p[1] = state, a.p[2] = w, a.p[3] = dyn, a.p[4] = out;
    a.n[0] = channels, a.n[1] = heads, a.n[2] = taps, a.n[3] = rows;
    a.f[0] = conv_norm(dyn, taps);
    const gpu::metal::Access m_rows[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                        gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t s_rows[5] = {row_b, st_b, 4ULL * size_t(channels) * size_t(taps),
                              dyn ? 4ULL * size_t(rows) * size_t(heads) * size_t(taps) : 0ULL, row_b};
    run("ink_conv_rows", a, stream, {blocks((size_t) rows * channels, 256), 1, 1}, 256, 0,
        {a.p, 5, true, nullptr, m_rows, s_rows});
    Args t;
    t.p[0] = x, t.p[1] = state, t.p[2] = snap_bits ? snap : nullptr;
    t.n[0] = channels, t.n[1] = taps, t.n[2] = rows, t.n[3] = (int) snap_bits;
    t.stride = snap_stride;
    const gpu::metal::Access m_tail[3] = {gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W};
    const size_t s_tail[3] = {row_b, st_b, 0ULL};
    run("ink_conv_tail", t, stream, {blocks((size_t) channels, 256), 1, 1}, 256, 0,
        {t.p, 3, true, nullptr, m_tail, s_tail});
}

void ink_conv_add(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode,
                  int channels, int taps, void* stream) {
    InkConv j;
    j.x = x, j.state = state, j.w = w, j.out = out, j.acc = acc, j.keep = keep, j.a = a, j.mode = mode;
    ink_conv_few(j, InkConv{}, channels, 1, taps, 1, stream, 0, 0);
}

void ink_moe_conv_add(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      float* state, const float* cw, float* out, float* acc, float a, int channels, int taps,
                      void* stream) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_moe_conv_add: 2 to 8 taps");
    Args g;
    const void* p[9] = {x, w, scale, ids, fo, state, cw, out, acc};
    std::copy(p, p + 9, g.p);
    g.n[0] = n_used, g.n[1] = channels, g.n[2] = taps;
    g.f[0] = a, g.f[1] = conv_norm(nullptr, taps);
    const gpu::metal::Access m[9] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                   gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::RW,
                                   gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::RW};
    const size_t ch_b = 4ULL * size_t(channels);
    const size_t sz[9] = {ch_b * size_t(n_used), 0ULL, 0ULL, 4ULL * size_t(n_used), ch_b,
                          ch_b * size_t(taps), ch_b * size_t(taps), ch_b, ch_b};
    run("ink_moe_conv_add", g, stream, {blocks((size_t) channels, 32), 1, 1}, 32, 0, {g.p, 9, true, nullptr, m, sz});
}

void ink_moe_conv_add_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                           float* state, const float* cw, float* out, float* acc, float a, int channels, int taps,
                           int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) {
    if (taps < 2 || taps > 8 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_moe_conv_add_rows: 2 to 8 taps, 1 to 8 rows");
    Args g;
    const void* p[10] = {x, w, scale, ids, fo, state, cw, out, acc, snap_bits ? snap : nullptr};
    std::copy(p, p + 10, g.p);
    g.n[0] = n_used, g.n[1] = channels, g.n[2] = taps, g.n[3] = rows, g.n[4] = (int) snap_bits;
    g.stride = snap_stride;
    g.f[0] = a, g.f[1] = conv_norm(nullptr, taps);
    const gpu::metal::Access m[10] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                    gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::RW,
                                    gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::RW,
                                    gpu::metal::Access::W};
    const size_t row_b = 4ULL * size_t(channels) * size_t(rows);
    const size_t sz[10] = {row_b * size_t(n_used), 0ULL, 0ULL, 4ULL * size_t(n_used) * size_t(rows), row_b,
                           4ULL * size_t(channels) * size_t(taps), 4ULL * size_t(channels) * size_t(taps), row_b, row_b, 0ULL};
    run("ink_moe_conv_add_rows", g, stream, {blocks((size_t) channels, 32), 1, 1}, 32, 0, {g.p, 10, true, nullptr, m, sz});
}

void ink_moe_sum_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      int channels, int rows, void* stream) {
    if (rows < 1 || rows > kConvFew || channels <= 0) return;
    Args g;
    const void* p[5] = {x, w, scale, ids, fo};
    std::copy(p, p + 5, g.p);
    g.n[0] = n_used, g.n[1] = channels, g.n[2] = rows;
    const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                   gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t row_b = 4ULL * size_t(channels) * size_t(rows);
    const size_t sz[5] = {row_b * size_t(n_used), 0ULL, 0ULL, 4ULL * size_t(n_used) * size_t(rows), row_b};
    run("ink_moe_sum_rows", g, stream, {blocks((size_t) rows * channels, 64), 1, 1}, 64, 0, {g.p, 5, true, nullptr, m, sz});
}

void ink_conv_mix(const float* x, float* state, const float* w, float* ao, float* acc, float* keep, float a, int mode,
                  int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd,
                  const float* norm_w, float* norm_out, float eps, void* stream, void* q8) {
    if (taps < 2 || taps > 8 || states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > 4 ||
        n_embd > 4 * 1024)
        throw std::invalid_argument("ink_conv_mix: invalid shape");
    if (states.p[states.n - 1] != acc || (mode == 1 && (states.n < 2 || states.p[states.n - 2] != keep)))
        throw std::invalid_argument("ink_conv_mix: states mismatch");
    Args g;
    for (int s = 0; s < states.n; ++s) g.p[s] = states.p[s];
    g.p[6] = query;
    for (int j = 0; j < n_query; ++j) g.p[7 + j] = out[j];
    g.p[11] = norm_w;
    g.p[12] = norm_out;
    g.p[13] = q8;
    g.p[14] = x;
    g.p[15] = state;
    g.p[16] = w;
    g.p[17] = ao;
    g.p[18] = acc;
    g.p[19] = keep;
    g.n[0] = states.n;
    g.n[1] = n_query;
    g.n[2] = n_embd;
    g.n[3] = taps;
    g.n[4] = mode;
    g.f[0] = eps;
    g.f[1] = a;
    g.f[2] = conv_norm(nullptr, taps);
    const char* k = n_embd <= 3072 ? (n_query == 1 ? "ink_conv_mix_3_1" : "ink_conv_mix_3_4") : "ink_conv_mix_4_4";
    const size_t vec_b = 4ULL * size_t(n_embd);
    const void* refs[20];
    gpu::metal::Access modes[20];
    size_t sizes[20];
    size_t nr = 0;
    for (int s = 0; s < states.n; ++s) { refs[nr] = states.p[s]; modes[nr] = gpu::metal::Access::R; sizes[nr] = vec_b; ++nr; }
    refs[nr] = query; modes[nr] = gpu::metal::Access::R; sizes[nr] = 4ULL * size_t(n_embd) * size_t(n_query); ++nr;
    for (int j = 0; j < n_query; ++j) { refs[nr] = out[j]; modes[nr] = gpu::metal::Access::W; sizes[nr] = vec_b; ++nr; }
    if (norm_w) { refs[nr] = norm_w; modes[nr] = gpu::metal::Access::R; sizes[nr] = vec_b; ++nr; }
    if (norm_out) { refs[nr] = norm_out; modes[nr] = gpu::metal::Access::W; sizes[nr] = vec_b; ++nr; }
    if (q8) { refs[nr] = q8; modes[nr] = gpu::metal::Access::W; sizes[nr] = kernels::native_q8_1_bytes(n_embd, 1); ++nr; }
    refs[nr] = x; modes[nr] = gpu::metal::Access::R; sizes[nr] = vec_b; ++nr;
    refs[nr] = state; modes[nr] = gpu::metal::Access::RW; sizes[nr] = vec_b * size_t(taps); ++nr;
    refs[nr] = w; modes[nr] = gpu::metal::Access::R; sizes[nr] = vec_b * size_t(taps); ++nr;
    refs[nr] = ao; modes[nr] = gpu::metal::Access::W; sizes[nr] = vec_b; ++nr;
    refs[nr] = acc; modes[nr] = gpu::metal::Access::RW; sizes[nr] = vec_b; ++nr;
    if (keep) { refs[nr] = keep; modes[nr] = mode == 1 ? gpu::metal::Access::RW : gpu::metal::Access::R; sizes[nr] = vec_b; ++nr; }
    run(k, g, stream, {1, 1, 1}, mix_threads(k, n_embd), 0, {refs, nr, true, nullptr, modes, sizes});
}

void ink_conv_mix_rows(const float* x, const float* state, const float* w, float* ao, float* acc, float* keep, float a,
                       int mode, int taps, const InkStates& states, const float* query, int n_query, float* const* out,
                       int n_embd, int rows, const float* norm_w, float* norm_out, float eps, void* stream, void* q8) {
    if (taps < 2 || taps > 8 || rows < 1 || rows > kConvFew || states.n < 1 || states.n > InkStates::kMax ||
        n_query < 1 || n_query > 4 || n_embd > 4 * 1024)
        throw std::invalid_argument("ink_conv_mix_rows: invalid shape");
    if (states.p[states.n - 1] != acc || (mode == 1 && (states.n < 2 || states.p[states.n - 2] != keep)))
        throw std::invalid_argument("ink_conv_mix_rows: states mismatch");
    Args g;
    for (int s = 0; s < states.n; ++s) g.p[s] = states.p[s];
    g.p[6] = query;
    for (int j = 0; j < n_query; ++j) g.p[7 + j] = out[j];
    g.p[11] = norm_w;
    g.p[12] = norm_out;
    g.p[13] = q8;
    g.p[14] = x;
    g.p[15] = state;
    g.p[16] = w;
    g.p[17] = ao;
    g.p[18] = acc;
    g.p[19] = keep;
    g.n[0] = states.n;
    g.n[1] = n_query;
    g.n[2] = n_embd;
    g.n[3] = taps;
    g.n[4] = mode;
    g.f[0] = eps;
    g.f[1] = a;
    g.f[2] = conv_norm(nullptr, taps);
    const char* k = n_embd <= 3072 ? (n_query == 1 ? "ink_conv_mix_rows_3_1" : "ink_conv_mix_rows_3_4")
                                   : "ink_conv_mix_rows_4_4";
    const size_t vec_b = 4ULL * size_t(n_embd) * size_t(rows);
    const void* refs[20];
    gpu::metal::Access modes[20];
    size_t sizes[20];
    size_t nr = 0;
    for (int s = 0; s < states.n; ++s) { refs[nr] = states.p[s]; modes[nr] = gpu::metal::Access::R; sizes[nr] = vec_b; ++nr; }
    refs[nr] = query; modes[nr] = gpu::metal::Access::R; sizes[nr] = 4ULL * size_t(n_embd) * size_t(n_query); ++nr;
    for (int j = 0; j < n_query; ++j) { refs[nr] = out[j]; modes[nr] = gpu::metal::Access::W; sizes[nr] = vec_b; ++nr; }
    if (norm_w) { refs[nr] = norm_w; modes[nr] = gpu::metal::Access::R; sizes[nr] = 4ULL * size_t(n_embd); ++nr; }
    if (norm_out) { refs[nr] = norm_out; modes[nr] = gpu::metal::Access::W; sizes[nr] = vec_b; ++nr; }
    if (q8) { refs[nr] = q8; modes[nr] = gpu::metal::Access::W; sizes[nr] = kernels::native_q8_1_bytes(n_embd, rows); ++nr; }
    refs[nr] = x; modes[nr] = gpu::metal::Access::R; sizes[nr] = vec_b; ++nr;
    refs[nr] = state; modes[nr] = gpu::metal::Access::R; sizes[nr] = 4ULL * size_t(n_embd) * size_t(taps); ++nr;
    refs[nr] = w; modes[nr] = gpu::metal::Access::R; sizes[nr] = 4ULL * size_t(n_embd) * size_t(taps); ++nr;
    refs[nr] = ao; modes[nr] = gpu::metal::Access::W; sizes[nr] = vec_b; ++nr;
    refs[nr] = acc; modes[nr] = gpu::metal::Access::RW; sizes[nr] = vec_b; ++nr;
    if (keep) { refs[nr] = keep; modes[nr] = mode == 1 ? gpu::metal::Access::RW : gpu::metal::Access::R; sizes[nr] = vec_b; ++nr; }
    run(k, g, stream, {uint32_t(rows), 1, 1}, mix_threads(k, n_embd), 0, {refs, nr, true, nullptr, modes, sizes});
}

void ink_conv_state_update(const float* x, float* state, int channels, int taps, int rows, float* snap,
                           size_t snap_stride, unsigned snap_bits, void* stream) {
    Args t;
    t.p[0] = x, t.p[1] = state, t.p[2] = snap_bits ? snap : nullptr;
    t.n[0] = channels, t.n[1] = taps, t.n[2] = rows, t.n[3] = (int) snap_bits;
    t.stride = snap_stride;
    const gpu::metal::Access m[3] = {gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W};
    const size_t sz[3] = {4ULL * size_t(channels) * size_t(rows), 4ULL * size_t(channels) * size_t(taps), 0ULL};
    run("ink_conv_tail", t, stream, {blocks((size_t) channels, 32), 1, 1}, 32, 0, {t.p, 3, true, nullptr, m, sz});
}

void ink_conv_state_update2(const float* x0, float* state0, float* snap0, int rows0, const float* x1, float* state1,
                            float* snap1, int rows1, int channels, int taps, size_t snap_stride, unsigned snap_bits,
                            void* stream) {
    Args t;
    t.p[0] = x0, t.p[1] = state0, t.p[2] = snap_bits ? snap0 : nullptr;
    t.p[3] = x1, t.p[4] = state1, t.p[5] = snap_bits ? snap1 : nullptr;
    t.n[0] = channels, t.n[1] = taps, t.n[2] = rows0, t.n[3] = (int) snap_bits, t.n[4] = rows1;
    t.stride = snap_stride;
    const gpu::metal::Access m[6] = {gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W,
                                   gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W};
    const size_t sz[6] = {4ULL * size_t(channels) * size_t(rows0), 4ULL * size_t(channels) * size_t(taps), 0ULL,
                          4ULL * size_t(channels) * size_t(rows1), 4ULL * size_t(channels) * size_t(taps), 0ULL};
    run("ink_conv_tail", t, stream, {blocks((size_t) channels, 32), 2, 1}, 32, 0, {t.p, 6, true, nullptr, m, sz});
}

void ink_moe_conv_mix(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      float* state, const float* cw, float* fc, float* acc, float a, int taps, const InkStates& states,
                      const float* query, int n_query, float* const* out, int n_embd, const float* norm_w,
                      float* norm_out, float eps, void* stream, void* q8) {
    if (taps < 2 || taps > 8 || states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > 4 ||
        n_embd > 4 * 1024)
        throw std::invalid_argument("ink_moe_conv_mix: invalid shape");
    if (states.p[states.n - 1] != acc)
        throw std::invalid_argument("ink_moe_conv_mix: states mismatch");
    Args g;
    for (int s = 0; s < states.n; ++s) g.p[s] = states.p[s];
    g.p[6] = query;
    for (int j = 0; j < n_query; ++j) g.p[7 + j] = out[j];
    g.p[11] = norm_w;
    g.p[12] = norm_out;
    g.p[13] = q8;
    g.p[14] = x;
    g.p[15] = w;
    g.p[16] = scale;
    g.p[17] = ids;
    g.p[18] = fo;
    g.p[19] = state;
    g.p[20] = cw;
    g.p[21] = fc;
    g.p[22] = acc;
    g.n[0] = states.n;
    g.n[1] = n_query;
    g.n[2] = n_embd;
    g.n[3] = taps;
    g.n[4] = n_used;
    g.f[0] = eps;
    g.f[1] = a;
    g.f[2] = conv_norm(nullptr, taps);
    const char* k = n_embd <= 3072 ? (n_query == 1 ? "ink_moe_conv_mix_3_1" : "ink_moe_conv_mix_3_4")
                                   : "ink_moe_conv_mix_4_4";
    const size_t vec_b = 4ULL * size_t(n_embd);
    const void* refs[23];
    gpu::metal::Access modes[23];
    size_t sizes[23];
    size_t nr = 0;
    for (int s = 0; s < states.n; ++s) { refs[nr] = states.p[s]; modes[nr] = gpu::metal::Access::R; sizes[nr] = vec_b; ++nr; }
    refs[nr] = query; modes[nr] = gpu::metal::Access::R; sizes[nr] = 4ULL * size_t(n_embd) * size_t(n_query); ++nr;
    for (int j = 0; j < n_query; ++j) { refs[nr] = out[j]; modes[nr] = gpu::metal::Access::W; sizes[nr] = vec_b; ++nr; }
    if (norm_w) { refs[nr] = norm_w; modes[nr] = gpu::metal::Access::R; sizes[nr] = vec_b; ++nr; }
    if (norm_out) { refs[nr] = norm_out; modes[nr] = gpu::metal::Access::W; sizes[nr] = vec_b; ++nr; }
    if (q8) { refs[nr] = q8; modes[nr] = gpu::metal::Access::W; sizes[nr] = kernels::native_q8_1_bytes(n_embd, 1); ++nr; }
    refs[nr] = x; modes[nr] = gpu::metal::Access::R; sizes[nr] = vec_b * size_t(n_used); ++nr;
    refs[nr] = w; modes[nr] = gpu::metal::Access::R; sizes[nr] = 0ULL; ++nr;
    refs[nr] = scale; modes[nr] = gpu::metal::Access::R; sizes[nr] = 0ULL; ++nr;
    refs[nr] = ids; modes[nr] = gpu::metal::Access::R; sizes[nr] = 4ULL * size_t(n_used); ++nr;
    refs[nr] = fo; modes[nr] = gpu::metal::Access::W; sizes[nr] = vec_b; ++nr;
    refs[nr] = state; modes[nr] = gpu::metal::Access::RW; sizes[nr] = vec_b * size_t(taps); ++nr;
    refs[nr] = cw; modes[nr] = gpu::metal::Access::R; sizes[nr] = vec_b * size_t(taps); ++nr;
    refs[nr] = fc; modes[nr] = gpu::metal::Access::W; sizes[nr] = vec_b; ++nr;
    refs[nr] = acc; modes[nr] = gpu::metal::Access::RW; sizes[nr] = vec_b; ++nr;
    run(k, g, stream, {1, 1, 1}, mix_threads(k, n_embd), 0, {refs, nr, true, nullptr, modes, sizes});
}

// ---- the clips ----

void ink_clips(const InkClips& c, void* stream) {
    if (c.rows <= 0) return;
    Args a;
    int heads = 0;
    for (int j = 0; j < 4; ++j) {
        a.p[3 * j] = c.x[j];
        a.p[3 * j + 1] = c.scale[j];
        a.p[3 * j + 2] = c.cache[j];
        a.n[j] = c.dim[j];
        a.n[4 + j] = c.heads[j];
        a.n[8 + j] = c.rms[j];
        a.f[j] = c.thr[j];
        a.f[4 + j] = c.alpha[j];
        a.f[8 + j] = c.floor[j];
        heads += c.heads[j];
    }
    const int fmt = c.kvq4 ? 3 : c.kvq8 ? 2 : c.kv8 ? 1 : 0;
    a.p[12] = c.at;
    a.n[12] = c.rows;
    a.n[13] = c.ring;
    a.n[14] = fmt;
    a.f[12] = c.eps;
    a.pos = c.pos;
    const void* refs[13];
    gpu::metal::Access modes[13];
    size_t sizes[13];
    size_t nr = 0;
    for (int j = 0; j < 4; ++j) {
        if (!c.x[j]) continue;
        refs[nr] = c.x[j]; modes[nr] = gpu::metal::Access::RW;
        sizes[nr] = 4ULL * size_t(c.rows) * size_t(c.heads[j]) * size_t(c.dim[j]); ++nr;
        if (c.scale[j]) { refs[nr] = c.scale[j]; modes[nr] = gpu::metal::Access::R; sizes[nr] = 0ULL; ++nr; }
        if (c.cache[j]) { refs[nr] = c.cache[j]; modes[nr] = gpu::metal::Access::W; sizes[nr] = 0ULL; ++nr; }
    }
    if (c.at) { refs[nr] = c.at; modes[nr] = gpu::metal::Access::R; sizes[nr] = 16ULL * size_t(c.rows); ++nr; }
    const std::string k = "ink_clips_" + std::to_string(fmt);
    run(k.c_str(), a, stream, {uint32_t(c.rows * heads), 1, 1}, 128, 0, {refs, nr, true, nullptr, modes, sizes});
}

void ink_clip(float* x, const float* scale, float thr, int dim, int heads, int rows, int64_t pos, float alpha,
              float floor, void* stream, const long long* at) {
    InkClips c;
    c.x[0] = x, c.scale[0] = scale, c.thr[0] = thr, c.alpha[0] = alpha, c.floor[0] = floor, c.dim[0] = dim;
    c.heads[0] = heads;
    c.pos = pos, c.at = at, c.rows = rows;
    ink_clips(c, stream);
}

void ink_head_rms(float* x, int dim, int heads, int rows, float eps, void* stream) {
    InkClips c;
    c.x[0] = x, c.dim[0] = dim, c.heads[0] = heads, c.rms[0] = true, c.eps = eps, c.rows = rows;
    ink_clips(c, stream);
}

void ink_qkv(const InkQkv& q, void* stream) {
    if (q.dim > 128 || q.n_rel > 128 || q.taps < 2 || q.taps > 8 || q.n_kv < 1)
        throw std::invalid_argument("ink_qkv: heads of up to 128 values, 2 to 8 taps");
    Args a;
    const void* p[17] = {q.q,     q.q_scale, q.r,  q.r_scale, q.kraw, q.vraw, q.kstate, q.vstate, q.kw,
                         q.vw,    q.kdyn,    q.vdyn, q.k,     q.v,    q.keys, q.vals,   q.at};
    std::copy(p, p + 17, a.p);
    const int fmt = q.kvq4 ? 3 : q.kvq8 ? 2 : q.kv8 ? 1 : 0;
    a.n[0] = q.n_head, a.n[1] = q.n_kv, a.n[2] = q.dim, a.n[3] = q.n_rel, a.n[4] = q.taps, a.n[5] = q.ring;
    a.n[8] = fmt;
    a.f[0] = q.qk_thr, a.f[1] = q.rel_thr, a.f[2] = q.alpha, a.f[3] = q.floor, a.f[4] = q.eps;
    a.f[5] = conv_norm(q.kdyn, q.taps), a.f[6] = conv_norm(q.vdyn, q.taps);
    a.pos = q.pos;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t elems = uint64_t(q.n_head) * q.dim + uint64_t(q.n_kv) * q.dim * 2ULL;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, 8ULL * elems, 4ULL * elems});
    }
    const size_t kv_b = 4ULL * size_t(q.n_kv) * size_t(q.dim);
    const size_t st_b = kv_b * size_t(q.taps);
    const gpu::metal::Access modes[17] = {
        gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::R,
        gpu::metal::Access::R,  gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::RW,
        gpu::metal::Access::R,  gpu::metal::Access::R, gpu::metal::Access::R,  gpu::metal::Access::R,
        gpu::metal::Access::W,  gpu::metal::Access::W, gpu::metal::Access::W,  gpu::metal::Access::W,
        gpu::metal::Access::R};
    const size_t sizes[17] = {
        4ULL * size_t(q.n_head) * size_t(q.dim), 0ULL, 4ULL * size_t(q.n_head) * size_t(q.n_rel), 0ULL,
        kv_b, kv_b, st_b, st_b, st_b, st_b, kv_b, kv_b, kv_b, kv_b, 0ULL, 0ULL, q.at ? 16ULL : 0ULL};
    const std::string k = "ink_qkv_" + std::to_string(fmt);
    run(k.c_str(), a, stream, {uint32_t(2 * q.n_head + 2 * q.n_kv), 1, 1}, 128, 0, {a.p, 17, true, nullptr, modes, sizes});
}

void ink_qkv_win(const InkQkv& q, int rows, float* ksnap, float* vsnap, size_t snap_stride, unsigned snap_bits,
                 void* stream) {
    if (rows < 1 || rows > kConvFew || q.dim > 128 || q.n_rel > 128 || q.taps < 2 || q.taps > 8 || q.n_kv < 1)
        throw std::invalid_argument("ink_qkv_win: 1 to 8 rows, heads of up to 128 values, 2 to 8 taps");
    Args a;
    const void* p[19] = {q.q,     q.q_scale, q.r,  q.r_scale, q.kraw, q.vraw, q.kstate, q.vstate, q.kw,
                         q.vw,    q.kdyn,    q.vdyn, q.k,     q.v,    q.keys, q.vals,   q.at,
                         snap_bits ? ksnap : nullptr, snap_bits ? vsnap : nullptr};
    std::copy(p, p + 19, a.p);
    const int fmt = q.kvq4 ? 3 : q.kvq8 ? 2 : q.kv8 ? 1 : 0;
    a.n[0] = q.n_head, a.n[1] = q.n_kv, a.n[2] = q.dim, a.n[3] = q.n_rel, a.n[4] = q.taps, a.n[5] = q.ring;
    a.n[6] = rows, a.n[7] = (int) snap_bits, a.n[8] = fmt;
    a.f[0] = q.qk_thr, a.f[1] = q.rel_thr, a.f[2] = q.alpha, a.f[3] = q.floor, a.f[4] = q.eps;
    a.f[5] = conv_norm(q.kdyn, q.taps), a.f[6] = conv_norm(q.vdyn, q.taps);
    a.pos = q.pos;
    a.stride = snap_stride;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t elems = uint64_t(rows) * (uint64_t(q.n_head) * q.dim + uint64_t(q.n_kv) * q.dim * 2ULL);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, 8ULL * elems, 4ULL * elems});
    }
    const size_t kv_b = 4ULL * size_t(rows) * size_t(q.n_kv) * size_t(q.dim);
    const size_t st_b = 4ULL * size_t(q.n_kv) * size_t(q.dim) * size_t(q.taps);
    const gpu::metal::Access modes[19] = {
        gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::R,
        gpu::metal::Access::R,  gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::RW,
        gpu::metal::Access::R,  gpu::metal::Access::R, gpu::metal::Access::R,  gpu::metal::Access::R,
        gpu::metal::Access::W,  gpu::metal::Access::W, gpu::metal::Access::W,  gpu::metal::Access::W,
        gpu::metal::Access::R,  gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[19] = {
        4ULL * size_t(rows) * size_t(q.n_head) * size_t(q.dim), 0ULL,
        4ULL * size_t(rows) * size_t(q.n_head) * size_t(q.n_rel), 0ULL,
        kv_b, kv_b, st_b, st_b, st_b, st_b, kv_b, kv_b, kv_b, kv_b, 0ULL, 0ULL,
        q.at ? 16ULL * size_t(rows) : 0ULL, 0ULL, 0ULL};
    const std::string k = "ink_qkv_win_" + std::to_string(fmt);
    run(k.c_str(), a, stream, {uint32_t(2 * rows * q.n_head + 2 * q.n_kv), 1, 1}, 128, 0,
        {a.p, 19, true, nullptr, modes, sizes});
}

// ---- elementwise ----

void ink_mul_sigmoid(float* x, const float* gate, size_t n, void* stream) {
    Args a;
    a.p[0] = x, a.p[1] = gate;
    const gpu::metal::Access modes[2] = {gpu::metal::Access::RW, gpu::metal::Access::R};
    const size_t sizes[2] = {4ULL * n, 4ULL * n};
    elem(a, 0, n, stream, {a.p, 2, true, nullptr, modes, sizes});
}

void ink_store_ring(const float* x, uint16_t* cache, int n, int64_t pos, int rows, int ring, void* stream) {
    if (rows <= 0) return;
    Args a;
    a.p[0] = x, a.p[1] = cache;
    a.n[1] = n, a.n[2] = ring;
    a.pos = pos;
    const size_t cnt = size_t(rows) * size_t(n);
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {4ULL * cnt, 0ULL};
    elem(a, 1, cnt, stream, {a.p, 2, true, nullptr, modes, sizes});
}

void ink_softcap(float* logits, int n_keep, int n_all, int rows, float cap, void* stream) {
    if (rows <= 0) return;
    Args a;
    a.p[0] = logits;
    a.n[1] = n_keep, a.n[2] = n_all;
    a.f[0] = cap;
    const size_t cnt = size_t(rows) * size_t(n_all);
    const gpu::metal::Access modes[1] = {gpu::metal::Access::RW};
    const size_t sizes[1] = {4ULL * cnt};
    elem(a, 2, cnt, stream, {a.p, 1, true, nullptr, modes, sizes});
}

void ink_loopcd_extrap(float* dst, const float* ref, float omega, size_t n, void* stream) {
    if (n == 0 || omega == 0.0f) return;
    Args a;
    a.p[0] = dst, a.p[1] = ref;
    a.f[0] = omega;
    const gpu::metal::Access modes[2] = {gpu::metal::Access::RW, gpu::metal::Access::R};
    const size_t sizes[2] = {4ULL * n, 4ULL * n};
    elem(a, 3, n, stream, {a.p, 2, true, nullptr, modes, sizes});
}

namespace {
const void* map_gpu_ptr(const void* p) {
    if (!p) return nullptr;
    void* mapped = nullptr;
    const auto rc = gpu::host_device_pointer_raw(&mapped, const_cast<void*>(p));
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return mapped;
}
}  // namespace

void ink_defer_add(const float* def, float* dst, const float* prev_w, float* prev_state, float* prev_snap,
                   size_t snap_stride, unsigned snap_bits, int channels, int taps, int rows, void* stream) {
    if (rows < 1 || rows > kConvFew || taps < 2 || taps > 8)
        throw std::invalid_argument("ink_defer_add: 2 to 8 taps, 1 to 8 rows");
    Args a;
    a.p[0] = map_gpu_ptr(def);
    a.p[1] = map_gpu_ptr(dst);
    a.p[2] = map_gpu_ptr(prev_w);
    a.p[3] = map_gpu_ptr(prev_state);
    a.p[4] = snap_bits ? map_gpu_ptr(prev_snap) : nullptr;
    a.n[0] = channels;
    a.n[1] = taps;
    a.n[2] = rows;
    a.n[3] = (int) snap_bits;
    a.stride = snap_stride;
    a.f[0] = 1.0f / std::sqrt((float) (taps + 1));
    const size_t row_b = 4ULL * size_t(channels) * size_t(rows);
    const size_t st_b = 4ULL * size_t(channels) * size_t(taps);
    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::R,
                                       gpu::metal::Access::RW, gpu::metal::Access::W};
    const size_t sizes[5] = {row_b, row_b, st_b, st_b, 0ULL};
    run("ink_defer_add", a, stream, {blocks((size_t) channels, 256), 1, 1}, 256, 0,
        {a.p, 5, true, nullptr, modes, sizes});
}

void ink_defer_add_rows(const float* def, float* dst, const float* prev_w, const InkStateRows& prev_state,
                        int channels, int taps, int rows, void* stream) {
    if (rows < 1 || rows > kInkRows || taps < 2 || taps > 8)
        throw std::invalid_argument("ink_defer_add_rows: 2 to 8 taps, 1 to kInkRows rows");
    Args a;
    a.p[0] = map_gpu_ptr(def);
    a.p[1] = map_gpu_ptr(dst);
    a.p[2] = map_gpu_ptr(prev_w);
    for (int t = 0; t < rows; ++t) a.p[3 + t] = map_gpu_ptr(prev_state.p[t]);
    a.n[0] = channels;
    a.n[1] = taps;
    a.n[2] = rows;
    a.f[0] = 1.0f / std::sqrt((float) (taps + 1));
    gpu::metal::Access modes[3 + kInkRows];
    size_t sizes[3 + kInkRows];
    const size_t row_b = 4ULL * size_t(channels) * size_t(rows);
    const size_t st_b = 4ULL * size_t(channels) * size_t(taps);
    modes[0] = gpu::metal::Access::R; sizes[0] = row_b;
    modes[1] = gpu::metal::Access::RW; sizes[1] = row_b;
    modes[2] = gpu::metal::Access::R; sizes[2] = st_b;
    for (int t = 0; t < rows; ++t) { modes[3 + t] = gpu::metal::Access::RW; sizes[3 + t] = st_b; }
    run("ink_defer_add_rows", a, stream, {blocks((size_t) channels, 256), uint32_t(rows), 1}, 256, 0,
        {a.p, size_t(3 + rows), true, nullptr, modes, sizes});
}

// ---- the attention ----

// online softmax: no scores are written out
size_t ink_attend_floats(int, int, int, int64_t) { return 1; }

void ink_attend(const InkAttn& c, void* stream) {
    if (c.rows <= 0) return;
    if (c.n_kv < 1 || c.n_head % c.n_kv != 0 || (c.dim != 64 && c.dim != 128) || c.n_rel < 1 || c.n_rel > 32)
        throw std::invalid_argument("ink_attend: heads of 64 or 128 values, up to 32 relative values");
    if (c.at && c.room < 1) throw std::invalid_argument("ink_attend: positions on the card need the rows to size for");
    const int fmt = c.kvq4 ? 3 : c.kvq8 ? 2 : c.kv8 ? 1 : 0;
    Args a;
    const void* p[9] = {c.q, c.r, c.sink, c.keys, c.vals, c.rel_bias, c.gate, c.out, c.at};
    std::copy(p, p + 9, a.p);
    if (c.q8 && c.rows > kConvFew) throw std::invalid_argument("ink_attend: quantized output supports up to 8 rows");
    a.p[10] = c.q8;
    a.n[0] = c.rows, a.n[1] = c.n_head, a.n[2] = c.n_kv, a.n[3] = c.dim, a.n[4] = c.n_rel, a.n[5] = c.extent;
    a.n[6] = c.window, a.n[7] = c.ring, a.n[10] = fmt;
    a.f[0] = c.scale;
    a.pos = c.pos;
    int64_t keys = c.at ? std::max<int64_t>(c.room / 2, c.rows) : c.pos + c.rows;
    if (c.window > 0) keys = std::min<int64_t>(keys, c.window);
    static void* scratch = nullptr;
    static bool tried = false;
    constexpr size_t kRunFloats = size_t(4) << 20;
    const size_t per_run = (size_t) c.rows * c.n_head * (c.dim + 2);
    static const int64_t run_keys = [] {
        const char* v = std::getenv("STRATA_INK_RUN_KEYS");
        return v ? (int64_t) std::atoll(v) : (int64_t) 128;
    }();
    int splits = 1;
    if (c.rows < 32 && (run_keys > 0 ? keys > run_keys : keys > 2048)) {
        if (!tried) {
            tried = true;
            if (gpu::malloc_device_raw(&scratch, kRunFloats * 4) != gpu::kSuccess) scratch = nullptr;
        }
        const int64_t per = run_keys > 0 ? run_keys : 1024;
        if (scratch) splits = (int) std::min<size_t>({(size_t) ((keys + per - 1) / per), 32, kRunFloats / per_run});
    }
    a.n[8] = splits;
    a.p[9] = splits > 1 ? scratch : nullptr;
    const int per = c.n_head / c.n_kv;
    static const int env_gqa = [] {
        const char* v = std::getenv("STRATA_INK_GQA");
        const int n = v ? std::atoi(v) : 0;
        return (n >= 1 && n <= 4) ? n : 0;
    }();
    const int g_max = env_gqa ? std::min(per, env_gqa)
                              : (c.rows == 1 && splits > 1 ? 1 : std::min(per, 4));
    const int nh_tile = std::min(per, g_max), n_gqa = (per + g_max - 1) / g_max;
    const std::string fsuf = "_" + std::to_string(fmt);
    const std::string gsuf = "_g_" + std::to_string(g_max) + fsuf;
    const int g_fused = env_gqa ? std::min(per, env_gqa) : (fmt == 0 ? 1 : std::min(per, 4));
    const int nh_fused = std::min(per, g_fused), n_gqa_fused = (per + g_fused - 1) / g_fused;
    const std::string k_fused = (fmt == 0 && g_fused == 1)
                                    ? std::string("ink_attn_128_fused_1h_0")
                                    : ("ink_attn_128_fused_g_" + std::to_string(g_fused) + fsuf);
    const std::string k_sgr = "ink_attn_128_sg_rows" + gsuf;
    const std::string k_sg8 = "ink_attn_128_sg8" + gsuf;
    const std::string k_attn = (c.dim == 128 ? "ink_attn_128" : "ink_attn_64") + gsuf;
    const int most = (int) std::min<size_t>(16, size_t(32768) / ((size_t) nh_tile * (c.dim + 2) * 4));
    const int groups = std::max(nh_tile, std::min<int>(most, (int) ((keys + splits * 16 - 1) / (splits * 16))));
    const int most_f = (int) std::min<size_t>(16, size_t(32768) / ((size_t) nh_fused * (c.dim + 2) * 4));
    const int groups_f = std::max(nh_fused, std::min<int>(most_f, (int) ((keys + splits * 16 - 1) / (splits * 16))));
    const bool prof = __builtin_expect(gpu::metal::prof_level() > 0, 0);
    const size_t kv_row_b = fmt == 0 ? 2ULL * size_t(c.n_kv) * c.dim
                          : fmt == 1 ? ink_kv8_row(c.n_kv, c.dim)
                          : fmt == 2 ? ink_kvq8_row(c.n_kv, c.dim)
                                     : ink_kvq4_row(c.n_kv, c.dim);
    auto push_attn = [&]() {
        if (!prof) return;
        const uint64_t b = 8ULL * uint64_t(c.rows) * c.n_head * c.dim + 2ULL * uint64_t(keys) * kv_row_b;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, b, 4ULL * uint64_t(c.rows) * c.n_head * uint64_t(keys) * c.dim});
    };
    const size_t fused_shared = ((size_t) (splits * groups_f + splits) * nh_fused * (c.dim + 2) * 4 + 15) / 16 * 16;
    const uint32_t fused_th = uint32_t(32 * splits * groups_f);
    const size_t q_b = 4ULL * size_t(c.rows) * size_t(c.n_head) * size_t(c.dim);
    const size_t r_b = 4ULL * size_t(c.rows) * size_t(c.n_head) * size_t(c.n_rel);
    const size_t at_b = c.at ? 16ULL * size_t(c.rows) : 0ULL;
    const size_t q8_b = c.q8 ? kernels::native_q8_1_bytes(c.n_head * c.dim, c.rows) : 0ULL;
    const gpu::metal::Access mfused[11] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sfused[11] = {q_b, r_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, q_b, at_b, 0ULL, q8_b};
    if (c.rows <= 8 && c.dim == 128 && splits > 1 && splits * groups_f <= 32 && fused_shared <= 32768 &&
        fused_th <= pipe_max_threads(k_fused.c_str())) {
        a.n[9] = groups_f;
        a.p[9] = nullptr;
        push_attn();
        run(k_fused.c_str(), a, stream, {uint32_t(c.n_kv * n_gqa_fused), uint32_t(c.rows), 1}, fused_th, fused_shared,
            {a.p, 11, true, nullptr, mfused, sfused});
        return;
    }
    const void* r_p1[10] = {c.q, c.r, c.sink, c.keys, c.vals, c.rel_bias, c.gate, nullptr, c.at, nullptr};
    gpu::metal::Access m_p1[10] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::W};
    size_t s_p1[10] = {q_b, r_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, at_b, 0ULL};
    const void* r_p2[3] = {nullptr, c.out, c.q8};
    const gpu::metal::Access m_p2[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    size_t s_p2[3] = {0ULL, q_b, q8_b};
    const bool sgr_1h = (fmt == 0 && !env_gqa && per * c.rows <= 32);
    const char* sgr_kernel = sgr_1h ? "ink_attn_128_sg_rows_1h_0" : k_sgr.c_str();
    const uint32_t sgr_th = uint32_t(32 * (sgr_1h ? per : 1) * c.rows), sgr_jth = uint32_t(32 * splits);
    const int sgr_groups = sgr_1h ? groups_f : groups;
    if (c.rows >= 2 && c.rows <= 8 && keys > 2048 && c.dim == 128 && splits > 1 && splits <= 32 &&
        sgr_th <= pipe_max_threads(sgr_kernel) &&
        sgr_jth <= pipe_max_threads("ink_attn_join_sg_rows")) {
        static void* sgr_scratch = nullptr;
        static bool sgr_tried = false;
        constexpr size_t kSgrBytes = size_t(64) << 20;
        constexpr size_t kSgStride = 132;
        const int n_chunks = sgr_groups;
        const size_t need = (size_t) c.rows * c.n_head * splits * n_chunks * kSgStride * sizeof(float);
        const size_t jshared = ((size_t) splits * kSgStride * 4 + 15) / 16 * 16;
        if (need <= kSgrBytes && jshared <= 32768) {
            if (!sgr_tried) {
                sgr_tried = true;
                if (gpu::malloc_device_raw(&sgr_scratch, kSgrBytes) != gpu::kSuccess) sgr_scratch = nullptr;
            }
            if (sgr_scratch) {
                a.n[9] = sgr_groups;
                a.p[9] = sgr_scratch;
                r_p1[9] = sgr_scratch; s_p1[9] = need;
                r_p2[0] = sgr_scratch; s_p2[0] = need;
                push_attn();
                run(sgr_kernel, a, stream, {uint32_t(sgr_1h ? c.n_kv : c.n_kv * n_gqa), uint32_t(splits), uint32_t(n_chunks)},
                    sgr_th, 0, {r_p1, 10, true, nullptr, m_p1, s_p1});
                run("ink_attn_join_sg_rows", a, stream, {uint32_t(c.n_head), uint32_t(c.rows), 1}, sgr_jth, jshared,
                    {r_p2, 3, true, nullptr, m_p2, s_p2});
                return;
            }
        }
    }
    const bool sg8_1h = (fmt == 0 && !env_gqa && per * 8 <= 32);
    const char* sg8_kernel = sg8_1h ? "ink_attn_128_sg8_1h_0" : k_sg8.c_str();
    const uint32_t sg8_th = uint32_t(32 * (sg8_1h ? per : 1) * 8);
    const int sg8_groups = (keys >= splits * 256) ? 16 : 8;
    const size_t sg_shared = ((size_t) (sg8_1h ? per : nh_tile) * 8 * 132 * 4 + 15) / 16 * 16;
    if (c.rows <= 8 && c.dim == 128 && splits > 1 && splits <= 32 && sg_shared <= 32768 &&
        sg8_th <= pipe_max_threads(sg8_kernel)) {
        static void* sg_scratch = nullptr;
        static bool sg_tried = false;
        constexpr size_t kSgBytes = size_t(16) << 20;
        constexpr size_t kSgStride = 132;
        const int n_chunks = sg8_groups >> 3;
        const size_t sg_need = (size_t) c.rows * c.n_head * splits * n_chunks * kSgStride * sizeof(float);
        if (sg_need <= kSgBytes) {
            if (!sg_tried) {
                sg_tried = true;
                if (gpu::malloc_device_raw(&sg_scratch, kSgBytes) != gpu::kSuccess) sg_scratch = nullptr;
            }
            if (sg_scratch) {
                a.n[9] = sg8_groups;
                a.p[9] = sg_scratch;
                r_p1[9] = sg_scratch; s_p1[9] = sg_need;
                r_p2[0] = sg_scratch; s_p2[0] = sg_need;
                push_attn();
                run(sg8_kernel, a, stream, {uint32_t(sg8_1h ? c.n_kv : c.n_kv * n_gqa), uint32_t(c.rows), uint32_t(splits * n_chunks)},
                    sg8_th, sg_shared, {r_p1, 10, true, nullptr, m_p1, s_p1});
                run("ink_attn_join_sg8", a, stream, {uint32_t(c.n_head), uint32_t(c.rows), 1}, 32, 0,
                    {r_p2, 3, true, nullptr, m_p2, s_p2});
                return;
            }
        }
    }
    const size_t shared = ((size_t) groups * nh_tile * (c.dim + 2) * 4 + 15) / 16 * 16;
    push_attn();
    if (splits > 1) {
        const size_t scr_b = 4ULL * size_t(splits) * per_run;
        r_p1[9] = scratch; s_p1[9] = scr_b;
        r_p2[0] = scratch; s_p2[0] = scr_b;
        run(k_attn.c_str(), a, stream, {uint32_t(c.n_kv * n_gqa), uint32_t(c.rows), uint32_t(splits)},
            uint32_t(32 * groups), shared, {r_p1, 10, true, nullptr, m_p1, s_p1});
        run("ink_attn_join", a, stream, {uint32_t(c.n_head), uint32_t(c.rows), 1}, 32, 0,
            {r_p2, 3, true, nullptr, m_p2, s_p2});
    } else {
        run(k_attn.c_str(), a, stream, {uint32_t(c.n_kv * n_gqa), uint32_t(c.rows), uint32_t(splits)},
            uint32_t(32 * groups), shared, {a.p, 11, true, nullptr, mfused, sfused});
    }
}

bool ink_attend_batch(const InkAttn& c, void* stream) {
    if (c.rows <= 0) return true;
    const std::string& flash = flash_source();
    static const bool ready = [] {
        std::string error;
        return gpu::metal::pipeline("poly_inkling_flash", flash_source().c_str(), "ink_flash_128_direct", error) != nullptr &&
               gpu::metal::pipeline("poly_inkling_flash", flash_source().c_str(), "ink_flash_128_direct_ring", error) != nullptr &&
               gpu::metal::pipeline("poly_inkling_flash", flash_source().c_str(), "ink_flash_128_g_3_0", error) != nullptr;
    }();
    if (!(ready && gpu::metal::optimize() && c.dim == 128 && c.n_rel == 16 && !c.at && !c.q8 && c.n_kv > 0 &&
          c.n_head % c.n_kv == 0)) {
        ink_attend(c, stream);
        return true;
    }
    const int fmt = c.kvq4 ? 3 : c.kvq8 ? 2 : c.kv8 ? 1 : 0;
    const int per = c.n_head / c.n_kv;
    const int g_tile = std::min(per, 4), n_gqa = (per + g_tile - 1) / g_tile;
    Args a;
    const void* p[8] = {c.q, c.r, c.sink, c.keys, c.vals, c.rel_bias, c.gate, c.out};
    std::copy(p, p + 8, a.p);
    a.n[0] = c.rows, a.n[1] = c.n_head, a.n[2] = c.n_kv, a.n[3] = c.dim, a.n[4] = c.n_rel, a.n[5] = c.extent;
    a.n[6] = c.window, a.n[7] = c.ring, a.n[10] = fmt;
    a.f[0] = c.scale;
    a.pos = c.pos;
    const int64_t first = c.window > 0 ? std::max<int64_t>(0, c.pos - c.window + 1) : 0;
    const int64_t keys = c.pos + c.rows - first;
    const bool prof = __builtin_expect(gpu::metal::prof_level() > 0, 0);
    if (prof) {
        const size_t kv_row_b = fmt == 0 ? 2ULL * size_t(c.n_kv) * c.dim
                              : fmt == 1 ? ink_kv8_row(c.n_kv, c.dim)
                              : fmt == 2 ? ink_kvq8_row(c.n_kv, c.dim)
                                         : ink_kvq4_row(c.n_kv, c.dim);
        const uint64_t b = 8ULL * uint64_t(c.rows) * c.n_head * c.dim + 2ULL * uint64_t(keys) * kv_row_b;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, b, 4ULL * uint64_t(c.rows) * c.n_head * uint64_t(keys) * c.dim});
    }
    const gpu::metal::Access mf[8] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t q_b = 4ULL * size_t(c.rows) * size_t(c.n_head) * size_t(c.dim);
    const size_t sf[8] = {q_b, 4ULL * size_t(c.rows) * size_t(c.n_head) * size_t(c.n_rel),
                          0ULL, 0ULL, 0ULL, 0ULL, 0ULL, q_b};
    if (fmt == 0) {
        metal_detail::dispatch("poly_inkling_flash", flash, c.ring ? "ink_flash_128_direct_ring" : "ink_flash_128_direct",
                               a, stream, {uint32_t(c.n_head), uint32_t((c.rows + 15) / 16), 1}, 64,
                               {a.p, 8, true, nullptr, mf, sf});
        return true;
    }
    const std::string kname = "ink_flash_128_g_" + std::to_string(g_tile) + "_" + std::to_string(fmt);
    metal_detail::dispatch("poly_inkling_flash", flash, kname.c_str(), a, stream,
                           {uint32_t(c.n_kv * n_gqa), uint32_t((c.rows + 15) / 16), 1}, uint32_t(g_tile * 32),
                           {a.p, 8, true, nullptr, mf, sf});
    return true;
}

bool ink_kv8_ok() { return true; }

void ink_warmup() {
    static const bool warmed = [] {
        std::string err;
        for (const char* fk : {"ink_flash_128_direct", "ink_flash_128_direct_ring", "ink_flash_128_g_3_2", "ink_flash_128_g_3_3"})
            gpu::metal::pipeline("poly_inkling_flash", flash_source().c_str(), fk, err);
        for (const char* k : {"ink_mix", "ink_norm_q8", "ink_ctrl_down_bf16", "ink_ctrl_down_f32",
                              "ink_control3_gate_bf16", "ink_control3_gate_f32", "ink_gemv_set", "ink_cat_norm",
                              "ink_gate", "ink_conv_few", "ink_conv_rows", "ink_conv_tail", "ink_moe_conv_add",
                              "ink_moe_conv_add_rows", "ink_moe_sum_rows", "ink_conv_mix_3_1", "ink_conv_mix_3_4",
                              "ink_moe_conv_mix_3_1", "ink_moe_conv_mix_3_4", "ink_conv_mix_rows_3_1",
                              "ink_conv_mix_rows_3_4", "ink_defer_add", "ink_defer_add_rows",
                              "ink_clips_0", "ink_qkv_0", "ink_qkv_win_0", "ink_elem", "ink_situ", "ink_situ_half",
                              "ink_attn_128_g_1_0", "ink_attn_128_g_3_0", "ink_attn_join",
                              "ink_attn_128_fused_1h_0", "ink_attn_128_fused_g_1_0", "ink_attn_128_fused_g_3_0",
                              "ink_attn_128_sg8_1h_0", "ink_attn_128_sg8_g_1_0", "ink_attn_128_sg8_g_3_0", "ink_attn_join_sg8",
                              "ink_attn_128_sg_rows_1h_0", "ink_attn_128_sg_rows_g_3_0", "ink_attn_join_sg_rows"})
            gpu::metal::pipeline("poly_inkling", source().c_str(), k, err);
        return true;
    }();
    (void) warmed;
}

// ---- the DSpark drafter (inkling.metal's ds_*) ----

namespace {
constexpr int kDsRows = 32, kDsSplits = 64, kDsPart = 130, kDsPickParts = 128;
void ds_cap(Args& a, int64_t cap, int at) {
    a.n[at] = int(uint32_t(cap));
    a.n[at + 1] = int(uint32_t(uint64_t(cap) >> 32));
}
void ds_elem(Args& a, int kind, size_t n, void* stream, gpu::metal::Resources res = {}) {
    if (!n) return;
    a.n[0] = kind;
    a.stride = n;
    run("ds_elem", a, stream, {blocks(n, 256), 1, 1}, 256, 0, res);
}
}  // namespace

void ds_mix(const DsMix& m, int n, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (n > 4096) throw std::invalid_argument("ds_mix: rows of up to 4,096 values");
    Args a;
    a.p[0] = m.tap, a.p[4] = m.alpha, a.p[9] = m.out, a.p[10] = m.ring, a.p[11] = m.pos.at;
    for (int j = 0; j < 4; ++j) a.p[5 + j] = m.norm[j];
    a.n[0] = n, a.n[1] = rows, a.n[2] = m.ring_rows;
    a.f[0] = eps;
    a.pos = m.pos.pos0;
    a.stride = m.tap_stride;
    const void* refs[9] = {m.tap, m.alpha, m.norm[0], m.norm[1], m.norm[2], m.norm[3], m.out, m.ring, m.pos.at};
    const gpu::metal::Access modes[9] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::R};
    const size_t n_b = 4ULL * size_t(n);
    const size_t sizes[9] = {0ULL, 0ULL, n_b, n_b, n_b, n_b, 4ULL * size_t(rows) * size_t(n) * 4ULL, 0ULL,
                             m.pos.at ? 16ULL * size_t(rows) : 0ULL};
    run("ds_mix", a, stream, {uint32_t(rows), 4, 1}, 256, 0, {refs, 9, true, nullptr, modes, sizes});
}

void ds_rope(float* x, int heads, int rows, const float* w, float eps, float theta, const DsPos& p, uint16_t* cache,
             int64_t cap, const float* v, uint16_t* vcache, void* stream, long long* tags) {
    if (rows <= 0) return;
    Args a;
    a.p[0] = x, a.p[1] = w, a.p[2] = cache, a.p[3] = v, a.p[4] = vcache, a.p[5] = tags, a.p[6] = p.at;
    a.n[0] = heads;
    ds_cap(a, cap, 1);
    a.f[0] = eps, a.f[1] = theta;
    a.pos = p.pos0;
    const gpu::metal::Access modes[7] = {
        gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R,
        gpu::metal::Access::W,  gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[7] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, p.at ? 16ULL * size_t(rows) : 0ULL};
    run("ds_rope", a, stream, {uint32_t(rows), uint32_t(heads), 1}, 128, 0, {a.p, 7, true, nullptr, modes, sizes});
}

size_t ds_attend_floats(int kv_heads) { return (size_t) kv_heads * kDsSplits * kDsRows * kDsPart; }

void ds_attend_q8(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, int64_t cap,
                  const DsPos& p, int window, int rows, int heads, int kv_heads, float scale, float* part, float* out,
                  void* stream, void* q8) {
    if (heads % kv_heads || rows * (heads / kv_heads) > kDsRows)
        throw std::logic_error("ds_attend: more query rows a kv head than it holds");
    Args a;
    a.p[0] = q, a.p[1] = keys, a.p[2] = vals, a.p[3] = tags, a.p[4] = part, a.p[5] = p.at, a.p[6] = out, a.p[7] = q8;
    a.n[0] = rows, a.n[1] = window, a.n[2] = heads, a.n[3] = kv_heads;
    ds_cap(a, cap, 4);
    a.f[0] = scale;
    a.pos = p.pos0;
    const uint32_t max_th = pipe_max_threads("ds_part") & ~31u;
    const uint32_t want_th = uint32_t(32 * std::max(1, std::min(rows * (heads / kv_heads), kDsRows)));
    const uint32_t pth = std::min<uint32_t>(want_th, max_th ? max_th : 256u);
    const size_t part_b = ds_attend_floats(kv_heads) * 4ULL;
    const size_t at_b = p.at ? 16ULL * size_t(rows) : 0ULL;
    const void* r1[6] = {q, keys, vals, tags, part, p.at};
    const gpu::metal::Access m1[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                      gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t s1[6] = {0ULL, 0ULL, 0ULL, 0ULL, part_b, at_b};
    run("ds_part", a, stream, {uint32_t(kv_heads), uint32_t(kDsSplits), 1}, pth, 0, {r1, 6, true, nullptr, m1, s1});
    const void* r2[4] = {q, part, out, q8};
    const gpu::metal::Access m2[4] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t s2[4] = {0ULL, part_b, 0ULL, 0ULL};
    run("ds_join", a, stream, {uint32_t(rows), uint32_t(heads), 1}, 128, 0, {r2, 4, true, nullptr, m2, s2});
}

void ds_attend(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, int64_t cap,
               const DsPos& p, int window, int rows, int heads, int kv_heads, float scale, float* part, float* out,
               void* stream) {
    ds_attend_q8(q, keys, vals, tags, cap, p, window, rows, heads, kv_heads, scale, part, out, stream, nullptr);
}

void ds_swiglu(float* g, const float* u, size_t n, void* stream) {
    Args a;
    a.p[0] = g, a.p[1] = u;
    const gpu::metal::Access m[2] = {gpu::metal::Access::RW, gpu::metal::Access::R};
    const size_t sz[2] = {4ULL * n, 4ULL * n};
    ds_elem(a, 0, n, stream, {a.p, 2, true, nullptr, m, sz});
}

void ds_block_in(float* x, const float* mask, int n, int rows, const DsPos& p, const long long* token, float* state,
                 int rank, int32_t* prev, const float* ring, int ring_rows, float* ctx, void* stream, bool multi_mask) {
    Args a;
    a.p[0] = x, a.p[1] = mask, a.p[2] = p.at, a.p[3] = token, a.p[4] = state, a.p[5] = prev, a.p[6] = ring, a.p[7] = ctx;
    a.n[1] = n, a.n[2] = rows, a.n[3] = rank, a.n[4] = ring_rows, a.n[5] = multi_mask ? 1 : 0;
    a.pos = p.pos0;
    const gpu::metal::Access m[8] = {
        gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R,  gpu::metal::Access::R,
        gpu::metal::Access::W,  gpu::metal::Access::W, gpu::metal::Access::R,  gpu::metal::Access::W};
    const size_t sz[8] = {4ULL * size_t(n) * size_t(rows), 0ULL, p.at ? 16ULL * size_t(rows) : 0ULL, 0ULL,
                          state ? 4ULL * size_t(rank) : 0ULL, prev ? 4ULL : 0ULL, 0ULL, 0ULL};
    ds_elem(a, 1, (size_t) n, stream, {a.p, 8, true, nullptr, m, sz});
}

void ds2_cat(const float* tap, size_t stride, int n, int rows, float* out, void* stream) {
    if (rows <= 0) return;
    Args a;
    a.p[0] = tap, a.p[1] = out;
    a.stride = stride;
    a.n[0] = n;
    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[2] = {0ULL, 4ULL * size_t(rows) * size_t(n) * 4ULL};
    run("ds2_cat", a, stream, {uint32_t(rows), 4, 1}, 256, 0, {a.p, 2, true, nullptr, m, sz});
}

void ds2_block_in(float* x, const float* mask, int n, int rows, void* stream) {
    if (rows <= 1 || n <= 0) return;
    Args a;
    a.p[0] = x, a.p[1] = mask;
    a.n[1] = n, a.n[2] = rows;
    const gpu::metal::Access m[2] = {gpu::metal::Access::RW, gpu::metal::Access::R};
    const size_t sz[2] = {4ULL * size_t(n) * size_t(rows), 4ULL * size_t(n) * size_t(rows)};
    ds_elem(a, 4, (size_t) n, stream, {a.p, 2, true, nullptr, m, sz});
}

void ds2_conv(const float* hidden, const float* dyn, int dyn_row, const float* base, int side, int taps, int group,
              int n, int rows, const float* acc, float* out, void* stream) {
    if (rows <= 0 || n <= 0) return;
    Args a;
    a.p[0] = hidden, a.p[1] = dyn, a.p[2] = base, a.p[3] = acc, a.p[4] = out;
    a.n[0] = dyn_row, a.n[1] = side, a.n[2] = taps, a.n[3] = group, a.n[4] = n;
    const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                     gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[5] = {0ULL, 0ULL, 0ULL, acc ? 4ULL * size_t(rows) * size_t(n) : 0ULL, 4ULL * size_t(rows) * size_t(n)};
    run("ds2_conv", a, stream, {blocks((size_t) n, 256), uint32_t(rows), 1}, 256, 0, {a.p, 5, true, nullptr, m, sz});
}

void ds2_topk(const float* logits, size_t stride, int n_valid, int rows, int32_t* idx, float* val, int32_t* pidx,
              float* pval, void* stream) {
    if (rows <= 0) return;
    Args p;
    p.p[0] = logits, p.p[1] = pidx, p.p[2] = pval;
    p.stride = stride;
    p.n[0] = n_valid;
    const gpu::metal::Access mp[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sp[3] = {4ULL * size_t(rows) * stride, 0ULL, 0ULL};
    run("ds2_topk_part", p, stream, {uint32_t(rows), uint32_t(kDs2TopKSplits), 1}, 128, 0,
        {p.p, 3, true, nullptr, mp, sp});
    Args m;
    m.p[0] = pidx, m.p[1] = pval, m.p[2] = idx, m.p[3] = val;
    const gpu::metal::Access mm[4] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    run("ds2_topk_merge", m, stream, {uint32_t(rows), 1, 1}, 256, 0, {m.p, 4, true, nullptr, mm});
}

void ds2_screen_topk(const float* approx, int64_t n_pad, int64_t n_tok, int rows, const void* hq, const void* head,
                     int32_t* idx, float* val, int32_t* pidx, float* pval, void* stream, uint32_t head_type,
                     const int32_t* shortlist) {
    if (rows < 1 || rows > 7) throw std::logic_error("ds2_screen_topk: 1 to 7 rows");
    if (head_type != 8u && head_type != 12u && head_type != 13u)
        throw std::invalid_argument("ds2_screen_topk: Q8_0, Q4_K or Q5_K");
    Args p;
    p.p[0] = approx, p.p[1] = pidx, p.p[2] = pval;
    p.stride = (size_t) n_pad;
    p.n[0] = (int) n_pad;
    const gpu::metal::Access mp[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sp[3] = {4ULL * size_t(rows) * size_t(n_pad), 0ULL, 0ULL};
    run("ds2_topk_part", p, stream, {uint32_t(rows), uint32_t(kDs2TopKSplits), 1}, 128, 0,
        {p.p, 3, true, nullptr, mp, sp});
    Args f;
    f.p[0] = pidx, f.p[1] = pval, f.p[2] = hq, f.p[3] = head, f.p[4] = idx, f.p[5] = val, f.p[6] = shortlist;
    f.n[0] = (int) ((n_tok + 31) / 32);
    f.n[1] = (int) n_tok;
    f.n[2] = (int) head_type;
    const gpu::metal::Access mf[7] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
    run("ds2_screen_final", f, stream, {uint32_t(rows), 1, 1}, 256, 0, {f.p, 7, true, nullptr, mf});
}

void ds2_select(const int32_t* idx, const float* val, const float* gate, int rank, const uint16_t* prev_cb,
                const uint16_t* succ_cb, int steps, const long long* anchor, float cap, int n_tok, Likeliest* out,
                void* stream) {
    if (rank > 512) throw std::logic_error("ds2_select: the selector's rank is more than it holds");
    if (steps <= 0) return;
    Args a;
    a.p[0] = idx, a.p[1] = val, a.p[2] = gate, a.p[3] = prev_cb, a.p[4] = succ_cb, a.p[5] = anchor, a.p[6] = out;
    a.n[0] = rank, a.n[1] = steps, a.n[2] = n_tok;
    a.f[0] = cap;
    const gpu::metal::Access m[7] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[7] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 8ULL * size_t(steps)};
    run("ds2_select", a, stream, {1, 1, 1}, 512, 0, {a.p, 7, true, nullptr, m, sz});
}

void ds_accept_embed(const Likeliest* picks, const int32_t* win_tok, int t, int64_t pos0, int max_rows,
                     long long* ds_at, const void* tok_embd, uint32_t tok_type, int n_embd, int n_vocab,
                     float* out_y, void* stream) {
    Args a;
    a.p[0] = picks, a.p[1] = win_tok, a.p[2] = ds_at, a.p[3] = tok_embd, a.p[4] = out_y;
    a.n[0] = t, a.n[1] = max_rows, a.n[2] = (int) tok_type, a.n[3] = n_embd, a.n[4] = n_vocab;
    a.pos = pos0;
    const gpu::metal::Access m[5] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[5] = {0ULL, 0ULL, 0ULL, 0ULL, 4ULL * size_t(n_embd)};
    run("ds_accept_embed", a, stream, {1, 1, 1}, 256, 0, {a.p, 5, true, nullptr, m, sz});
}

void ds_markov_in(const float* state, const uint16_t* w1, const int32_t* prev, float* in, int rank, void* stream) {
    Args a;
    a.p[0] = state, a.p[1] = w1, a.p[2] = prev, a.p[3] = in;
    a.n[1] = rank;
    const gpu::metal::Access m[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[4] = {4ULL * size_t(rank), 0ULL, 4ULL, 4ULL * size_t(rank)};
    ds_elem(a, 2, (size_t) rank, stream, {a.p, 4, true, nullptr, m, sz});
}

void ds_markov_step(const float* ctx_h, const float* ctx_f, const float* bias, const float* sp, float* state,
                    float* latent, int rank, void* stream) {
    Args a;
    a.p[0] = ctx_h, a.p[1] = ctx_f, a.p[2] = bias, a.p[3] = sp, a.p[4] = state, a.p[5] = latent;
    a.n[1] = rank;
    const size_t r_b = 4ULL * size_t(rank);
    const gpu::metal::Access m[6] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W};
    const size_t sz[6] = {r_b, r_b, r_b, r_b, r_b, r_b};
    ds_elem(a, 3, (size_t) rank, stream, {a.p, 6, true, nullptr, m, sz});
}

size_t ds_pick_floats() { return kDsPickParts * 3; }

void ds_pick(const float* base, const float* fy, const float* fb, int n_keep, float cap, float* scratch, Likeliest* out,
             int32_t* prev, void* stream) {
    Args a;
    a.p[0] = base, a.p[1] = fy, a.p[2] = fb, a.p[3] = scratch, a.p[4] = out, a.p[5] = prev;
    a.n[0] = n_keep, a.n[1] = kDsPickParts;
    a.f[0] = cap;
    const size_t scr_b = ds_pick_floats() * 4ULL;
    const void* r1[4] = {base, fy, fb, scratch};
    const gpu::metal::Access m1[4] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t s1[4] = {4ULL * size_t(n_keep), 4ULL * size_t(n_keep), 4ULL * size_t(n_keep), scr_b};
    run("ds_pick_part", a, stream, {uint32_t(kDsPickParts), 1, 1}, 256, 0, {r1, 4, true, nullptr, m1, s1});
    const void* r2[3] = {scratch, out, prev};
    const gpu::metal::Access m2[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::RW};
    const size_t s2[3] = {scr_b, 8ULL, prev ? 4ULL : 0ULL};
    run("ds_pick_join", a, stream, {1, 1, 1}, 32, 0, {r2, 3, true, nullptr, m2, s2});
}

void ds_fold_q8(const float* ft, int n_rows, int blocks_, int b, void* fold, void* stream) {
    Args a;
    a.p[0] = ft, a.p[1] = fold;
    a.n[0] = n_rows, a.n[1] = blocks_, a.n[2] = b;
    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[2] = {0ULL, kernels::native_q8_1_bytes(256, n_rows)};
    run("ds_fold_q8", a, stream, {blocks((size_t) n_rows, 256), 1, 1}, 256, 0, {a.p, 2, true, nullptr, m, sz});
}

namespace {
constexpr int kScrPer = 4;
constexpr int kScrBaseTiles = 4;
constexpr int kScrTilesPerBlock = 4;
int64_t scr_tiles(int64_t n) { return (n + 31) / 32; }
size_t scr_wq_bytes(int n_in, int64_t n_rows) { return (size_t) scr_tiles(n_rows) * (size_t) (n_in / 64) * 32 * 16; }
void* scr_scales_ptr(const void* copy, int n_in, int64_t n_rows) {
    return (void*) ((const char*) copy + scr_wq_bytes(n_in, n_rows));
}
}  // namespace

bool ds_screens(int n_embd, int rank) {
    return n_embd == 2304 && rank == 256;
}
size_t ds_screen_bytes(int n_in, int64_t n_rows) {
    return (size_t) scr_tiles(n_rows) * (size_t) (n_in / 64) * 32 * (16 + 4);
}
void ds_screen_pack(const void* w, int n_in, int64_t n_rows, void* copy, void* stream, uint32_t type,
                    const int32_t* shortlist) {
    if (n_in != 2304 && n_in != 256) throw std::invalid_argument("ds_screen_pack: width 2304 or 256");
    if (type != 8u && type != 12u && type != 13u) throw std::invalid_argument("ds_screen_pack: Q8_0, Q4_K or Q5_K");
    const int64_t tiles = scr_tiles(n_rows);
    Args a;
    a.p[0] = w;
    a.p[1] = copy;
    a.p[2] = scr_scales_ptr(copy, n_in, n_rows);
    a.p[3] = shortlist;
    a.n[0] = n_in;
    a.n[1] = (int) n_rows;
    a.n[2] = (int) tiles;
    a.n[3] = (int) type;
    const size_t total = (size_t) tiles * 32 * (size_t) (n_in / 32);
    const gpu::metal::Access m[4] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sc_b = ds_screen_bytes(n_in, n_rows);
    const size_t sz[4] = {0ULL, sc_b, sc_b, 0ULL};
    run("ds_scr_pack", a, stream, {blocks(total, 256), 1, 1}, 256, 0, {a.p, 4, true, nullptr, m, sz});
    static const bool warmed = [] {
        std::string err;
        for (const char* k : {"ds_scr_base", "ds_scr_base_3", "ds_scr_base_7", "ds_scr_step", "ds_scr_final", "ds_part",
                              "ds_join", "ds_rope", "ds_elem", "ds_mix", "ds_scr_order", "ds2_cat", "ds2_conv",
                              "ds2_topk_part", "ds2_topk_merge", "ds2_screen_final", "ds2_select", "ds_accept_embed"})
            gpu::metal::pipeline("poly_inkling", source().c_str(), k, err);
        return true;
    }();
    (void) warmed;
}
int64_t ds_screen_rows(int64_t n) { return scr_tiles(n) * 32; }
void ds_screen_order(const float* by_token, int64_t n_rows, float* by_row, void* stream) {
    const int64_t tiles = scr_tiles(n_rows);
    Args a;
    a.p[0] = by_token;
    a.p[1] = by_row;
    a.n[0] = (int) n_rows;
    a.n[1] = (int) tiles;
    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[2] = {4ULL * size_t(n_rows), 4ULL * size_t(tiles * 32)};
    run("ds_scr_order", a, stream, {blocks((size_t) tiles * 32, 256), 1, 1}, 256, 0, {a.p, 2, true, nullptr, m, sz});
}
size_t ds_screen_scratch_bytes(int64_t n_rows) {
    const size_t tiles = (size_t) scr_tiles(n_rows);
    return tiles * (kScrPer + 1) * sizeof(float) * 2;
}
void ds_head_base(const DsScreen& h, const void* hq, int rows, float* approx, void* stream) {
    if (rows < 1 || rows > 7) throw std::invalid_argument("ds_head_base: 1 to 7 rows");
    const int64_t tiles = scr_tiles(h.n_rows);
    Args a;
    a.p[0] = h.head_sc;
    a.p[1] = scr_scales_ptr(h.head_sc, 2304, h.n_rows);
    a.p[2] = hq;
    a.p[3] = approx;
    a.n[0] = rows;
    a.n[1] = (int) tiles;
    a.n[2] = (int) (tiles * 32);
    const char* k = rows == 3 ? "ds_scr_base_3" : rows == 7 ? "ds_scr_base_7" : "ds_scr_base";
    const gpu::metal::Access m[4] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[4] = {0ULL, 0ULL, kernels::native_q8_1_bytes(2304, rows),
                          4ULL * size_t(rows) * size_t(tiles * 32)};
    run(k, a, stream, {blocks((size_t) tiles, kScrBaseTiles), 1, 1}, 128, 0, {a.p, 4, true, nullptr, m, sz});
}
void ds_head_pick(const DsScreen& h, const void* hq, const void* latq, const float* approx, int i, void* scratch,
                  int32_t* prev, Likeliest* out, void* stream) {
    const int64_t tiles = scr_tiles(h.n_rows);
    const size_t cand_bytes = (size_t) tiles * kScrPer * sizeof(float) * 2;
    const size_t scr_bytes = ds_screen_scratch_bytes(h.n_rows);
    void* cand = scratch;
    void* part = (char*) scratch + cand_bytes;
    Args s;
    s.p[0] = h.fold_sc;
    s.p[1] = scr_scales_ptr(h.fold_sc, 256, h.n_rows);
    s.p[2] = latq;
    s.p[3] = approx + (size_t) i * (size_t) tiles * 32;
    s.p[4] = h.fold_bp;
    s.p[5] = cand;
    s.p[6] = part;
    s.n[0] = (int) h.n_rows;
    s.n[1] = (int) tiles;
    s.f[0] = h.cap;
    const gpu::metal::Access ms[7] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t szs[7] = {0ULL, 0ULL, kernels::native_q8_1_bytes(256, 1), 4ULL * size_t(tiles * 32), 0ULL,
                           cand_bytes, scr_bytes - cand_bytes};
    run("ds_scr_step", s, stream, {blocks((size_t) tiles, kScrTilesPerBlock), 1, 1}, 128, 0,
        {s.p, 7, true, nullptr, ms, szs});
    Args f;
    f.p[0] = h.head;
    f.p[1] = h.fold;
    f.p[2] = h.fold_b;
    f.p[3] = (const char*) hq + (size_t) i * kernels::native_q8_1_bytes(2304);
    f.p[4] = latq;
    f.p[5] = cand;
    f.p[6] = part;
    f.p[7] = prev;
    f.p[8] = out;
    f.n[0] = (int) tiles;
    f.n[1] = (int) h.head_type;
    f.f[0] = h.cap;
    const gpu::metal::Access mf[9] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW,
        gpu::metal::Access::W};
    const size_t szf[9] = {0ULL, 0ULL, 0ULL, kernels::native_q8_1_bytes(2304, 1), kernels::native_q8_1_bytes(256, 1),
                           cand_bytes, scr_bytes - cand_bytes, prev ? 4ULL : 0ULL, 8ULL};
    run("ds_scr_final", f, stream, {1, 1, 1}, 512, 0, {f.p, 9, true, nullptr, mf, szf});
}

}  // namespace strata::poly

namespace strata::kernels {
void native_quantize_q8_1_many(const float* const* x, void* const* x_q8_1, int count, int n_in, void* stream) {
    for (int j = 0; j < count; ++j) native_quantize_q8_1(x[j], x_q8_1[j], n_in, 1, stream);
}
}  // namespace strata::kernels
