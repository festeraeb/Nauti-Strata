// metal/src/poly/unported.cpp - the entry points of the shared strata-poly host code that have no Metal kernel yet.
// None of them is on a Mac family's default path: llama.cpp's flash attention (which falls back to attend() and
// attend_batch() by its own contract), Gemma 4's opt-in int8 attention caches, Qwen35's opt-in q4_0 cache and cache
// streaming, Clover's block guesses and coreset routing, and the half-sum guard of Flint's MMQ.  A call that would
// need a kernel says what is missing instead of computing something else.
#include "basinkv.hpp"
#include "fattn.hpp"
#include "mmq.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

[[noreturn]] void unported(const char* what) { throw std::invalid_argument(std::string("Metal has no ") + what); }

}  // namespace

bool fattn_fits(int, int, int, int, size_t) { return false; }
bool fdec_fits(int, int, int, int, size_t) { return false; }
bool fattn_q8(const float*, Kvq8, Kvq8, int64_t, int, float*, int, int, int, float, float*, size_t, void*) {
    return false;
}
bool fattn_f16(const float*, const uint16_t*, const uint16_t*, int64_t, int, float*, int, int, int, float, float*,
               size_t, void*) {
    return false;
}
bool fdec_q8(const float*, Kvq8, Kvq8, int64_t, int, const long long*, int, float*, int, int, int, float, float*,
             size_t, void*, bool, float*) {
    return false;
}
bool fdec_f16(const float*, const uint16_t*, const uint16_t*, int64_t, int, const long long*, int, float*, int, int,
              int, float, float*, size_t, void*, bool, float*) {
    return false;
}

void store_int8(const float*, int8_t*, uint16_t*, int, int, int64_t, int, void*) {
    unported("int8 attention cache (--kv int8 / int8k, Gemma 4)");
}
void store_int8_at(const float*, int8_t*, uint16_t*, int, int, int, const long long*, int, void*) {
    unported("int8 attention cache (--kv int8 / int8k, Gemma 4)");
}
void attend_int8(const float*, KvInt8, KvInt8, KvInt8, int64_t, int, float*, int, float*, int, int, int, float, void*,
                 int, int, bool, const long long*, int) {
    unported("int8 attention cache (--kv int8 / int8k, Gemma 4)");
}
void attend_int8_mixed(const float*, KvInt8, KvInt8, const uint16_t*, int64_t, int, float*, int, float*, int, int,
                       int, float, void*, int, int, bool, const long long*, int) {
    unported("int8 attention cache (--kv int8 / int8k, Gemma 4)");
}
void dequant_int8_to_f16(const int8_t*, const uint16_t*, uint16_t*, int64_t, void*) {
    unported("int8 attention cache (--kv int8 / int8k, Gemma 4)");
}

void conv4_block_silu(const float*, const float*, const float*, const float*, float*, int, int, void*) {
    unported("block guesses (Clover)");
}
void gdn_block(float*, float*, float*, const float*, const float*, const float*, const float*, const float*,
               const float*, const float*, const float*, float*, float*, int, int, int, int, float, void*) {
    unported("block guesses (Clover)");
}
void coreset_mask(float*, int, int, int, float, void*) { unported("coreset routing (Clover)"); }

// the guard is Flint's (Flint::Flint() turns it on), and Flint is no Mac family: false keeps it from being asked for
bool Mmq::half_sums(int) { return false; }
// down's rows in gemm_iq_i8_quantize's form: only with Mmq::int8(), which is false here
void swiglu_clamp_i8_rows(const float*, void*, int, int, float, void*, const ExpertScales*) { unported("int8 down rows"); }
void guard_half_sums(float*, int64_t, int, int, float*, void*) { unported("half-sum guard (Flint)"); }
void scale_rows(float*, int64_t, int, int, const int32_t*, const float*, bool, void*) {
    unported("half-sum guard (Flint)");
}

// BasinKV sparse KV offload is CUDA/HIP-only (discrete GPU PCIe offloading); Metal uses unified memory.
struct BasinKvPool::Impl {
    BasinKvConfig cfg;
};
bool basinkv_gpu_available() noexcept { return false; }
BasinKvPool::BasinKvPool() : impl_(std::make_unique<Impl>()) {}
BasinKvPool::~BasinKvPool() = default;
void BasinKvPool::init(const BasinKvConfig&) { unported("BasinKV sparse KV offload (--basinkv)"); }
void BasinKvPool::destroy() {}
bool BasinKvPool::is_initialized() const noexcept { return false; }
bool BasinKvPool::is_using_uva() const noexcept { return false; }
const BasinKvConfig& BasinKvPool::config() const noexcept { return impl_->cfg; }
BasinKvFootprint BasinKvPool::footprint() const noexcept { return {}; }
void BasinKvPool::reset_all(void*) {}
void BasinKvPool::reset_layer(int32_t, void*) {}
void BasinKvPool::truncate_all(int32_t, void*) {}
void BasinKvPool::truncate_layer(int32_t, int32_t, void*) {}
uint16_t* BasinKvPool::hot_k(int32_t) const noexcept { return nullptr; }
uint16_t* BasinKvPool::hot_v(int32_t) const noexcept { return nullptr; }
const long long* BasinKvPool::d_eff_pos(int32_t) const noexcept { return nullptr; }
const int32_t* BasinKvPool::d_gpu_to_cpu(int32_t) const noexcept { return nullptr; }
int64_t BasinKvPool::effective_pos(int64_t pos) const noexcept { return pos; }
int32_t BasinKvPool::seq_len(int32_t) const noexcept { return 0; }
int32_t BasinKvPool::resident_tokens() const noexcept { return 0; }
void BasinKvPool::wait_layer_ready(int32_t, void*) {}
void BasinKvPool::join_all_pending(void*) {}
void BasinKvPool::join_bg_in_capture(void*) {}
void BasinKvPool::mark_device_state_dirty() noexcept {}
void BasinKvPool::sync_host_state(void*) {}
void BasinKvPool::sync_background() {}
void BasinKvPool::append_prefill_chunk_f32(int32_t, const float*, const float*, int32_t, int32_t, void*) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
void BasinKvPool::materialize_range_f16(int32_t, int32_t, int32_t, uint16_t*, uint16_t*, void*) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
void BasinKvPool::append_decode_token_f32(int32_t, const float*, const float*, int32_t, void*) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
void BasinKvPool::submit_lookahead_f32(int32_t, const float*, void*, int32_t) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
void BasinKvPool::append_decode_token_graph_f32(int32_t, const float*, const float*, const long long*, void*) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
void BasinKvPool::submit_lookahead_graph_f32(int32_t, const float*, void*, int32_t) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
void BasinKvPool::export_rows_f16(int32_t, int32_t, int32_t, uint16_t*, uint16_t*, void*) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
void BasinKvPool::import_rows_f16(int32_t, const uint16_t*, const uint16_t*, int32_t, int32_t, void*) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
void BasinKvPool::score_layer_f32(int32_t, const float*, float*, void*) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
void BasinKvPool::run_select_from_scores(int32_t, const float*, int32_t, int32_t, int64_t, int32_t, void*) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
void BasinKvPool::read_page_tables(int32_t, std::vector<int32_t>&, std::vector<int32_t>&, void*) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
void BasinKvPool::read_quest_index(int32_t, std::vector<int8_t>&, std::vector<int8_t>&, std::vector<float>&,
                                   std::vector<float>&, void*) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
void BasinKvPool::read_sphere_index(int32_t, std::vector<uint8_t>&, std::vector<float>&, std::vector<uint16_t>&,
                                    void*) {
    unported("BasinKV sparse KV offload (--basinkv)");
}
uint64_t BasinKvPool::read_admitted_count(int32_t, void*) {
    unported("BasinKV sparse KV offload (--basinkv)");
}

}  // namespace strata::poly

namespace strata::kernels {

// the 32-expert launches of STRATA_SLOTS_WARP: Metal's slots kernel takes 8 cached experts a launch
bool native_mmvq_slots_wide() { return false; }

}  // namespace strata::kernels
