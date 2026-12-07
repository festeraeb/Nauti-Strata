#include "engine.hpp"
#include "inkling2.hpp"
#include "qwen35.hpp"
#include "qwen4.hpp"
#include "runtime.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <unistd.h>

namespace g = strata::gpu;
using strata::poly::Layer;
static void ck(g::Error e) { if (e != g::kSuccess) throw std::runtime_error(g::error_string(e)); }
static void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

// Exercise the real engine allocation, sequence and graph machinery without a model or memory-pressure
// dependency. Only the host-memory reading and architecture-specific operations are replaced.
class MemoryEngine final : public strata::poly::Engine {
public:
    std::optional<uint64_t> host = uint64_t(64) << 30;
    bool fail_rebind = false;
    bool mock_cache = false;
    bool supports_card_cache_bias = false;
    unsigned resizes = 0;
    size_t resized_to = 0;
    void *key = nullptr, *value = nullptr, *ring = nullptr;

    explicit MemoryEngine(bool balanced = true, bool whole = false) {
        opt_.metal_balanced = balanced;
        opt_.kv_grow = !whole;
        opt_.max_context = 12288;
        opt_.gpu_experts = false;
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        state_n_ = 4;
        state_ = static_cast<float*>(dmalloc(16, "test state"));
        layers_.resize(1);
        alloc_caches(); cover(1); seqs_.resize(1);
    }
    void grow(int64_t rows) { cover(rows); }
    size_t capacity() const { return bufs_[0].capacity; }
    size_t allocations() const { return dev_allocs_.size(); }
    int64_t covered() const { return kv_rows_; }
    size_t headroom() { return metal_host_headroom(); }
    void policy_fixture() {
        mock_cache = true; opt_.gpu_experts = true; n_moe_ = 1; n_expert_ = 2;
        cached_ = 0; metal_cache_bytes_ = size_t(1) << 20;
    }
    bool mind() { return metal_mind_memory(); }
    void freeze_policy() { freeze_experts_ = true; }
    void fill(unsigned char byte) {
        for (const auto& b : bufs_) ck(g::memset_async(b.p, byte, b.capacity, static_cast<g::Stream>(st_)));
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
    }
    void check_prefix(size_t key_bytes, unsigned char byte) {
        std::vector<unsigned char> result(key_bytes);
        ck(g::memcpy_sync(result.data(), key, result.size(), g::kDeviceToHost));
        require(std::all_of(result.begin(), result.end(), [=](auto v) { return v == byte; }), "old KV contents changed");
        result.resize(17);
        ck(g::memcpy_sync(result.data(), ring, result.size(), g::kDeviceToHost));
        require(std::all_of(result.begin(), result.end(), [=](auto v) { return v == byte; }), "fixed ring changed");
    }
    void add_sequence() {
        seqs_.resize(2); park_bound(); bound_ = 1; pos_ = kv_rows_ = kv_reach_ = 0;
        state_ = static_cast<float*>(dmalloc(16, "test sequence state"));
        alloc_caches(); cover(1); park_bound(); take_bound(0);
    }
    void select(int seq) { hold(seq); }
    void set_position(int64_t pos) { pos_ = pos; }
    void check_other_capacity() {
        bool rejected = false;
        try { (void) seq_buf(1, static_cast<char*>(key) + 5000 * 8); }
        catch (const std::logic_error&) { rejected = true; }
        require(rejected, "seq_buf accepted an offset past destination allocation");
    }
    void cache_graph(void* resource = nullptr) {
        auto s = static_cast<g::Stream>(st_);
        g::Graph graph; g::GraphExec exec;
        ck(g::begin_capture(s)); ck(g::memset_async(resource ? resource : key, 9, 8, s)); ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph)); ck(g::graph_destroy(graph)); graphs_.push_back(exec);
        auto& l = layers_[0];
        l.heads = l.shared = l.tail = l.card_moe = {exec}; l.rows_heads[{1}] = exec;
        passes_[{1}] = exec; tail_ = exec;
        for (auto& q : seqs_) { q.heads = {{exec}}; q.passes[{1}] = exec; q.tail = exec; }
    }
    void check_graphs_empty() {
        require(graphs_.empty() && passes_.empty() && !tail_, "engine graph survived relocation");
        const auto& l = layers_[0];
        require(l.heads.empty() && l.shared.empty() && l.tail.empty() && l.card_moe.empty() && l.rows_heads.empty(),
                "layer graph survived relocation");
        for (const auto& q : seqs_) require(q.heads.empty() && q.passes.empty() && !q.tail, "parked graph survived relocation");
    }
    void freeze_with_cache() {
        exp_ = static_cast<uint8_t*>(dmalloc(256, "test frozen expert allocation"));
        metal_cache_bytes_ = 256; freeze_experts_ = true;
    }
    void set_cache_bias(float b) { opt_.cache_bias = b; }
    bool test_bell_on(int n) const { return bell_on(n); }
    bool test_picks_like_alone() const { return picks_like_alone(); }
    bool card_cache_bias() const override { return supports_card_cache_bias; }
    void picks_fixture() {
        n_used_ = 4;
        opt_.dump = false;
        h_wts_ = static_cast<float*>(hmalloc(16 * sizeof(float), "test h_wts"));
        d_slots_ = static_cast<void**>(dmalloc(4 * sizeof(void*), "test slots"));
    }
    void legacy_cache_fixture() {
        // A valid empty GGUF supplies only the file-size query in fill_expert_cache(); no weights are loaded.
        const auto path = std::filesystem::temp_directory_path() /
                          ("poly-metal-memory-growth-" + std::to_string(getpid()) + ".gguf");
        const uint64_t header[] = {(uint64_t(3) << 32) | 0x46554747, 0, 0, 0};
        { std::ofstream out(path, std::ios::binary); out.write(reinterpret_cast<const char*>(header), sizeof(header)); }
        try { gg_ = std::make_unique<strata::poly::Shards>(path.string()); }
        catch (...) { std::filesystem::remove(path); throw; }
        std::filesystem::remove(path);
        opt_.gpu_experts = true; n_moe_ = n_expert_ = cached_ = 1;
        exp_ = static_cast<uint8_t*>(dmalloc(1024, "test legacy expert allocation"));
        metal_cache_bytes_ = 1024; layers_[0].slot = {exp_};
        cache_graph(exp_);
    }
protected:
    std::optional<uint64_t> metal_host_available() const override { return host; }
    void metal_resize_cache(size_t limit) override {
        if (!mock_cache) { Engine::metal_resize_cache(limit); return; }
        ++resizes; resized_to = limit; metal_cache_bytes_ = limit;
    }
    void alloc_caches() override {
        key = kv_alloc(8, 1);
        if (fail_rebind && again_ != SIZE_MAX) { fail_rebind = false; throw std::runtime_error("injected rebind failure"); }
        value = kv_alloc(4, 2);
        ring = seq_alloc(17, "test fixed ring");
    }
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 4; }
    size_t card_row_bytes() const override { return 10; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}
};

// Standalone harness verifying Qwen4/Qwen35-style slots_moved() + route_card() gate=4 parity against
// Engine::route_cached(), cache_bias == 0 non-allocation, prompt-batch & all_cached() fallbacks, and
// in-place cache_b_ updates with Metal graph replay across dynamic expert swaps.
class CacheBiasRouteEngine final : public strata::poly::Engine {
public:
    static constexpr int kLayers = 2;
    static constexpr int kExperts = 16;
    static constexpr int kUsed = 4;
    static constexpr int kMaxRows = strata::poly::kStageRows;

    CacheBiasRouteEngine() {
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        n_layer_ = kLayers;
        n_moe_ = kLayers;
        n_expert_ = kExperts;
        n_used_ = kUsed;
        layers_.resize(kLayers);
        for (int il = 0; il < kLayers; ++il) {
            layers_[il].moe = true;
            layers_[il].slot.assign(kExperts, nullptr);
        }
        dummy_slot_ = static_cast<uint8_t*>(dmalloc(64, "test dummy slot"));
        rl_ = static_cast<float*>(dmalloc(size_t(kMaxRows) * kExperts * sizeof(float), "test rl"));
        d_ids_ = static_cast<int32_t*>(dmalloc(size_t(kMaxRows) * kUsed * sizeof(int32_t), "test d_ids"));
        d_wts_ = static_cast<float*>(dmalloc(size_t(kMaxRows) * kUsed * sizeof(float), "test d_wts"));
        set_cached_ranges({{0, 4}, {4, 8}});
    }

    bool card_cache_bias() const override { return true; }
    const float* cache_bias_ptr() const { return cache_b_; }

    void set_cache_bias(float cb) {
        opt_.cache_bias = cb;
        if (cb > 0.f) bias_rl_.assign(kExperts, 0.f);
        else bias_rl_.clear();
    }

    void set_cached_ranges(const std::vector<std::pair<int, int>>& ranges) {
        cached_ = 0;
        for (int il = 0; il < kLayers; ++il) {
            std::fill(layers_[il].slot.begin(), layers_[il].slot.end(), nullptr);
            for (int e = ranges[il].first; e < ranges[il].second; ++e) {
                layers_[il].slot[e] = dummy_slot_;
                ++cached_;
            }
        }
    }

    void notify_slots_moved() { slots_moved(); }

    void upload_logits(const std::vector<float>& logits) {
        h2d(rl_, logits.data(), logits.size() * sizeof(float));
        sync_st("test logits");
    }

    void run_gpu_route(int il, int n, std::vector<int32_t>& ids, std::vector<float>& w) {
        require(route_card(il, n, d_ids_, d_wts_), "route_card returned false");
        sync_st("test route_card");
        read_outputs(n, ids, w);
    }

    g::GraphExec capture_gpu_route(int il, int n) {
        auto s = static_cast<g::Stream>(st_);
        g::Graph graph;
        g::GraphExec exec;
        ck(g::begin_capture(s));
        require(route_card(il, n, d_ids_, d_wts_), "route_card returned false during capture");
        ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));
        return exec;
    }

    void replay_gpu_route(g::GraphExec exec, int n, std::vector<int32_t>& ids, std::vector<float>& w) {
        ck(g::graph_launch(exec, static_cast<g::Stream>(st_)));
        sync_st("test route_card replay");
        read_outputs(n, ids, w);
    }

    void run_cpu_route(int il, const std::vector<float>& logits, int n, bool use_cached,
                       std::vector<int32_t>& ids, std::vector<float>& w) {
        ids.assign(size_t(n) * kUsed, -1);
        w.assign(size_t(n) * kUsed, 0.f);
        std::vector<float> tmp(2 * kExperts, 0.f);
        for (int r = 0; r < n; ++r) {
            const float* row = logits.data() + size_t(r) * kExperts;
            int* rid = ids.data() + size_t(r) * kUsed;
            float* rw = w.data() + size_t(r) * kUsed;
            if (use_cached) route_cached(layers_[il], il, row, -1, rid, rw, tmp.data());
            else route(il, row, -1, rid, rw, tmp.data());
        }
    }

protected:
    void slots_moved() override {
        if (!(opt_.cache_bias > 0.f)) return;
        const size_t ne = (size_t) n_expert_;
        std::vector<float> b(layers_.size() * ne, 0.f);
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t nslot = std::min(ne, L.slot.size());
            for (size_t e = 0; e < nslot; ++e)
                if (L.slot[e]) b[il * ne + e] = opt_.cache_bias;
        }
        if (!cache_b_) cache_b_ = static_cast<float*>(dmalloc(b.size() * sizeof(float), "test cache_b"));
        h2d(cache_b_, b.data(), b.size() * sizeof(float));
        sync_st("cache bias");
    }

    bool route_card(int il, int n, int32_t* ids, float* w) override {
        if (opt_.cache_bias > 0.f && cache_b_ && !all_cached() && n < strata::poly::kStageRows) {
            strata::poly::route_rows(rl_, n_expert_, n_used_, n, strata::poly::kGateSoftmaxLogitAdd, 1.f,
                                     cache_b_ + (size_t) il * n_expert_, nullptr, true, 0.f, ids, w, st_);
            return true;
        }
        strata::poly::route_rows(rl_, n_expert_, n_used_, n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w, st_);
        return true;
    }

    void route(int, const float* logits, int32_t, int* ids, float* w, float* tmp) const override {
        float* probs = tmp;
        float mx = logits[0];
        for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
        double all = 0.0;
        for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] - mx);
        const float inv = float(1.0 / all);
        float sum = 0.f;
        for (int k = 0; k < n_used_; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert_; ++e)
                if (probs[e] > probs[best]) best = e;
            ids[k] = best;
            w[k] = probs[best] * inv;
            sum += w[k];
            probs[best] = -1.f;
        }
        const float denom = std::max(sum, 6.103515625e-5f);
        for (int k = 0; k < n_used_; ++k) w[k] /= denom;
    }

    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void alloc_caches() override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

private:
    void read_outputs(int n, std::vector<int32_t>& ids, std::vector<float>& w) {
        ids.resize(size_t(n) * kUsed);
        w.resize(size_t(n) * kUsed);
        ck(g::memcpy_sync(ids.data(), d_ids_, ids.size() * sizeof(int32_t), g::kDeviceToHost));
        ck(g::memcpy_sync(w.data(), d_wts_, w.size() * sizeof(float), g::kDeviceToHost));
    }

    uint8_t* dummy_slot_ = nullptr;
    float* cache_b_ = nullptr;
};

int main() {
    try {
        g::metal::set_scoped_residency(true);
        {
            MemoryEngine e;
            require(e.capacity() == 4096 * 8 && e.covered() == 4096, "balanced KV is not initially 4096 rows");
            e.fill(23); e.add_sequence(); e.cache_graph();
            auto old_key = e.key, old_ring = e.ring;
            e.grow(4097);
            require(e.capacity() == 8192 * 8 && e.covered() == 8192 && e.key != old_key, "KV did not relocate to 8192 rows");
            require(e.ring == old_ring, "fixed allocation relocated");
            e.check_prefix(4096 * 8, 23); e.check_graphs_empty(); e.check_other_capacity();
            e.set_position(6000); e.copy_seq(0, 1); e.select(1);
            require(e.capacity() == 8192 * 8, "copied sequence did not grow");
            e.check_prefix(4096 * 8, 23);
            e.select(0); require(e.key != old_key, "sequence rebind restored retired pointer");
        }
        {
            MemoryEngine e; e.fill(31);
            const auto old = e.key; const size_t count = e.allocations();
            e.fail_rebind = true;
            bool failed = false;
            try { e.grow(4097); } catch (const std::runtime_error&) { failed = true; }
            require(failed && e.key == old && e.capacity() == 4096 * 8 && e.covered() == 4096,
                    "failed relocation changed the live KV allocation");
            require(e.allocations() == count, "failed relocation leaked allocations");
            e.check_prefix(4096 * 8, 31);
            e.grow(4097); e.check_prefix(4096 * 8, 31);
        }
        {
            MemoryEngine e; e.fill(29);
            const auto old = e.key; const size_t count = e.allocations();
            const auto allocated = g::metal::testing::allocated_bytes();
            g::metal::testing::fail_allocation_after(1); // first new KV succeeds, the second fails
            bool failed = false;
            try { e.grow(4097); } catch (const std::runtime_error&) { failed = true; }
            g::metal::testing::fail_allocation_after(-1);
            require(failed && e.key == old && e.covered() == 4096, "allocation failure changed live KV");
            require(e.allocations() == count && g::metal::testing::allocated_bytes() == allocated,
                    "allocation failure leaked a replacement buffer");
            e.check_prefix(4096 * 8, 29);
        }
        {
            MemoryEngine e; e.fill(17); e.freeze_with_cache(); e.host = uint64_t(4) << 30;
            const auto old = e.key; bool failed = false;
            try { e.grow(4097); } catch (const std::runtime_error&) { failed = true; }
            require(failed && e.key == old && e.covered() == 4096, "frozen cache OOM changed old pointers");
            e.check_prefix(4096 * 8, 17);
            require(e.headroom() == 0, "host reserve was not applied");
            e.host = (uint64_t(4) << 30) + 123;
            require(e.headroom() == 123, "host reserve was counted twice");
            e.host.reset(); require(e.headroom() == SIZE_MAX, "unknown memory did not use GPU fallback");
        }
        {
            MemoryEngine e; e.policy_fixture();
            e.host = (uint64_t(4) << 30) - (uint64_t(512) << 10);
            require(e.mind() && e.resizes == 1 && e.resized_to == (size_t(512) << 10),
                    "pressure did not immediately shrink by the host reserve deficit");
            e.host = (uint64_t(4) << 30) + (uint64_t(640) << 20);
            require(!e.mind() && !e.mind() && e.resizes == 1,
                    "growth margin ignored the refill cushion");
            e.host = (uint64_t(4) << 30) + (uint64_t(768) << 20) + 1;
            require(!e.mind() && e.resizes == 1, "cache grew on its first high-headroom observation");
            e.host = (uint64_t(4) << 30) + (uint64_t(64) << 10);
            require(!e.mind(), "small headroom changed the cache");
            e.host = (uint64_t(4) << 30) + (uint64_t(768) << 20) + 1;
            require(!e.mind() && e.resizes == 1, "low headroom did not reset growth hysteresis");
            require(e.mind() && e.resizes == 2, "two high-headroom boundaries did not grow the cache");
            e.freeze_policy(); e.host = 0;
            require(!e.mind() && e.resizes == 2, "memory pressure resized frozen experts");
        }
        {
            MemoryEngine legacy(false), whole(true, true);
            require(legacy.capacity() == 12288 * 8 && whole.capacity() == 12288 * 8, "legacy/whole KV changed");
            const auto before = g::metal::testing::allocated_bytes();
            legacy.legacy_cache_fixture(); legacy.resize_cache(-1); legacy.check_graphs_empty();
            require(g::metal::testing::allocated_bytes() == before, "legacy cache resize retained the retired arena");
        }
        {
            // GPU --cache-bias contract: card_cache_bias() capability reporting & picks_like_alone() gating.
            strata::poly::Qwen4 q4;
            strata::poly::Qwen35 q35;
            strata::poly::Inkling2 ink;
            require(static_cast<const strata::poly::Engine&>(q4).card_cache_bias(),
                    "Qwen4 must report card_cache_bias() == true");
            require(static_cast<const strata::poly::Engine&>(q35).card_cache_bias(),
                    "Qwen35 must report card_cache_bias() == true");
            require(static_cast<const strata::poly::Engine&>(ink).card_cache_bias(),
                    "Inkling2 must report card_cache_bias() == true");

            MemoryEngine e;
            e.picks_fixture();
            require(!static_cast<const strata::poly::Engine&>(e).card_cache_bias(),
                    "base Engine / MemoryEngine must default card_cache_bias() == false");
            e.set_cache_bias(0.0f);
            require(!e.test_bell_on(1) && !e.test_picks_like_alone(),
                    "on Metal origin/main bell_on(1) and picks_like_alone() stay false");
            e.set_cache_bias(0.5f);
            require(!e.test_bell_on(1) && !e.test_picks_like_alone(),
                    "picks_like_alone() must stay false with cache_bias > 0 when card_cache_bias() is false");
            e.supports_card_cache_bias = true;
            require(static_cast<const strata::poly::Engine&>(e).card_cache_bias(),
                    "overridden card_cache_bias() must report true");
            require(!e.test_bell_on(1) && !e.test_picks_like_alone(),
                    "on Metal origin/main picks_like_alone() remains gated by bell_on(1)");
        }
        {
            // End-to-end Qwen4-style slots_moved() + route_card() gate=4 parity, non-allocation at cache_bias == 0,
            // prompt-batch & all_cached() fallbacks, and in-place pointer stability across dynamic expert swaps.
            auto route_close = [](const std::vector<int32_t>& a_id, const std::vector<float>& a_w,
                                  const std::vector<int32_t>& b_id, const std::vector<float>& b_w) {
                if (a_id != b_id || a_w.size() != b_w.size()) return false;
                for (size_t i = 0; i < a_w.size(); ++i)
                    if (!std::isfinite(a_w[i]) || std::abs(a_w[i] - b_w[i]) > 3e-5f * (1.0f + std::abs(b_w[i])))
                        return false;
                return true;
            };

            CacheBiasRouteEngine eng;
            std::vector<float> logits(size_t(CacheBiasRouteEngine::kMaxRows) * CacheBiasRouteEngine::kExperts);
            for (int r = 0; r < CacheBiasRouteEngine::kMaxRows; ++r) {
                for (int e = 0; e < CacheBiasRouteEngine::kExperts; ++e) {
                    // Highest raw scores sit on experts 12..15 (uncached initially), while cached experts 0..3 / 4..7
                    // sit 1.5 below them so cache_bias = 2.5f deterministically shifts picks without affecting weights.
                    logits[size_t(r) * CacheBiasRouteEngine::kExperts + size_t(e)] =
                        0.15f * float(e) + 0.05f * std::sin(float(r * 13 + e * 5));
                }
            }
            eng.upload_logits(logits);

            // 1. cache_bias == 0.0f: slots_moved() must never allocate cache_b_, and route_card() stays unbiased.
            eng.set_cache_bias(0.0f);
            eng.notify_slots_moved();
            require(eng.cache_bias_ptr() == nullptr, "cache_bias == 0.0f unexpectedly allocated cache_b_");
            std::vector<int32_t> g_ids, c_ids, unbiased_ids0;
            std::vector<float> g_w, c_w, unbiased_w0;
            eng.run_gpu_route(0, 2, g_ids, g_w);
            eng.run_cpu_route(0, logits, 2, false, unbiased_ids0, unbiased_w0);
            require(route_close(g_ids, g_w, unbiased_ids0, unbiased_w0),
                    "cache_bias == 0.0f route_card() diverged from unbiased CPU route()");

            // 2. cache_bias = 2.5f with partial cache: allocates cache_b_, shifts picks to cached experts,
            //    and matches Engine::route_cached() across layers and batch sizes < kStageRows.
            eng.set_cache_bias(2.5f);
            eng.notify_slots_moved();
            const float* cb_ptr = eng.cache_bias_ptr();
            require(cb_ptr != nullptr, "slots_moved() did not allocate cache_b_ for cache_bias > 0");
            std::vector<int32_t> biased_ids0;
            std::vector<float> biased_w0;
            for (int il = 0; il < CacheBiasRouteEngine::kLayers; ++il) {
                for (int n : {1, 2}) {
                    eng.run_gpu_route(il, n, g_ids, g_w);
                    eng.run_cpu_route(il, logits, n, true, c_ids, c_w);
                    require(route_close(g_ids, g_w, c_ids, c_w),
                            "cache_bias > 0 route_card() diverged from Engine::route_cached()");
                    if (il == 0 && n == 2) {
                        biased_ids0 = g_ids;
                        biased_w0 = g_w;
                        require(biased_ids0 != unbiased_ids0,
                                "cache_bias = 2.5f did not alter expert picks relative to unbiased baseline");
                    }
                }
            }

            // 3. Prompt batch (n == kStageRows) and all_cached() must both fall back to unbiased gate == 0.
            eng.run_gpu_route(0, strata::poly::kStageRows, g_ids, g_w);
            eng.run_cpu_route(0, logits, strata::poly::kStageRows, false, c_ids, c_w);
            require(route_close(g_ids, g_w, c_ids, c_w),
                    "n >= kStageRows prompt batch did not fall back to unbiased route()");

            eng.set_cached_ranges({{0, CacheBiasRouteEngine::kExperts}, {0, CacheBiasRouteEngine::kExperts}});
            eng.run_gpu_route(0, 2, g_ids, g_w);
            require(route_close(g_ids, g_w, unbiased_ids0, unbiased_w0),
                    "all_cached() did not fall back to unbiased route()");
            eng.set_cached_ranges({{0, 4}, {4, 8}});

            // 4. Capture a Metal graph using route_card(), then dynamically swap cached experts and call slots_moved().
            //    cache_b_ must keep the exact same GPU pointer (updated in place) so replaying the recorded graph
            //    picks the new post-swap cached experts and matches post-swap Engine::route_cached()!
            g::GraphExec exec0 = eng.capture_gpu_route(0, 2);
            eng.replay_gpu_route(exec0, 2, g_ids, g_w);
            require(route_close(g_ids, g_w, biased_ids0, biased_w0),
                    "pre-swap recorded route_card() graph mismatch");

            eng.set_cached_ranges({{8, 12}, {0, 4}});
            eng.notify_slots_moved();
            require(eng.cache_bias_ptr() == cb_ptr,
                    "slots_moved() reallocated cache_b_ instead of updating in place");

            eng.replay_gpu_route(exec0, 2, g_ids, g_w);
            eng.run_cpu_route(0, logits, 2, true, c_ids, c_w);
            require(g_ids != biased_ids0, "dynamic expert swap did not change cache-biased routing picks");
            require(route_close(g_ids, g_w, c_ids, c_w),
                    "post-swap recorded route_card() graph diverged from Engine::route_cached()");

            eng.run_gpu_route(1, 2, g_ids, g_w);
            eng.run_cpu_route(1, logits, 2, true, c_ids, c_w);
            require(route_close(g_ids, g_w, c_ids, c_w),
                    "post-swap layer 1 route_card() diverged from Engine::route_cached()");
            ck(g::graph_exec_destroy(exec0));
        }
        std::puts("Metal KV growth, rollback, graphs, sequences and memory reserve: OK");
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
