// src/poly/poly_regression_test.cpp - regression tests for strata-poly:
//   * #448: Gemma 4 loads and runs both WITH a gemma4-assistant --draft-model (no false nextn.eh_proj.weight
//     error) and WITHOUT --draft-model (no segfault), plus cross-TU ABI layout parity.
//   * #492 / #439: Inkling 2 Mini accepts default launch (batch=0 with --attn-requant q5_k --loop-bf16 --tail-skip 4),
//     --batch 1, --batch 15, and all supported --kv formats (fp16, q8_0, and fp8/q4_0 where ink_kv8_ok()), while
//     rejecting --batch 16 with the expected message.
//   * #483 / #418: route_rows() never emits sentinel expert id n_expert on degenerate all-NaN / all--inf rows.
//
// Builds tiny synthetic GGUF v3 files in a temporary directory and deletes them on exit; no model downloads needed.
// Exit 0: all checks passed; 77: no GPU device available.
#include "engine.hpp"
#include "sampler.hpp"
#include "inkling2_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;
namespace fs = std::filesystem;

int checks = 0;
int failed = 0;

void expect(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failed;
        std::fprintf(stderr, "FAIL: %s\n", what);
    } else {
        std::printf("PASS: %s\n", what);
    }
}

// Minimal GGUF v3 writer supporting UINT32, FLOAT32, STRING, UINT32-ARRAY metadata and F32/Q8_0 tensors.
class GgufBuilder {
public:
    static constexpr uint32_t kTypeF32 = 0;
    static constexpr uint32_t kTypeQ8_0 = 8;

    void add_u32(const std::string& k, uint32_t v) {
        std::vector<uint8_t> b;
        put_u32(b, v);
        kv_.push_back({k, 4u, std::move(b)});
    }
    void add_f32(const std::string& k, float v) {
        std::vector<uint8_t> b;
        put_f32(b, v);
        kv_.push_back({k, 6u, std::move(b)});
    }
    void add_str(const std::string& k, const std::string& v) {
        std::vector<uint8_t> b;
        put_str(b, v);
        kv_.push_back({k, 8u, std::move(b)});
    }
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& v) {
        std::vector<uint8_t> b;
        put_u32(b, 4u);
        put_u64(b, (uint64_t) v.size());
        for (uint32_t x : v) put_u32(b, x);
        kv_.push_back({k, 9u, std::move(b)});
    }

    void add_f32_tensor(const std::string& name, std::vector<uint64_t> dims, float fill = 0.0f) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        std::vector<uint8_t> raw((size_t) elems * sizeof(float));
        for (uint64_t i = 0; i < elems; ++i) std::memcpy(raw.data() + i * 4, &fill, 4);
        tensors_.push_back({name, std::move(dims), kTypeF32, std::move(raw)});
    }

    void add_q8_0_tensor(const std::string& name, std::vector<uint64_t> dims) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        const size_t bytes = (size_t) (elems / 32) * 34;
        tensors_.push_back({name, std::move(dims), kTypeQ8_0, std::vector<uint8_t>(bytes, 0)});
    }

    void write(const fs::path& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        put_u32(hdr, 3u);
        put_u64(hdr, (uint64_t) tensors_.size());
        put_u64(hdr, (uint64_t) kv_.size());
        for (const auto& kv : kv_) {
            put_str(hdr, kv.key);
            put_u32(hdr, kv.type);
            hdr.insert(hdr.end(), kv.val.begin(), kv.val.end());
        }
        uint64_t off = 0;
        for (const auto& t : tensors_) {
            put_str(hdr, t.name);
            put_u32(hdr, (uint32_t) t.dims.size());
            for (uint64_t d : t.dims) put_u64(hdr, d);
            put_u32(hdr, t.type);
            put_u64(hdr, off);
            off += align32((uint64_t) t.data.size());
        }
        const size_t data_start = (size_t) align32((uint64_t) hdr.size());
        hdr.resize(data_start, 0);

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write synthetic GGUF: " + path.string());
        out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
        const std::vector<uint8_t> pad(32, 0);
        for (const auto& t : tensors_) {
            if (!t.data.empty())
                out.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
            const size_t rem = (size_t) (align32((uint64_t) t.data.size()) - t.data.size());
            if (rem) out.write(reinterpret_cast<const char*>(pad.data()), (std::streamsize) rem);
        }
        out.flush();
        if (!out) throw std::runtime_error("failed writing synthetic GGUF: " + path.string());
    }

private:
    struct Kv {
        std::string key;
        uint32_t type;
        std::vector<uint8_t> val;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kv_;
    std::vector<Tensor> tensors_;

    static uint64_t align32(uint64_t x) { return (x + 31u) & ~uint64_t(31u); }
    static void put_u32(std::vector<uint8_t>& b, uint32_t v) {
        const size_t p = b.size();
        b.resize(p + 4);
        std::memcpy(b.data() + p, &v, 4);
    }
    static void put_u64(std::vector<uint8_t>& b, uint64_t v) {
        const size_t p = b.size();
        b.resize(p + 8);
        std::memcpy(b.data() + p, &v, 8);
    }
    static void put_f32(std::vector<uint8_t>& b, float v) {
        const size_t p = b.size();
        b.resize(p + 4);
        std::memcpy(b.data() + p, &v, 4);
    }
    static void put_str(std::vector<uint8_t>& b, const std::string& s) {
        put_u64(b, (uint64_t) s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
};

void write_synthetic_gemma4(const fs::path& model_path, const fs::path& draft_path) {
    constexpr uint32_t kLayers = 2, kEmbd = 64, kVocab = 64, kFf = 64, kFfExp = 64;
    constexpr uint32_t kExp = 4, kUsed = 2, kHead = 2, kKv = 1, kDim = 64, kWin = 16;

    GgufBuilder m;
    m.add_str("general.architecture", "gemma4");
    m.add_u32("gemma4.block_count", kLayers);
    m.add_u32("gemma4.embedding_length", kEmbd);
    m.add_u32("gemma4.vocab_size", kVocab);
    m.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("gemma4.expert_count", kExp);
    m.add_u32("gemma4.expert_used_count", kUsed);
    m.add_u32("gemma4.expert_feed_forward_length", kFfExp);
    m.add_u32("gemma4.attention.sliding_window", kWin);
    m.add_u32("gemma4.attention.key_length", kDim);
    m.add_u32("gemma4.attention.value_length", kDim);
    m.add_u32("gemma4.attention.key_length_swa", kDim);
    m.add_u32("gemma4.attention.value_length_swa", kDim);
    m.add_f32("gemma4.rope.freq_base", 1000000.0f);
    m.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
    m.add_u32_arr("gemma4.attention.sliding_window_pattern", {1u, 0u});
    m.add_u32_arr("gemma4.attention.head_count", {kHead, kHead});
    m.add_u32_arr("gemma4.attention.head_count_kv", {kKv, kKv});

    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab});
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor("rope_freqs.weight", {kDim / 2}, 1.0f);
    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, kHead * kDim});
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim});
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim});
        m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd});
        m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
        m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
        m.add_f32_tensor(p + "post_attention_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
        m.add_q8_0_tensor(p + "ffn_gate.weight", {kEmbd, kFf});
        m.add_q8_0_tensor(p + "ffn_up.weight", {kEmbd, kFf});
        m.add_q8_0_tensor(p + "ffn_down.weight", {kFf, kEmbd});
        m.add_f32_tensor(p + "post_ffw_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.0f);
        m.add_f32_tensor(p + "ffn_gate_inp.scale", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "post_ffw_norm_1.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "pre_ffw_norm_2.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "post_ffw_norm_2.weight", {kEmbd}, 1.0f);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp});
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
    }
    m.write(model_path);

    // Matching 1-layer gemma4-assistant draft GGUF (no blk.N.nextn.eh_proj.weight tensor!).
    GgufBuilder d;
    d.add_str("general.architecture", "gemma4-assistant");
    d.add_u32("gemma4-assistant.block_count", 1u);
    d.add_u32("gemma4-assistant.embedding_length", kEmbd);
    d.add_u32("gemma4-assistant.embedding_length_out", kEmbd);
    d.add_u32("gemma4-assistant.feed_forward_length", kFf);
    d.add_f32("gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-6f);
    d.add_u32("gemma4-assistant.attention.sliding_window", kWin);
    d.add_u32("gemma4-assistant.attention.key_length", kDim);
    d.add_u32("gemma4-assistant.attention.key_length_swa", kDim);
    d.add_f32("gemma4-assistant.rope.freq_base", 1000000.0f);
    d.add_f32("gemma4-assistant.rope.freq_base_swa", 10000.0f);
    d.add_u32_arr("gemma4-assistant.attention.sliding_window_pattern", {1u});
    d.add_u32_arr("gemma4-assistant.attention.head_count", {kHead});
    d.add_u32_arr("gemma4-assistant.attention.head_count_kv", {kKv});

    d.add_q8_0_tensor("nextn.pre_projection.weight", {2 * kEmbd, kEmbd});
    d.add_q8_0_tensor("nextn.post_projection.weight", {kEmbd, kEmbd});
    d.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    d.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab});
    d.add_f32_tensor("blk.0.attn_norm.weight", {kEmbd}, 1.0f);
    d.add_q8_0_tensor("blk.0.attn_q.weight", {kEmbd, kHead * kDim});
    d.add_q8_0_tensor("blk.0.attn_output.weight", {kHead * kDim, kEmbd});
    d.add_f32_tensor("blk.0.attn_q_norm.weight", {kDim}, 1.0f);
    d.add_f32_tensor("blk.0.post_attention_norm.weight", {kEmbd}, 1.0f);
    d.add_f32_tensor("blk.0.ffn_norm.weight", {kEmbd}, 1.0f);
    d.add_q8_0_tensor("blk.0.ffn_gate.weight", {kEmbd, kFf});
    d.add_q8_0_tensor("blk.0.ffn_up.weight", {kEmbd, kFf});
    d.add_q8_0_tensor("blk.0.ffn_down.weight", {kFf, kEmbd});
    d.add_f32_tensor("blk.0.post_ffw_norm.weight", {kEmbd}, 1.0f);
    d.write(draft_path);
}

void write_synthetic_inkling2(const fs::path& model_path) {
    constexpr uint32_t kLayers = 3, kEmbd = 256, kVocab = 64, kFfExp = 256;
    constexpr uint32_t kExp = 4, kUsed = 2, kHead = 2, kKv = 1, kDim = 128, kRel = 16;
    constexpr uint32_t kTaps = 4, kWin = 16, kRank = 32;
    const uint32_t swa[kLayers] = {1u, 1u, 0u};

    GgufBuilder m;
    m.add_str("general.architecture", "inkling2_loop");
    m.add_u32("inkling2_loop.block_count", kLayers);
    m.add_u32("inkling2_loop.embedding_length", kEmbd);
    m.add_u32("inkling2_loop.vocab_size", kVocab);
    m.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("inkling2_loop.expert_count", kExp);
    m.add_u32("inkling2_loop.expert_used_count", kUsed);
    m.add_u32("inkling2_loop.expert_feed_forward_length", kFfExp);
    m.add_u32("inkling2_loop.attention.head_count", kHead);
    m.add_u32("inkling2_loop.attention.head_count_kv", kKv);
    m.add_u32("inkling2_loop.attention.key_length", kDim);
    m.add_u32("inkling2_loop.attention.value_length", kDim);
    m.add_u32("inkling2_loop.attention.relative_length", kRel);
    m.add_f32("inkling2_loop.attention.qk_clip", 1.0f);
    m.add_f32("inkling2_loop.attention.relative_clip", 1.0f);
    m.add_u32("inkling2_loop.attention.log_scale_floor", 1u);
    m.add_f32("inkling2_loop.attention.log_scale_alpha", 0.0f);
    m.add_u32("inkling2_loop.attention.sliding_window", kWin);
    m.add_u32("inkling2_loop.shortconv.l_cache", kTaps);
    m.add_u32("inkling2_loop.attn_res.block_size", 1u);
    m.add_f32("inkling2_loop.activation.situ_beta", 1.0f);
    m.add_f32("inkling2_loop.activation.situ_linear_beta", 0.0f);
    m.add_u32("inkling2_loop.loop.start", 1u);
    m.add_u32("inkling2_loop.loop.end", 2u);
    m.add_u32("inkling2_loop.loop.count", 2u);
    m.add_u32("inkling2_loop.loop.gate_rank", kRank);
    m.add_u32_arr("inkling2_loop.attention.sliding_window_pattern", {swa[0], swa[1], swa[2]});

    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab});
    m.add_f32_tensor("token_embd_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor("output_res_query.weight", {kEmbd}, 0.0f);
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);

    const char* ctrl_names[4] = {"q", "k", "v", "ffn"};
    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t hq = kHead * kDim;
        const uint32_t kv = kKv * kDim;
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, hq});
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kv});
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kv});
        m.add_q8_0_tensor(p + "attn_output.weight", {hq, kEmbd});
        m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, hq});
        m.add_q8_0_tensor(p + "attn_rel.weight", {kEmbd, kRel * kHead});
        m.add_q8_0_tensor(p + "attn_sink_proj.weight", {kEmbd, kHead});
        m.add_f32_tensor(p + "attn_q_clip.weight", {kDim, kHead}, 1.0f);
        m.add_f32_tensor(p + "attn_rel_clip.weight", {kRel, kHead}, 1.0f);
        m.add_f32_tensor(p + "attn_rel_bias.weight", {kRel, kWin}, 0.0f);
        m.add_f32_tensor(p + "attn_k_conv.weight", {kTaps, kv}, 0.0f);
        m.add_f32_tensor(p + "attn_v_conv.weight", {kTaps, kv}, 0.0f);
        m.add_f32_tensor(p + "attn_post_conv.weight", {kTaps, kEmbd}, 0.0f);
        m.add_f32_tensor(p + "ffn_post_conv.weight", {kTaps, kEmbd}, 0.0f);
        if (swa[il]) {
            m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        } else {
            m.add_f32_tensor(p + "attn_q_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(p + "attn_k_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(p + "attn_v_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_q8_0_tensor(p + "attn_k_conv_proj.weight", {kEmbd, kTaps * kKv});
            m.add_q8_0_tensor(p + "attn_v_conv_proj.weight", {kEmbd, kTaps * kKv});
        }
        if (il > 0) m.add_f32_tensor(p + "attn_res_query.weight", {kEmbd, swa[il] ? 1u : 3u}, 0.0f);
        m.add_f32_tensor(p + "ffn_res_query.weight", {kEmbd}, 0.0f);
        m.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
        if (il >= 1u && il < 2u) {
            m.add_f32_tensor(p + "loop_msg_query.weight", {kEmbd, 4u}, 0.0f);
            for (const char* cn : ctrl_names) {
                const std::string pre = p + "loop_" + cn + "_ctrl_";
                m.add_f32_tensor(pre + "down.weight", {2 * kEmbd, kRank}, 0.0f);
                m.add_f32_tensor(pre + "gain.weight", {kRank, kEmbd}, 0.0f);
                m.add_f32_tensor(pre + "forget.weight", {kRank, kEmbd}, 0.0f);
            }
        }
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.0f);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp});
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
    }
    m.write(model_path);
}

struct TempDir {
    fs::path path;
    TempDir() {
        const fs::path base = fs::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            fs::path cand = base / ("poly_reg_test_" + std::to_string((unsigned long long) std::time(nullptr)) + "_" +
                                    std::to_string(attempt));
            std::error_code ec;
            if (fs::create_directories(cand, ec)) {
                path = cand;
                return;
            }
        }
        throw std::runtime_error("could not create temp directory");
    }
    ~TempDir() {
        std::error_code ec;
        if (!path.empty()) fs::remove_all(path, ec);
    }
};

}  // namespace

int main() {
    // 1. Cross-TU ABI layout parity & mismatch detection (#439, #448, #492).
    {
        Options o;
        expect(o.batch == 0 && o.kv_format == KvFmt::kFp16 && o.draft && !o.basinkv,
               "Options defaults: batch=0, kv=fp16, draft=true, basinkv=false");
        bool ok = true;
        try {
            check_options_abi(o, "poly_regression_test");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  unexpected ABI error: %s\n", e.what());
            ok = false;
        }
        expect(ok, "check_options_abi matches engine.cpp");

        // Simulate the exact +0x58 shifted layout seen in the corrupted v0.2.20-poly.10 incremental binary.
        PolyOptionsAbiLayout shifted = poly_options_abi_layout(o);
        shifted.batch_off -= 0x58;
        bool caught = false;
        try {
            verify_poly_options_abi<sizeof(Options), kPolyEngineAbiRev>(shifted, "stale_inkling2_sim");
        } catch (const std::logic_error& e) {
            caught = std::string(e.what()).find("ABI mismatch") != std::string::npos;
        }
        expect(caught, "verify_poly_options_abi rejects shifted Options offsets");
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("no GPU device; skipping GPU regression checks (%d host checks, %d failed)\n", checks, failed);
        return failed ? 1 : 77;
    }

    TempDir tmp;
    const fs::path gemma_path = tmp.path / "gemma4.gguf";
    const fs::path gemma_draft_path = tmp.path / "gemma4_assistant.gguf";
    const fs::path inkling_path = tmp.path / "inkling2.gguf";
    write_synthetic_gemma4(gemma_path, gemma_draft_path);
    write_synthetic_inkling2(inkling_path);

    // 2. #448: Gemma 4 WITH gemma4-assistant draft AND WITHOUT draft.
    {
        Options o;
        o.model = gemma_path.string();
        o.draft_model = gemma_draft_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        bool ok = false;
        try {
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            float prob = 0.f;
            const int32_t g = eng->draft(3, 0, &prob);
            ok = eng->drafts() && g >= 0 && g < eng->n_vocab();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Gemma 4 + gemma4-assistant failed: %s\n", e.what());
        }
        expect(ok, "#448: Gemma 4 loads and drafts with gemma4-assistant (no nextn.eh_proj error)");
    }
    {
        Options o;
        o.model = gemma_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        bool ok = false;
        try {
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const int32_t pick = most_likely(eng->logits(), eng->n_vocab());
            ok = !eng->drafts() && pick >= 0 && pick < eng->n_vocab();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Gemma 4 no-draft failed: %s\n", e.what());
        }
        expect(ok, "#448: Gemma 4 loads and evaluates without --draft-model (no segfault)");
    }

    // 3. #492 / #439: Inkling 2 Mini default launch (no --batch), --batch 1, --batch 15, invalid --batch 16, and --kv.
    const bool fp8_supported = ink_kv8_ok();
    const KvFmt default_kv = fp8_supported ? KvFmt::kFp8 : KvFmt::kFp16;
    auto make_ink_opts = [&](int batch, KvFmt kv) {
        Options o;
        o.model = inkling_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        o.attn_requant = "q5_k";
        o.loop_bf16 = true;
        o.tail_skip = 4;
        o.batch = batch;
        o.kv_format = kv;
        return o;
    };

    {
        bool ok = false;
        try {
            auto eng = Engine::open(make_ink_opts(0, default_kv));
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            ok = eng->sequences() == 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 default launch failed: %s\n", e.what());
        }
        expect(ok, "#492/#439: Inkling 2 default launch (batch=0, attn-requant=q5_k, loop-bf16, tail-skip=4) succeeds");
    }
    {
        bool ok = false;
        try {
            auto eng = Engine::open(make_ink_opts(1, default_kv));
            ok = eng->sequences() == 2;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 --batch 1 failed: %s\n", e.what());
        }
        expect(ok, "#492: Inkling 2 --batch 1 succeeds (sequences == 2)");
    }
    {
        bool ok = false;
        try {
            auto eng = Engine::open(make_ink_opts(15, KvFmt::kFp16));
            ok = eng->sequences() == 16;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 --batch 15 failed: %s\n", e.what());
        }
        expect(ok, "#492: Inkling 2 --batch 15 succeeds (sequences == 16)");
    }
    {
        bool rejected = false;
        try {
            (void) Engine::open(make_ink_opts(16, KvFmt::kFp16));
        } catch (const std::exception& e) {
            rejected = std::string(e.what()).find("Inkling 2 takes up to 15 sequences beside the first (--batch 1 to 15)") !=
                       std::string::npos;
            if (!rejected) std::fprintf(stderr, "  Inkling 2 --batch 16 unexpected error: %s\n", e.what());
        }
        expect(rejected, "#492: Inkling 2 --batch 16 is rejected with expected message");
    }
    {
        bool all_kv_ok = true;
        std::vector<KvFmt> fmts = {KvFmt::kFp16, KvFmt::kQ8_0};
        if (fp8_supported) {
            fmts.push_back(KvFmt::kFp8);
            fmts.push_back(KvFmt::kQ4_0);
        }
        for (KvFmt fmt : fmts) {
            try {
                auto eng = Engine::open(make_ink_opts(0, fmt));
                if (eng->kv_format() != (int) fmt) all_kv_ok = false;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Inkling 2 --kv %d failed: %s\n", (int) fmt, e.what());
                all_kv_ok = false;
            }
        }
        expect(all_kv_ok, "#439: Inkling 2 accepts supported --kv formats (fp16, q8_0, and fp8/q4_0 on Ampere+)");
    }

    // 4. #483 / #418: route_rows() never emits sentinel n_expert=128 on all-NaN logits.
    {
        constexpr int kE = 128, kU = 8;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> lg(kE, qnan), bias(kE, 0.f);
        float *d_lg = nullptr, *d_b = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        cudaMalloc(&d_lg, lg.size() * sizeof(float));
        cudaMalloc(&d_b, bias.size() * sizeof(float));
        cudaMalloc(&d_w, kU * sizeof(float));
        cudaMalloc(&d_ids, kU * sizeof(int32_t));
        cudaMemcpy(d_lg, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice);
        route_rows(d_lg, kE, kU, 1, 1, 1.f, d_b, nullptr, true, 8.f, d_ids, d_w, nullptr);
        std::vector<int32_t> ids(kU, -1);
        std::vector<float> w(kU, -1.f);
        cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(w.data(), d_w, w.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_lg), cudaFree(d_b), cudaFree(d_w), cudaFree(d_ids);
        bool ok = cudaGetLastError() == cudaSuccess;
        std::vector<uint8_t> seen(kE, 0);
        for (int k = 0; k < kU; ++k) {
            const int id = ids[(size_t) k];
            ok = ok && id >= 0 && id < kE && !seen[(size_t) id] && w[(size_t) k] == 0.0f;
            if (id >= 0 && id < kE) seen[(size_t) id] = 1;
        }
        expect(ok, "#483/#418: route_rows on all-NaN Inkling 2 logits emits valid distinct ids with w=0, never sentinel n_expert");
    }

    // 5. #436: logit_bias parsing, Sampler::greedy() opt-out, hard exclusion (<= -100), soft bias, and penalty ordering.
    {
        std::vector<std::pair<int32_t, float>> lb;
        expect(parse_logit_bias("", lb) && lb.empty(), "#436: empty logit_bias parses cleanly");
        expect(parse_logit_bias("9419:-100,42:2.5,0:-3.25", lb) && lb.size() == 3 &&
                   lb[0].first == 9419 && lb[0].second == -100.f &&
                   lb[1].first == 42 && lb[1].second == 2.5f &&
                   lb[2].first == 0 && lb[2].second == -3.25f,
               "#436: valid logit_bias list parses exact (id, bias) pairs");
        expect(!parse_logit_bias("9419", lb) && !parse_logit_bias("-1:1.0", lb) &&
                   !parse_logit_bias("10:nan", lb) && !parse_logit_bias("10:1.0,", lb) &&
                   !parse_logit_bias("abc:1.0", lb),
               "#436: malformed logit_bias strings are rejected");

        Sampling s;
        expect(Sampler::greedy(s), "#436: Sampler::greedy() stays true when logit_bias is empty (zero overhead)");
        s.logit_bias = {{2, -100.f}};
        expect(!Sampler::greedy(s), "#436: Sampler::greedy() turns off card_picks when logit_bias is non-empty");

        Sampler sampler;
        std::mt19937_64 rng(7);
        const std::vector<float> logits = {1.0f, 3.0f, 5.0f, 2.0f};
        std::vector<float> orig = logits;
        const std::vector<int32_t> hist = {};

        // Unbiased greedy picks token 2 (logit 5.0)
        Sampling s0;
        expect(sampler.pick(logits.data(), 4, s0, hist, rng) == 2, "#436: unbiased greedy picks token 2");
        // Hard ban token 2 (-100 -> -INFINITY) picks token 1 (logit 3.0)
        expect(sampler.pick(logits.data(), 4, s, hist, rng) == 1, "#436: -100 hard exclusion bans token 2 -> picks 1");
        // Soft positive bias (+4.5 on token 0 -> 5.5 > 5.0) picks token 0, raw logits untouched
        Sampling s_pos;
        s_pos.logit_bias = {{0, 4.5f}};
        expect(sampler.pick(logits.data(), 4, s_pos, hist, rng) == 0 && logits == orig,
               "#436: positive bias boosts token 0 without mutating raw logits");
        // Temperature > 0 sampling respects -100 ban (never draws banned token across 64 draws)
        Sampling s_temp;
        s_temp.temperature = 1.0f;
        s_temp.top_k = 0;
        s_temp.logit_bias = {{2, -100.f}, {1, -100.f}};
        bool banned_drawn = false;
        for (int i = 0; i < 64; ++i) {
            const int tok = sampler.pick(logits.data(), 4, s_temp, hist, rng);
            if (tok == 1 || tok == 2) banned_drawn = true;
        }
        expect(!banned_drawn, "#436: temperature sampling never draws -100 excluded tokens");
        // Out-of-range token ID in logit_bias is safely ignored
        Sampling s_oob;
        s_oob.logit_bias = {{999999, -100.f}, {2, -3.5f}};
        expect(sampler.pick(logits.data(), 4, s_oob, hist, rng) == 1,
               "#436: out-of-range bias ID ignored and soft negative bias (-3.5) demotes token 2 below token 1");
        // All-banned top_k subset with temperature > 0 must fall back cleanly (no NaN/UB in softmax)
        Sampling s_all_ban;
        s_all_ban.temperature = 1.0f;
        s_all_ban.top_k = 2;
        s_all_ban.logit_bias = {{0, -100.f}, {1, -100.f}, {2, -100.f}, {3, -100.f}};
        bool valid_all_ban = true;
        for (int i = 0; i < 16; ++i) {
            const int tok = sampler.pick(logits.data(), 4, s_all_ban, hist, rng);
            if (tok < 0 || tok >= 4) valid_all_ban = false;
        }
        expect(valid_all_ban, "#436: all-banned softmax falls back cleanly without NaN/UB");
    }

    std::printf("%d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
