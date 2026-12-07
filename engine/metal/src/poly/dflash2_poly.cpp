// metal/src/poly/dflash2_poly.cpp - Native Metal implementation of strata::poly::DFlash2Drafter.
//
// Mirrors engine/src/poly/dflash2_poly.cu 1:1 on Apple Silicon Metal:
//   - Direct HuggingFace config.json + model.safetensors loading with load-time GPU conversion to
//     row-major planar Q8_0 (default), Q4_0, or native BF16.
//   - Zero-copy reuse of target output.weight LM head via strata::kernels::native_mmvq.
//   - Full single-stream Metal ICB graph capture for n_new = 0..8.
#include "dflash2_poly.hpp"

#include "launch.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

constexpr int kHd = 128;
constexpr int kAttnChunk = 64;
constexpr int kMaxAttnChunks = 33;
constexpr int kTopBlocks = 64;
constexpr int kTopK = 16;
constexpr int kTopChunkMax = 8192;

struct Df2Args {
    const void* p[14]{};
    int64_t i64[4]{};
    int n[12]{};
    float f[4]{};
};
static_assert(sizeof(Df2Args) == 208);

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline uint32_t grid_div(int64_t n, uint32_t per) {
    return n > 0 ? uint32_t((uint64_t(n) + uint64_t(per) - 1ULL) / uint64_t(per)) : 0u;
}

inline bool alloc_mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

const std::string& df2_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_DFLASH2_SOURCE);
    return src;
}

void run_df2(const char* name, const Df2Args& a, void* stream, gpu::metal::Grid groups, uint32_t threads,
             gpu::metal::Resources res) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_dflash2", df2_source(), name, a, stream, groups, threads, res);
}

// ============================================================================
// Minimal zero-dependency JSON parser for config.json + safetensors header
// ============================================================================

struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != kObj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    bool parse(JsonVal& out, std::string& err) {
        if (!parse_val(out, err)) return false;
        skip_ws();
        if (i_ != s_.size()) {
            err = "unexpected trailing characters in JSON";
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t i_ = 0;

    void skip_ws() {
        while (i_ < s_.size() && std::isspace((unsigned char) s_[i_])) ++i_;
    }

    bool parse_str(std::string& out, std::string& err) {
        skip_ws();
        if (i_ >= s_.size() || s_[i_] != '"') {
            err = "expected '\"'";
            return false;
        }
        ++i_;
        out.clear();
        while (i_ < s_.size() && s_[i_] != '"') {
            if (s_[i_] == '\\') {
                ++i_;
                if (i_ >= s_.size()) {
                    err = "unterminated escape";
                    return false;
                }
                const char c = s_[i_++];
                switch (c) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (i_ + 4 > s_.size()) {
                        err = "short \\u escape";
                        return false;
                    }
                    {
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[i_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                        }
                        if (cp < 0x80u) out.push_back((char) cp);
                        else out.push_back('?');
                    }
                    break;
                default: out.push_back(c); break;
                }
            } else {
                out.push_back(s_[i_++]);
            }
        }
        if (i_ >= s_.size()) {
            err = "unterminated string";
            return false;
        }
        ++i_;
        return true;
    }

    bool parse_val(JsonVal& out, std::string& err) {
        skip_ws();
        if (i_ >= s_.size()) {
            err = "unexpected EOF";
            return false;
        }
        const char c = s_[i_];
        if (c == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str, err);
        }
        if (c == '{') {
            ++i_;
            out.type = JsonVal::kObj;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') {
                ++i_;
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_str(k, err)) return false;
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != ':') {
                    err = "expected ':'";
                    return false;
                }
                ++i_;
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ >= s_.size() || s_[i_] != '}') {
                    err = "expected '}'";
                    return false;
                }
                ++i_;
                return true;
            }
        }
        if (c == '[') {
            ++i_;
            out.type = JsonVal::kArr;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') {
                ++i_;
                return true;
            }
            while (true) {
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ >= s_.size() || s_[i_] != ']') {
                    err = "expected ']'";
                    return false;
                }
                ++i_;
                return true;
            }
        }
        if (s_.compare(i_, 4, "true") == 0) {
            i_ += 4;
            out.type = JsonVal::kBool;
            out.b = true;
            return true;
        }
        if (s_.compare(i_, 5, "false") == 0) {
            i_ += 5;
            out.type = JsonVal::kBool;
            out.b = false;
            return true;
        }
        if (s_.compare(i_, 4, "null") == 0) {
            i_ += 4;
            out.type = JsonVal::kNull;
            return true;
        }
        const char* start = s_.c_str() + i_;
        char* end = nullptr;
        const double d = std::strtod(start, &end);
        if (end == start) {
            err = "unexpected token in JSON";
            return false;
        }
        out.type = JsonVal::kNum;
        out.num = d;
        char* iend = nullptr;
        const long long iv = std::strtoll(start, &iend, 10);
        out.i64 = (iend == end) ? (int64_t) iv : (int64_t) std::llround(d);
        i_ = (size_t) (end - s_.c_str());
        return true;
    }
};

struct SafeTensorsFile {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t begin = 0, end = 0;
        int64_t elements() const {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            return n;
        }
    };
    std::string path;
    uint64_t data_base = 0, file_size = 0;
    std::unordered_map<std::string, Entry> tensors;

    bool open(const std::string& p, std::string& err) {
        path = p;
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "dflash2_poly: cannot open " + p;
            return false;
        }
        file_size = (uint64_t) f.tellg();
        if (file_size < 16) {
            err = "dflash2_poly: truncated safetensors file " + p;
            return false;
        }
        f.seekg(0);
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64ULL << 20) || 8 + hdr_len > file_size) {
            err = "dflash2_poly: invalid safetensors header length in " + p;
            return false;
        }
        data_base = 8 + hdr_len;
        std::string hdr((size_t) hdr_len, '\0');
        f.read(hdr.data(), (std::streamsize) hdr_len);
        if (!f) {
            err = "dflash2_poly: truncated safetensors header in " + p;
            return false;
        }
        JsonVal root;
        std::string jerr;
        if (!JsonParser(hdr).parse(root, jerr) || root.type != JsonVal::kObj) {
            err = "dflash2_poly: malformed safetensors JSON (" + jerr + ")";
            return false;
        }
        for (const auto& [k, v] : root.obj) {
            if (k == "__metadata__") continue;
            if (v.type != JsonVal::kObj) continue;
            Entry e;
            const JsonVal* dt = v.get("dtype");
            const JsonVal* sh = v.get("shape");
            const JsonVal* off = v.get("data_offsets");
            if (!dt || dt->type != JsonVal::kStr || !sh || sh->type != JsonVal::kArr || !off ||
                off->type != JsonVal::kArr || off->arr.size() != 2) {
                err = "dflash2_poly: bad tensor metadata for " + k;
                return false;
            }
            e.dtype = dt->str;
            for (const auto& d : sh->arr) e.shape.push_back(d.i64);
            e.begin = (uint64_t) off->arr[0].i64;
            e.end = (uint64_t) off->arr[1].i64;
            if (e.end < e.begin || data_base + e.end > file_size) {
                err = "dflash2_poly: out-of-bounds offset for tensor " + k;
                return false;
            }
            tensors.emplace(k, std::move(e));
        }
        return true;
    }

    const Entry* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    bool read_into(std::ifstream& f, const Entry& e, std::vector<uint8_t>& buf, std::string& err) const {
        const size_t n = (size_t) (e.end - e.begin);
        buf.resize(n);
        f.seekg((std::streamoff) (data_base + e.begin));
        if (n > 0) f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) n);
        if (!f) {
            err = "dflash2_poly: failed reading tensor payload from " + path;
            return false;
        }
        return true;
    }
};

}  // namespace

// ============================================================================
// DFlash2Drafter::Impl
// ============================================================================

struct DFlash2Drafter::Impl {
    struct MatSlot {
        size_t off = 0;
        int n_out = 0;
        int n_in = 0;
        WeightQuant fmt = WeightQuant::kQ8_0;
    };

    struct LayerWeights {
        MatSlot q_proj, k_proj, v_proj, o_proj;
        MatSlot gate_proj, up_proj, down_proj;
        MatSlot attn_conv_proj, mlp_conv_proj;
        const float* input_norm = nullptr;
        const float* post_attn_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* attn_conv_base = nullptr;
        const float* mlp_conv_base = nullptr;
    };

    struct CtxBatch {
        static constexpr int kB = 64;
        int32_t* pos = nullptr;
        float* rt = nullptr;
        uint8_t* xqc = nullptr;
        float* xdc = nullptr;
        float* fcy = nullptr;
        float* hctx = nullptr;
        float* kc = nullptr;
        float* vc = nullptr;
    };

    Config cfg;
    WeightQuant wquant = WeightQuant::kQ8_0;
    bool cb_q4 = false;
    bool loaded = false;
    bool bound_embed = false;
    bool bound_head = false;
    bool graphs_on = true;
    int device = -1;
    uint64_t vram = 0;
    int ndraft = 7;

    uint8_t* blob = nullptr;
    MatSlot fc_w;
    MatSlot sel_proj_w;
    const float* hidden_norm = nullptr;
    const float* final_norm = nullptr;
    const uint16_t* pred_cb = nullptr;
    const uint16_t* succ_cb = nullptr;
    std::vector<LayerWeights> layers;

    enum class EmbedKind { kNone, kDeviceBuf, kCallback, kHostFn };
    EmbedKind embed_kind = EmbedKind::kNone;
    const void* tok_embd_dev = nullptr;
    uint32_t tok_embd_type = 0;
    int64_t tok_embd_vocab = 0;
    EmbedFn embed_fn;
    HostEmbedFn host_embed_fn;
    float* mask_emb_dev = nullptr;
    float* h_anchor_emb = nullptr;
    float* m_anchor_emb = nullptr;

    const void* head_w = nullptr;
    uint32_t head_type = 0;
    int64_t n_dvocab = 0;
    float head_scale = 1.0f;
    int32_t* dvocab = nullptr;
    uint8_t* dhead = nullptr;

    cudaStream_t cs = nullptr;
    cudaEvent_t ev_a = nullptr;
    cudaEvent_t ev_b = nullptr;
    bool timing = false;
    bool ctx_pending = false;
    bool launched = false;
    Clock::time_point launch_t0{};

    cudaGraphExec_t exec[kMaxRows + 1] = {};
    const float* graph_taps = nullptr;

    int32_t* d_meta = nullptr;
    int32_t* h_meta = nullptr;
    int32_t* m_meta = nullptr;
    int32_t* h_out = nullptr;
    int32_t* out_tok = nullptr;
    float* out_prob = nullptr;

    float* landing = nullptr;
    float* kring[8] = {};
    float* vring[8] = {};
    int64_t* tag = nullptr;
    int32_t epoch = 0;

    float* rope_inv_hi = nullptr;   // [64]
    float* rope_inv_lo = nullptr;   // [64]
    float* rt_ctx = nullptr;        // [kMaxRows * 128]
    float* rt_blk = nullptr;        // rt_ctx + kMaxRows * 128

    uint8_t* xq_head = nullptr;
    uint8_t* xqp = nullptr;
    float* xdp = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;

    float *fcy = nullptr, *hctx = nullptr, *kc = nullptr, *vc = nullptr;
    float *h = nullptr, *xn = nullptr, *xc = nullptr, *dyn = nullptr;
    float *q = nullptr, *qn = nullptr, *k = nullptr, *v = nullptr, *kblk = nullptr;
    float *ao = nullptr, *o = nullptr, *gate = nullptr, *up = nullptr, *swi = nullptr, *mlp = nullptr;
    float *part = nullptr, *fn = nullptr;
    float *logits = nullptr, *topval = nullptr, *hsel = nullptr;
    int32_t* toptok = nullptr;
    uint32_t* topscratch = nullptr;

    CtxBatch* ctx_batch = nullptr;

    void drop_graphs() {
        for (auto& e : exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        graph_taps = nullptr;
    }

    void free_ctx_batch() {
        if (!ctx_batch) return;
        auto* cb = ctx_batch;
        ctx_batch = nullptr;
        auto fr = [](void* p) { if (p) cudaFree(p); };
        fr(cb->pos);
        fr(cb->rt);
        fr(cb->xqc);
        fr(cb->xdc);
        fr(cb->fcy);
        fr(cb->hctx);
        fr(cb->kc);
        fr(cb->vc);
        delete cb;
    }

    void release_all() {
        if (device < 0) return;
        if (cs) cudaStreamSynchronize(cs);
        drop_graphs();
        free_ctx_batch();
        auto fr = [](void* p) { if (p) cudaFree(p); };
        fr(blob); blob = nullptr;
        fr(mask_emb_dev); mask_emb_dev = nullptr;
        if (h_anchor_emb) { cudaFreeHost(h_anchor_emb); h_anchor_emb = nullptr; m_anchor_emb = nullptr; }
        fr(dvocab); dvocab = nullptr;
        fr(dhead); dhead = nullptr;
        fr(d_meta); d_meta = nullptr;
        if (h_meta) { cudaFreeHost(h_meta); h_meta = nullptr; m_meta = nullptr; }
        if (h_out) { cudaFreeHost(h_out); h_out = nullptr; out_tok = nullptr; out_prob = nullptr; }
        fr(landing); landing = nullptr;
        for (int l = 0; l < 8; ++l) {
            fr(kring[l]); kring[l] = nullptr;
            fr(vring[l]); vring[l] = nullptr;
        }
        fr(tag); tag = nullptr;
        fr(rope_inv_hi); rope_inv_hi = nullptr;
        fr(rope_inv_lo); rope_inv_lo = nullptr;
        fr(rt_ctx); rt_ctx = nullptr; rt_blk = nullptr;
        fr(xq_head); xq_head = nullptr;
        fr(xqp); xqp = nullptr;
        fr(xdp); xdp = nullptr;
        fr(xqc); xqc = nullptr;
        fr(xdc); xdc = nullptr;
        fr(fcy); fr(hctx); fr(kc); fr(vc);
        fr(h); fr(xn); fr(xc); fr(dyn);
        fr(q); fr(qn); fr(k); fr(v); fr(kblk);
        fr(ao); fr(o); fr(gate); fr(up); fr(swi); fr(mlp);
        fr(part); fr(fn); fr(logits); fr(topval); fr(hsel);
        fr(toptok); fr(topscratch);
        fcy = hctx = kc = vc = h = xn = xc = dyn = q = qn = k = v = kblk = ao = o = gate = up = swi = mlp = part = fn =
            logits = topval = hsel = nullptr;
        toptok = nullptr;
        topscratch = nullptr;
        if (cs) { cudaStreamDestroy(cs); cs = nullptr; }
        if (ev_a) { cudaEventDestroy(ev_a); ev_a = nullptr; }
        if (ev_b) { cudaEventDestroy(ev_b); ev_b = nullptr; }
        loaded = false;
        bound_embed = false;
        bound_head = false;
        device = -1;
        vram = 0;
    }

    ~Impl() { release_all(); }

    void launch_copy_meta(cudaStream_t st) {
        Df2Args a;
        a.p[0] = d_meta;
        a.p[1] = m_meta;
        a.n[0] = 32;
        const gpu::metal::Access modes[2] = {gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t sizes[2] = {128, 128};
        run_df2("df2_copy_i32", a, st, {1, 1, 1}, 32, {a.p, 2, true, nullptr, modes, sizes});
    }

    void launch_rope_table(const int32_t* pos_dev, int rows, float* table_dev, cudaStream_t st) {
        Df2Args a;
        a.p[0] = pos_dev;
        a.p[1] = rope_inv_hi;
        a.p[2] = rope_inv_lo;
        a.p[3] = table_dev;
        a.n[0] = rows;
        const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes[4] = {size_t(rows) * 4u, 256u, 256u, size_t(rows) * 128u * 4u};
        run_df2("df2_rope_table", a, st, {uint32_t(rows), 1, 1}, 64, {a.p, 4, true, nullptr, modes, sizes});
    }

    void launch_quant_rows(const float* x, int K, uint8_t* xq, float* xd, int ncols, cudaStream_t st) {
        Df2Args a;
        a.p[0] = x;
        a.p[1] = xq;
        a.p[2] = xd;
        a.n[0] = K;
        const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[3] = {size_t(ncols) * size_t(K) * 4u, size_t(ncols) * size_t(K),
                                 size_t(ncols) * size_t(K >> 5) * 4u};
        run_df2("df2_quant_rows", a, st, {grid_div(K >> 5, 8), uint32_t(ncols), 1}, 256,
                {a.p, 3, true, nullptr, modes, sizes});
    }

    void launch_rms_quant(const float* hin, const float* gamma, float* xn_out, int N, float eps,
                          uint8_t* xq_out, float* xd_out, int ncols, cudaStream_t st) {
        Df2Args a;
        a.p[0] = hin;
        a.p[1] = gamma;
        a.p[2] = xn_out;
        a.p[3] = xq_out;
        a.p[4] = xd_out;
        a.n[0] = N;
        a.f[0] = eps;
        const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[5] = {size_t(ncols) * size_t(N) * 4u, size_t(N) * 4u,
                                 xn_out ? size_t(ncols) * size_t(N) * 4u : 0u,
                                 xq_out ? size_t(ncols) * size_t(N) : 0u,
                                 xd_out ? size_t(ncols) * size_t(N >> 5) * 4u : 0u};
        run_df2("df2_rms_quant", a, st, {uint32_t(ncols), 1, 1}, 256, {a.p, 5, true, nullptr, modes, sizes});
    }

    void launch_conv_quant(const float* xin, const float* dyn_in, int dyn_stride, const float* base,
                           int H, int group, float* xc_out, uint8_t* xq_out, float* xd_out, int B, cudaStream_t st) {
        Df2Args a;
        a.p[0] = xin;
        a.p[1] = dyn_in;
        a.p[2] = base;
        a.p[3] = xc_out;
        a.p[4] = xq_out;
        a.p[5] = xd_out;
        a.n[0] = H;
        a.n[1] = group;
        a.n[2] = dyn_stride;
        const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[6] = {size_t(B) * size_t(H) * 4u, size_t(B) * size_t(dyn_stride) * 4u,
                                 2u * size_t(H) * 4u,
                                 xc_out ? size_t(B) * size_t(H) * 4u : 0u,
                                 xq_out ? size_t(B) * size_t(H) : 0u,
                                 xd_out ? size_t(B) * size_t(H >> 5) * 4u : 0u};
        run_df2("df2_conv_quant", a, st, {grid_div(H >> 5, 8), uint32_t(B), 1}, 256,
                {a.p, 6, true, nullptr, modes, sizes});
    }

    void launch_conv_rms_quant(const float* xin, const float* dyn_in, int dyn_stride, const float* base,
                               float* h_rw, const float* gamma, float* xn_out, int H, int group, float eps,
                               uint8_t* xq_out, float* xd_out, int B, cudaStream_t st) {
        Df2Args a;
        a.p[0] = xin;
        a.p[1] = dyn_in;
        a.p[2] = base;
        a.p[3] = h_rw;
        a.p[4] = gamma;
        a.p[5] = xn_out;
        a.p[6] = xq_out;
        a.p[7] = xd_out;
        a.n[0] = H;
        a.n[1] = group;
        a.n[2] = dyn_stride;
        a.f[0] = eps;
        const gpu::metal::Access modes[8] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[8] = {size_t(B) * size_t(H) * 4u, size_t(B) * size_t(dyn_stride) * 4u,
                                 2u * size_t(H) * 4u, size_t(B) * size_t(H) * 4u, size_t(H) * 4u,
                                 xn_out ? size_t(B) * size_t(H) * 4u : 0u,
                                 xq_out ? size_t(B) * size_t(H) : 0u,
                                 xd_out ? size_t(B) * size_t(H >> 5) * 4u : 0u};
        run_df2("df2_conv_rms_quant", a, st, {uint32_t(B), 1, 1}, 256, {a.p, 8, true, nullptr, modes, sizes});
    }

    void launch_swiglu_quant(const float* gin, const float* uin, int I, float* out_f,
                             uint8_t* xq_out, float* xd_out, int B, cudaStream_t st) {
        Df2Args a;
        a.p[0] = gin;
        a.p[1] = uin;
        a.p[2] = out_f;
        a.p[3] = xq_out;
        a.p[4] = xd_out;
        a.n[0] = I;
        const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[5] = {size_t(B) * size_t(I) * 4u, size_t(B) * size_t(I) * 4u,
                                 out_f ? size_t(B) * size_t(I) * 4u : 0u,
                                 xq_out ? size_t(B) * size_t(I) : 0u,
                                 xd_out ? size_t(B) * size_t(I >> 5) * 4u : 0u};
        run_df2("df2_swiglu_quant", a, st, {grid_div(I >> 5, 8), uint32_t(B), 1}, 256,
                {a.p, 5, true, nullptr, modes, sizes});
    }

    void launch_gemm(const MatSlot* const* mats, float* const* outs, int n_mats, const float* f32_in,
                     const uint8_t* xq_in, const float* xd_in, int ncols, cudaStream_t st) {
        if (n_mats < 1 || n_mats > 3 || ncols < 1) throw std::invalid_argument("dflash2_poly: bad gemm args");
        const int n_in = mats[0]->n_in;
        const WeightQuant fmt = mats[0]->fmt;
        if (ncols > 8) {
            const int nb = n_in >> 5;
            for (int c0 = 0; c0 < ncols; c0 += 8) {
                const int nc = std::min(8, ncols - c0);
                float* sub_outs[3];
                for (int i = 0; i < n_mats; ++i) sub_outs[i] = outs[i] + size_t(c0) * size_t(mats[i]->n_out);
                launch_gemm(mats, sub_outs, n_mats,
                            f32_in ? (f32_in + size_t(c0) * size_t(n_in)) : nullptr,
                            xq_in ? (xq_in + size_t(c0) * size_t(n_in)) : nullptr,
                            xd_in ? (xd_in + size_t(c0) * size_t(nb)) : nullptr, nc, st);
            }
            return;
        }

        Df2Args a;
        gpu::metal::Access modes[11]{};
        size_t sizes[11]{};
        int total_rows = 0;
        const int nb = n_in >> 5;
        for (int i = 0; i < n_mats; ++i) {
            const MatSlot& m = *mats[i];
            if (m.n_in != n_in || m.fmt != fmt) throw std::invalid_argument("dflash2_poly: mismatched gemm mats");
            const uint8_t* base = blob + m.off;
            const void* dptr = nullptr;
            size_t q_bytes = 0, d_bytes = 0;
            if (fmt == WeightQuant::kQ8_0) {
                q_bytes = size_t(m.n_out) * size_t(n_in);
                d_bytes = size_t(m.n_out) * size_t(nb) * 2u;
                dptr = base + q_bytes;
            } else if (fmt == WeightQuant::kQ4_0) {
                q_bytes = size_t(m.n_out) * size_t(n_in >> 1);
                d_bytes = size_t(m.n_out) * size_t(nb) * 2u;
                dptr = base + q_bytes;
            } else {
                q_bytes = size_t(m.n_out) * size_t(n_in) * 2u;
            }
            a.p[i * 3 + 0] = base;
            a.p[i * 3 + 1] = dptr;
            a.p[i * 3 + 2] = outs[i];
            modes[i * 3 + 0] = gpu::metal::Access::R;
            modes[i * 3 + 1] = gpu::metal::Access::R;
            modes[i * 3 + 2] = gpu::metal::Access::W;
            sizes[i * 3 + 0] = q_bytes;
            sizes[i * 3 + 1] = d_bytes;
            sizes[i * 3 + 2] = size_t(ncols) * size_t(m.n_out) * 4u;
            a.n[i * 2 + 0] = m.n_out;
            a.n[i * 2 + 1] = total_rows;
            total_rows += m.n_out;
        }
        a.n[6] = n_mats;
        a.n[7] = total_rows;
        a.n[8] = n_in;
        a.n[9] = ncols;
        if (fmt == WeightQuant::kBF16) {
            a.p[9] = f32_in;
            modes[9] = gpu::metal::Access::R;
            sizes[9] = size_t(ncols) * size_t(n_in) * 4u;
        } else {
            a.p[9] = xq_in;
            a.p[10] = xd_in;
            modes[9] = gpu::metal::Access::R;
            modes[10] = gpu::metal::Access::R;
            sizes[9] = size_t(ncols) * size_t(n_in);
            sizes[10] = size_t(ncols) * size_t(nb) * 4u;
        }

        const char* kname = fmt == WeightQuant::kBF16 ? "df2_gemm_bf16"
                            : (fmt == WeightQuant::kQ4_0 ? "df2_gemm_q4" : "df2_gemm_q8");
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            uint64_t wb = 0;
            for (int i = 0; i < n_mats; ++i) wb += sizes[i * 3 + 0] + sizes[i * 3 + 1];
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::DraftDs, wb,
                                        2ULL * uint64_t(ncols) * uint64_t(total_rows) * uint64_t(n_in)});
        }
        run_df2(kname, a, st, {grid_div(total_rows, 4), 1, 1}, 128,
                {a.p, fmt == WeightQuant::kBF16 ? 10u : 11u, true, nullptr, modes, sizes});
    }

    void launch_attention(int layer_idx, cudaStream_t st) {
        const int gqa = cfg.num_heads / cfg.num_kv_heads;
        const int q_tiles = gqa / 4;
        const int n_tiles = cfg.num_kv_heads * q_tiles;
        const int win = cfg.use_sliding_window ? cfg.sliding_window : 0;
        const int causal = cfg.is_causal ? 1 : 0;
        const int B = cfg.block_size;

        const size_t kv_ring_b = size_t(kRing) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
        const size_t part_b = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u * 4u;
        {
            Df2Args a;
            a.p[0] = qn;
            a.p[1] = kring[layer_idx];
            a.p[2] = vring[layer_idx];
            a.p[3] = kblk;
            a.p[4] = v;
            a.p[5] = d_meta + 17;
            a.p[6] = part;
            a.p[7] = tag;
            a.p[8] = d_meta + 18;
            a.n[0] = kRing;
            a.n[1] = win;
            a.n[2] = cfg.num_heads;
            a.n[3] = cfg.num_kv_heads;
            a.n[4] = q_tiles;
            a.n[5] = B;
            a.n[6] = causal;
            const gpu::metal::Access modes[9] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R};
            const size_t sizes[9] = {
                size_t(B) * size_t(cfg.num_heads) * size_t(kHd) * 4u, kv_ring_b, kv_ring_b,
                size_t(B) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u,
                size_t(B) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u,
                4u, part_b, size_t(kRing) * 8u, 4u};
            run_df2("df2_attn_part", a, st, {uint32_t(n_tiles * B), uint32_t(kMaxAttnChunks), 1}, 128,
                    {a.p, 9, true, nullptr, modes, sizes});
        }

        const bool bf16 = (wquant == WeightQuant::kBF16);
        {
            const int hq = cfg.num_heads * kHd;
            Df2Args a;
            a.p[0] = part;
            a.p[1] = d_meta + 17;
            a.p[2] = bf16 ? ao : nullptr;
            a.p[3] = bf16 ? nullptr : xqp;
            a.p[4] = bf16 ? nullptr : xdp;
            a.n[0] = win;
            a.n[1] = cfg.num_heads;
            a.n[2] = cfg.num_kv_heads;
            a.n[3] = q_tiles;
            a.n[4] = B;
            const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                 gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sizes[5] = {part_b, 4u, bf16 ? size_t(B) * size_t(hq) * 4u : 0u,
                                     bf16 ? 0u : size_t(B) * size_t(hq),
                                     bf16 ? 0u : size_t(B) * size_t(hq >> 5) * 4u};
            run_df2("df2_attn_merge", a, st, {uint32_t(n_tiles * 32), 1, 1}, kHd,
                    {a.p, 5, true, nullptr, modes, sizes});
        }
    }

    bool record_context_kv(int n, const float* h_in, const uint8_t* xq_in, const float* xd_in, const int32_t* pos,
                           const float* rt, float* kc_buf, float* vc_buf, cudaStream_t st, std::string& err) {
        try {
            const size_t kv_ring_b = size_t(kRing) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
            const size_t kv_b = size_t(n) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                const MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
                float* os[2] = {kc_buf, vc_buf};
                launch_gemm(ms, os, 2, h_in, xq_in, xd_in, n, st);

                Df2Args a;
                a.p[0] = kc_buf;
                a.p[1] = vc_buf;
                a.p[2] = L.k_norm;
                a.p[3] = pos;
                a.p[4] = rt;
                a.p[5] = kring[l];
                a.p[6] = vring[l];
                a.p[7] = (l == 0) ? tag : nullptr;
                a.p[8] = d_meta + 18;
                a.n[0] = kRing;
                a.n[1] = cfg.num_kv_heads;
                a.f[0] = cfg.rms_norm_eps;
                const gpu::metal::Access modes[9] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                    gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
                const size_t sizes[9] = {
                    kv_b, kv_b, size_t(kHd) * 4u, size_t(n) * 4u, size_t(n) * 128u * 4u,
                    kv_ring_b, kv_ring_b, (l == 0) ? size_t(kRing) * 8u : 0u, 4u};
                run_df2("df2_kv_ring", a, st, {uint32_t(n), uint32_t(cfg.num_kv_heads), 1}, kHd,
                        {a.p, 9, true, nullptr, modes, sizes});
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_context(const float* taps, int n, cudaStream_t st, std::string& err, bool do_rope) {
        try {
            const int tap_n = (int) cfg.tap_layers.size() * cfg.hidden_size;
            const bool bf16 = (wquant == WeightQuant::kBF16);
            if (do_rope) launch_rope_table(d_meta + 0, n, rt_ctx, st);
            if (!bf16) launch_quant_rows(taps, tap_n, xqc, xdc, n, st);
            const MatSlot* fcm[1] = {&fc_w};
            float* fco[1] = {fcy};
            launch_gemm(fcm, fco, 1, taps, xqc, xdc, n, st);
            launch_rms_quant(fcy, hidden_norm, bf16 ? hctx : nullptr, cfg.hidden_size, cfg.rms_norm_eps,
                             bf16 ? nullptr : xqc, bf16 ? nullptr : xdc, n, st);
            return record_context_kv(n, hctx, xqc, xdc, d_meta + 0, rt_ctx, kc, vc, st, err);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    bool record_block(cudaStream_t st, std::string& err, bool do_rope) {
        try {
            const int B = cfg.block_size;
            const int N = cfg.hidden_size;
            const int I = cfg.intermediate_size;
            const int G = cfg.conv_group_size;
            const int dyn_stride = 2 * cfg.conv_kernel_size * (N / G);
            const int dyn_half = cfg.conv_kernel_size * (N / G);
            const bool bf16 = (wquant == WeightQuant::kBF16);

            if (do_rope) launch_rope_table(d_meta + 8, B, rt_blk, st);

            if (embed_kind == EmbedKind::kDeviceBuf) {
                Df2Args a;
                a.p[0] = tok_embd_dev;
                a.p[1] = d_meta + 24;
                a.p[2] = h;
                a.i64[0] = tok_embd_vocab;
                a.n[0] = (int) tok_embd_type;
                a.n[1] = N;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[3] = {0u, size_t(B) * 4u, size_t(B) * size_t(N) * 4u};
                run_df2("df2_embed_gather", a, st, {grid_div(N, 256), uint32_t(B), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            } else if (embed_kind == EmbedKind::kCallback) {
                embed_fn(d_meta + 24, B, h, st);
            } else if (embed_kind == EmbedKind::kHostFn) {
                Df2Args a;
                a.p[0] = m_anchor_emb;
                a.p[1] = mask_emb_dev;
                a.p[2] = h;
                a.n[0] = N;
                a.n[1] = B;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(N) * 4u, size_t(N) * 4u, size_t(B) * size_t(N) * 4u};
                run_df2("df2_host_embed_fill", a, st, {grid_div(N, 256), 1, 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            } else {
                err = "dflash2_poly: embedding not bound";
                return false;
            }

            launch_rms_quant(h, layers[0].input_norm, xn, N, cfg.rms_norm_eps,
                             bf16 ? nullptr : xqp, bf16 ? nullptr : xdp, B, st);

            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                {
                    const MatSlot* m[1] = {&L.attn_conv_proj};
                    float* y[1] = {dyn};
                    launch_gemm(m, y, 1, xn, xqp, xdp, B, st);
                }
                launch_conv_quant(xn, dyn, dyn_stride, L.attn_conv_base, N, G,
                                  bf16 ? xc : nullptr, bf16 ? nullptr : xqp, bf16 ? nullptr : xdp, B, st);
                {
                    const MatSlot* m[3] = {&L.q_proj, &L.k_proj, &L.v_proj};
                    float* y[3] = {q, k, v};
                    launch_gemm(m, y, 3, xc, xqp, xdp, B, st);
                }
                {
                    Df2Args a;
                    a.p[0] = q;
                    a.p[1] = k;
                    a.p[2] = L.q_norm;
                    a.p[3] = L.k_norm;
                    a.p[4] = rt_blk;
                    a.p[5] = qn;
                    a.p[6] = kblk;
                    a.n[0] = cfg.num_heads;
                    a.n[1] = cfg.num_kv_heads;
                    a.f[0] = cfg.rms_norm_eps;
                    const size_t qb = size_t(B) * size_t(cfg.num_heads) * size_t(kHd) * 4u;
                    const size_t kb = size_t(B) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
                    const gpu::metal::Access modes[7] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                        gpu::metal::Access::W};
                    const size_t sizes[7] = {qb, kb, size_t(kHd) * 4u, size_t(kHd) * 4u,
                                             size_t(B) * 128u * 4u, qb, kb};
                    run_df2("df2_norm_rope_qk", a, st,
                            {uint32_t(B), uint32_t(cfg.num_heads + cfg.num_kv_heads), 1}, kHd,
                            {a.p, 7, true, nullptr, modes, sizes});
                }
                launch_attention(l, st);
                {
                    const MatSlot* m[1] = {&L.o_proj};
                    float* y[1] = {o};
                    launch_gemm(m, y, 1, ao, xqp, xdp, B, st);
                }
                launch_conv_rms_quant(o, dyn + dyn_half, dyn_stride, L.attn_conv_base + 2 * N, h,
                                      L.post_attn_norm, xn, N, G, cfg.rms_norm_eps,
                                      bf16 ? nullptr : xqp, bf16 ? nullptr : xdp, B, st);
                {
                    const MatSlot* m[1] = {&L.mlp_conv_proj};
                    float* y[1] = {dyn};
                    launch_gemm(m, y, 1, xn, xqp, xdp, B, st);
                }
                launch_conv_quant(xn, dyn, dyn_stride, L.mlp_conv_base, N, G,
                                  bf16 ? xc : nullptr, bf16 ? nullptr : xqp, bf16 ? nullptr : xdp, B, st);
                {
                    const MatSlot* m[2] = {&L.gate_proj, &L.up_proj};
                    float* y[2] = {gate, up};
                    launch_gemm(m, y, 2, xc, xqp, xdp, B, st);
                }
                launch_swiglu_quant(gate, up, I, bf16 ? swi : nullptr,
                                    bf16 ? nullptr : xqp, bf16 ? nullptr : xdp, B, st);
                {
                    const MatSlot* m[1] = {&L.down_proj};
                    float* y[1] = {mlp};
                    launch_gemm(m, y, 1, swi, xqp, xdp, B, st);
                }
                const float* next_gamma = (l + 1 < cfg.num_layers) ? layers[(size_t) (l + 1)].input_norm : final_norm;
                float* next_out = (l + 1 < cfg.num_layers) ? xn : fn;
                const bool quant_next = (!bf16) && (l + 1 < cfg.num_layers);
                launch_conv_rms_quant(mlp, dyn + dyn_half, dyn_stride, L.mlp_conv_base + 2 * N, h,
                                      next_gamma, next_out, N, G, cfg.rms_norm_eps,
                                      quant_next ? xqp : nullptr, quant_next ? xdp : nullptr, B, st);
            }

            // ---- LM head + candidate selector over rows 1..ndraft ----
            const float* mask_rows = fn + N;
            if (!bf16) launch_quant_rows(mask_rows, N, xqp, xdp, ndraft, st);
            {
                const MatSlot* m[1] = {&sel_proj_w};
                float* y[1] = {hsel};
                launch_gemm(m, y, 1, mask_rows, xqp, xdp, ndraft, st);
            }

            if (head_type == 0u) {
                gemv_f32(static_cast<const float*>(head_w), mask_rows, logits, N, (int) n_dvocab, (int) n_dvocab,
                         ndraft, st);
            } else if (head_type == 30u) {
                gemv_bf16(static_cast<const uint16_t*>(head_w), mask_rows, logits, N, (int) n_dvocab, (int) n_dvocab,
                          ndraft, st);
            } else {
                kernels::native_quantize_q8_1(mask_rows, xq_head, N, ndraft, st);
                kernels::native_mmvq((int) head_type, head_w, xq_head, logits, N, (int) n_dvocab, ndraft, st);
            }
            if (head_scale != 1.0f) axpy(logits, head_scale, logits, (int) (ndraft * n_dvocab), false, st);

            float* cval = reinterpret_cast<float*>(topscratch);
            int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + (size_t) ndraft * kTopBlocks * kTopK);
            const size_t top_tmp_b = size_t(ndraft) * size_t(kTopBlocks) * size_t(kTopK) * 4u;
            {
                Df2Args a;
                a.p[0] = logits;
                a.p[1] = cval;
                a.p[2] = cidx;
                a.n[0] = (int) n_dvocab;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(ndraft) * size_t(n_dvocab) * 4u, top_tmp_b, top_tmp_b};
                run_df2("df2_topk_part", a, st, {uint32_t(ndraft), uint32_t(kTopBlocks), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            }
            {
                Df2Args a;
                a.p[0] = cval;
                a.p[1] = cidx;
                a.p[2] = dvocab;
                a.p[3] = topval;
                a.p[4] = toptok;
                const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                     gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[5] = {top_tmp_b, top_tmp_b, dvocab ? size_t(n_dvocab) * 4u : 0u,
                                         size_t(ndraft) * size_t(kTopK) * 4u, size_t(ndraft) * size_t(kTopK) * 4u};
                run_df2("df2_topk_merge", a, st, {uint32_t(ndraft), 1, 1}, 256,
                        {a.p, 5, true, nullptr, modes, sizes});
            }
            {
                Df2Args a;
                a.p[0] = hsel;
                a.p[1] = topval;
                a.p[2] = toptok;
                a.p[3] = pred_cb;
                a.p[4] = succ_cb;
                a.p[5] = d_meta + 16;
                a.p[6] = out_tok;
                a.p[7] = out_prob;
                a.i64[0] = cfg.vocab_size;
                a.n[0] = cfg.selector_rank;
                a.n[1] = ndraft;
                a.f[0] = cfg.output_multiplier;
                a.f[1] = cfg.logit_softcap;
                const size_t cb_b = cb_q4 ? size_t(cfg.vocab_size) * size_t(cfg.selector_rank >> 5) * 18u
                                          : size_t(cfg.vocab_size) * size_t(cfg.selector_rank) * 2u;
                const gpu::metal::Access modes[8] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[8] = {
                    size_t(ndraft) * size_t(cfg.selector_rank) * 4u,
                    size_t(ndraft) * size_t(kTopK) * 4u,
                    size_t(ndraft) * size_t(kTopK) * 4u,
                    cb_b, cb_b, 4u, 64u, 64u};
                run_df2(cb_q4 ? "df2_select_q4" : "df2_select_bf16", a, st, {1, 1, 1}, 256,
                        {a.p, 8, true, nullptr, modes, sizes});
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_round(const float* taps, int n_new, cudaStream_t st, std::string& err) {
        launch_copy_meta(st);
        if (n_new > 0) {
            launch_rope_table(d_meta, 2 * kMaxRows, rt_ctx, st);
            if (!record_context(taps, n_new, st, err, false)) return false;
            return record_block(st, err, false);
        } else {
            launch_rope_table(d_meta + 8, cfg.block_size, rt_blk, st);
            return record_block(st, err, false);
        }
    }

    bool capture_graph(int n_new, const float* taps, std::string& err) {
        if (exec[n_new]) return true;
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture failed";
            return false;
        }
        const bool ok = record_round(taps, n_new, cs, err);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec[n_new], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec[n_new], cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool ensure_ctx_batch() {
        if (ctx_batch) return true;
        auto* cb = new CtxBatch();
        constexpr int B = CtxBatch::kB;
        const size_t N = (size_t) cfg.hidden_size;
        const size_t tap_n = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        auto dev = [&](auto** p, size_t cnt) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            return cudaMalloc((void**) p, cnt * sizeof(T)) == cudaSuccess;
        };
        const bool ok = dev(&cb->pos, B) && dev(&cb->rt, (size_t) B * 128) &&
                        dev(&cb->xqc, (size_t) B * tap_n + 4096) && dev(&cb->xdc, (size_t) B * (tap_n / 32) + 64) &&
                        dev(&cb->fcy, (size_t) B * N) && dev(&cb->hctx, (size_t) B * N) &&
                        dev(&cb->kc, (size_t) B * cfg.num_kv_heads * kHd) &&
                        dev(&cb->vc, (size_t) B * cfg.num_kv_heads * kHd);
        if (!ok) {
            ctx_batch = cb;
            free_ctx_batch();
            return false;
        }
        ctx_batch = cb;
        return true;
    }
};

// ============================================================================
// Public DFlash2Drafter implementation
// ============================================================================

DFlash2Drafter::DFlash2Drafter() : impl_(new Impl()) {}
DFlash2Drafter::~DFlash2Drafter() { delete impl_; }

bool DFlash2Drafter::validate_taps(int target_n_layer, std::string& err) const {
    if (!impl_ || impl_->cfg.tap_layers.empty()) {
        err = "dflash2_poly: tap_layers is empty";
        return false;
    }
    for (size_t i = 0; i < impl_->cfg.tap_layers.size(); ++i) {
        const int t = impl_->cfg.tap_layers[i];
        if (t < 0 || (target_n_layer > 0 && t >= target_n_layer)) {
            err = "dflash2_poly: tap layer " + std::to_string(t) + " out of range [0, " +
                  std::to_string(target_n_layer) + ")";
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (impl_->cfg.tap_layers[j] == t) {
                err = "dflash2_poly: duplicate tap layer " + std::to_string(t);
                return false;
            }
        }
    }
    return true;
}

bool DFlash2Drafter::load(const std::string& path, int device, std::string& err, const LoadOptions& opts) {
    impl_->release_all();
    namespace fs = std::filesystem;
    std::string cfg_path, st_path;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        cfg_path = (fs::path(path) / "config.json").string();
        st_path = (fs::path(path) / "model.safetensors").string();
    } else {
        st_path = path;
        cfg_path = (fs::path(path).parent_path() / "config.json").string();
    }

    std::string cfg_text;
    {
        std::ifstream f(cfg_path, std::ios::binary);
        if (!f) {
            err = "dflash2_poly: cannot open " + cfg_path;
            return false;
        }
        cfg_text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    JsonVal jcfg;
    std::string jerr;
    if (!JsonParser(cfg_text).parse(jcfg, jerr) || jcfg.type != JsonVal::kObj) {
        err = "dflash2_poly: malformed " + cfg_path + " (" + jerr + ")";
        return false;
    }

    Config& C = impl_->cfg;
    C = Config{};
    auto get_i = [&](const JsonVal& obj, const char* k, int def) -> int {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? (int) v->i64 : def;
    };
    auto get_i64 = [&](const JsonVal& obj, const char* k, int64_t def) -> int64_t {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? v->i64 : def;
    };
    auto get_f = [&](const JsonVal& obj, const char* k, float def) -> float {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? (float) v->num : def;
    };
    auto get_b = [&](const JsonVal& obj, const char* k, bool def) -> bool {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kBool) ? v->b : def;
    };

    C.hidden_size = get_i(jcfg, "hidden_size", 0);
    C.num_layers = get_i(jcfg, "num_hidden_layers", 0);
    C.num_heads = get_i(jcfg, "num_attention_heads", 0);
    C.num_kv_heads = get_i(jcfg, "num_key_value_heads", 0);
    C.head_dim = get_i(jcfg, "head_dim", 128);
    C.intermediate_size = get_i(jcfg, "intermediate_size", 0);
    C.vocab_size = get_i64(jcfg, "draft_vocab_size", get_i64(jcfg, "vocab_size", 0));
    C.block_size = get_i(jcfg, "block_size", 8);
    C.sliding_window = get_i(jcfg, "sliding_window", 2048);
    C.use_sliding_window = get_b(jcfg, "use_sliding_window", true);
    C.is_causal = get_b(jcfg, "is_causal", false);
    C.use_gemma_norm = get_b(jcfg, "use_gemma_norm", false);
    C.rms_norm_eps = get_f(jcfg, "rms_norm_eps", 1e-6f);
    C.rope_theta = get_f(jcfg, "rope_theta", 10000.0f);
    if (const JsonVal* rs = jcfg.get("rope_scaling")) C.rope_theta = get_f(*rs, "rope_theta", C.rope_theta);
    if (const JsonVal* rp = jcfg.get("rope_parameters")) C.rope_theta = get_f(*rp, "rope_theta", C.rope_theta);

    const JsonVal* dc = jcfg.get("dflash_config");
    if (!dc || dc->type != JsonVal::kObj) {
        err = "dflash2_poly: config.json missing dflash_config object";
        return false;
    }
    C.block_size = get_i(*dc, "block_size", C.block_size);
    C.mask_token_id = get_i(*dc, "mask_token_id", -1);
    C.conv_kernel_size = get_i(*dc, "conv_kernel_size", 2);
    C.conv_group_size = get_i(*dc, "conv_group_size", 16);
    C.selector_rank = get_i(*dc, "selector_rank", 256);
    C.selector_top_k = get_i(*dc, "selector_top_k", 16);
    C.output_multiplier = get_f(*dc, "output_multiplier", 1.0f);
    C.logit_softcap = get_f(*dc, "final_logit_softcapping", 0.0f);
    if (const JsonVal* tl = dc->get("target_layer_ids"); tl && tl->type == JsonVal::kArr) {
        for (const auto& x : tl->arr) {
            if (x.type != JsonVal::kNum) {
                err = "dflash2_poly: non-numeric entry in target_layer_ids";
                return false;
            }
            C.tap_layers.push_back((int) x.i64);
        }
    }

    if (!validate_taps(opts.target_n_layer, err)) return false;
    if (opts.target_n_embd > 0 && C.hidden_size != opts.target_n_embd) {
        err = "dflash2_poly: hidden_size " + std::to_string(C.hidden_size) + " != target n_embd " +
              std::to_string(opts.target_n_embd);
        return false;
    }
    if (opts.target_n_vocab > 0 && C.vocab_size > opts.target_n_vocab) {
        err = "dflash2_poly: draft vocab " + std::to_string(C.vocab_size) + " > target n_vocab " +
              std::to_string(opts.target_n_vocab);
        return false;
    }
    if (C.hidden_size <= 0 || C.hidden_size % 512 != 0 || C.hidden_size > 3072 ||
        C.intermediate_size <= 0 || C.intermediate_size % 512 != 0 ||
        C.num_layers < 1 || C.num_layers > 8 || C.head_dim != kHd ||
        C.num_kv_heads < 1 || C.num_kv_heads > 16 || C.num_heads < C.num_kv_heads ||
        C.num_heads % C.num_kv_heads != 0 || ((C.num_heads / C.num_kv_heads) % 4) != 0 ||
        C.block_size < 2 || C.block_size > kMaxRows || C.conv_kernel_size != 2 ||
        C.conv_group_size <= 0 || C.hidden_size % C.conv_group_size != 0 ||
        ((2 * C.conv_kernel_size * (C.hidden_size / C.conv_group_size)) % 16) != 0 ||
        C.selector_rank != 256 || C.selector_top_k != kTopK ||
        (C.use_sliding_window && (C.sliding_window < C.block_size || C.sliding_window + 16 > kRing)) ||
        C.vocab_size <= 0 || C.mask_token_id < 0 || C.mask_token_id >= C.vocab_size) {
        err = "dflash2_poly: unsupported drafter geometry in " + cfg_path;
        return false;
    }

    WeightQuant wq = opts.quant;
    if (wq == WeightQuant::kAuto) {
        wq = WeightQuant::kQ8_0;
        if (const char* e = std::getenv("STRATA_POLY_DF2_QUANT"); e && *e) {
            if (std::strcmp(e, "bf16") == 0 || std::strcmp(e, "BF16") == 0) wq = WeightQuant::kBF16;
            else if (std::strcmp(e, "q8_0") == 0 || std::strcmp(e, "Q8_0") == 0 || std::strcmp(e, "q8") == 0)
                wq = WeightQuant::kQ8_0;
            else if (std::strcmp(e, "q4_0") == 0 || std::strcmp(e, "Q4_0") == 0 || std::strcmp(e, "q4") == 0)
                wq = WeightQuant::kQ4_0;
        }
    }
    impl_->wquant = wq;
    impl_->cb_q4 = opts.codebook_q4;
    if (const char* e = std::getenv("STRATA_POLY_DF2_CB_Q4"); e && *e) impl_->cb_q4 = (e[0] == '1');

    SafeTensorsFile st;
    if (!st.open(st_path, err)) return false;

    const int N = C.hidden_size;
    const int I = C.intermediate_size;
    const int HQ = C.num_heads * kHd;
    const int KV = C.num_kv_heads * kHd;
    const int TAP_N = (int) C.tap_layers.size() * N;
    const int DYN_R = 2 * C.conv_kernel_size * (N / C.conv_group_size);
    const int R = C.selector_rank;

    struct PlanItem {
        std::string name;
        enum Kind { kMat, kNormF32, kBaseF32, kCodebook } kind;
        int64_t rows = 0, cols = 0;
        size_t dst_off = 0, dst_bytes = 0;
        bool gemma_add1 = false;
    };
    std::vector<PlanItem> plan;
    size_t blob_bytes = 0;
    size_t max_src_bytes = 0;

    auto add_item = [&](const std::string& name, PlanItem::Kind kind, int64_t rows, int64_t cols,
                        bool gemma_add1 = false) -> bool {
        const SafeTensorsFile::Entry* e = st.find(name);
        if (!e) {
            err = "dflash2_poly: missing tensor '" + name + "' in " + st_path;
            return false;
        }
        if (e->dtype != "BF16" && e->dtype != "F32") {
            err = "dflash2_poly: tensor '" + name + "' has unsupported dtype " + e->dtype;
            return false;
        }
        if (e->elements() != rows * cols) {
            err = "dflash2_poly: tensor '" + name + "' element count mismatch (got " + std::to_string(e->elements()) +
                  ", expected " + std::to_string(rows * cols) + ")";
            return false;
        }
        const size_t src_b = (size_t) (e->end - e->begin);
        max_src_bytes = std::max(max_src_bytes, src_b);

        size_t dst_b = 0;
        if (kind == PlanItem::kMat) {
            if (wq == WeightQuant::kBF16) dst_b = (size_t) rows * (size_t) cols * 2u;
            else if (wq == WeightQuant::kQ8_0) dst_b = (size_t) rows * (size_t) (cols / 32) * 34u;
            else dst_b = (size_t) rows * (size_t) (cols / 32) * 18u;
        } else if (kind == PlanItem::kNormF32 || kind == PlanItem::kBaseF32) {
            dst_b = (size_t) rows * (size_t) cols * 4u;
        } else {
            dst_b = impl_->cb_q4 ? ((size_t) rows * (size_t) (cols / 32) * 18u) : ((size_t) rows * (size_t) cols * 2u);
        }
        blob_bytes = align256(blob_bytes);
        plan.push_back(PlanItem{name, kind, rows, cols, blob_bytes, dst_b, gemma_add1});
        blob_bytes += dst_b;
        return true;
    };

    const bool gn = C.use_gemma_norm;
    if (!add_item("fc.weight", PlanItem::kMat, N, TAP_N)) return false;
    if (!add_item("hidden_norm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
    if (!add_item("norm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
    if (!add_item("candidate_selector.hidden_projection.weight", PlanItem::kMat, R, N)) return false;
    if (!add_item("candidate_selector.predecessor_codebook", PlanItem::kCodebook, C.vocab_size, R)) return false;
    if (!add_item("candidate_selector.successor_codebook", PlanItem::kCodebook, C.vocab_size, R)) return false;

    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        if (!add_item(p + "input_layernorm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
        if (!add_item(p + "post_attention_layernorm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
        if (!add_item(p + "self_attn.q_norm.weight", PlanItem::kNormF32, 1, kHd, gn)) return false;
        if (!add_item(p + "self_attn.k_norm.weight", PlanItem::kNormF32, 1, kHd, gn)) return false;
        if (!add_item(p + "attention_conv.base_kernel", PlanItem::kBaseF32, 4, N)) return false;
        if (!add_item(p + "mlp_conv.base_kernel", PlanItem::kBaseF32, 4, N)) return false;
        if (!add_item(p + "attention_conv.kernel_projection.weight", PlanItem::kMat, DYN_R, N)) return false;
        if (!add_item(p + "mlp_conv.kernel_projection.weight", PlanItem::kMat, DYN_R, N)) return false;
        if (!add_item(p + "self_attn.q_proj.weight", PlanItem::kMat, HQ, N)) return false;
        if (!add_item(p + "self_attn.k_proj.weight", PlanItem::kMat, KV, N)) return false;
        if (!add_item(p + "self_attn.v_proj.weight", PlanItem::kMat, KV, N)) return false;
        if (!add_item(p + "self_attn.o_proj.weight", PlanItem::kMat, N, HQ)) return false;
        if (!add_item(p + "mlp.gate_proj.weight", PlanItem::kMat, I, N)) return false;
        if (!add_item(p + "mlp.up_proj.weight", PlanItem::kMat, I, N)) return false;
        if (!add_item(p + "mlp.down_proj.weight", PlanItem::kMat, N, I)) return false;
    }
    blob_bytes = align256(blob_bytes);

    impl_->device = device;
    if (cudaStreamCreate(&impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: failed creating Metal stream";
        impl_->release_all();
        return false;
    }
    if (const char* e = std::getenv("STRATA_POLY_DF2_TIMING"); e && e[0] == '1') {
        impl_->timing = true;
        cudaEventCreate(&impl_->ev_a);
        cudaEventCreate(&impl_->ev_b);
    }

    if (cudaMalloc((void**) &impl_->blob, blob_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating " + std::to_string(blob_bytes >> 20) + " MiB weight arena";
        impl_->release_all();
        return false;
    }
    impl_->vram += blob_bytes;

    uint8_t* tmp_dev = nullptr;
    if (cudaMalloc((void**) &tmp_dev, max_src_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating upload staging buffer";
        impl_->release_all();
        return false;
    }
    struct TmpGuard {
        uint8_t* p;
        ~TmpGuard() { if (p) cudaFree(p); }
    } tmp_guard{tmp_dev};

    std::ifstream sf(st_path, std::ios::binary);
    if (!sf) {
        err = "dflash2_poly: cannot reopen " + st_path;
        impl_->release_all();
        return false;
    }
    std::vector<uint8_t> hbuf;
    std::unordered_map<std::string, size_t> slot_off;
    try {
        for (const PlanItem& item : plan) {
            const SafeTensorsFile::Entry* e = st.find(item.name);
            if (!st.read_into(sf, *e, hbuf, err)) {
                impl_->release_all();
                return false;
            }
            const int64_t nel = item.rows * item.cols;
            uint8_t* dst = impl_->blob + item.dst_off;
            slot_off[item.name] = item.dst_off;

            if (item.kind == PlanItem::kNormF32 || item.kind == PlanItem::kBaseF32) {
                if (e->dtype == "F32") {
                    if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                    if (item.gemma_add1) {
                        Df2Args a;
                        a.p[0] = dst;
                        a.i64[0] = nel;
                        a.f[0] = 1.0f;
                        const gpu::metal::Access m[1] = {gpu::metal::Access::RW};
                        const size_t sz[1] = {size_t(nel) * 4u};
                        run_df2("df2_add_const_f32", a, impl_->cs, {grid_div(nel, 256), 1, 1}, 256,
                                {a.p, 1, true, nullptr, m, sz});
                    }
                } else {
                    if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                    Df2Args a;
                    a.p[0] = tmp_dev;
                    a.p[1] = dst;
                    a.i64[0] = nel;
                    a.f[0] = item.gemma_add1 ? 1.0f : 0.0f;
                    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                    const size_t sz[2] = {hbuf.size(), size_t(nel) * 4u};
                    run_df2("df2_bf16_to_f32", a, impl_->cs, {grid_div(nel, 256), 1, 1}, 256,
                            {a.p, 2, true, nullptr, m, sz});
                    cudaStreamSynchronize(impl_->cs);
                }
            } else if (item.kind == PlanItem::kCodebook) {
                if (e->dtype != "BF16") {
                    err = "dflash2_poly: codebook '" + item.name + "' must be BF16";
                    impl_->release_all();
                    return false;
                }
                if (!impl_->cb_q4) {
                    if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                } else {
                    if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                    const int64_t nblk = nel / 32;
                    Df2Args a;
                    a.p[0] = tmp_dev;
                    a.p[1] = dst;
                    a.i64[0] = nblk;
                    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                    const size_t sz[2] = {hbuf.size(), size_t(nblk) * 18u};
                    run_df2("df2_bf16_to_q4_cb", a, impl_->cs, {grid_div(nblk, 256), 1, 1}, 256,
                            {a.p, 2, true, nullptr, m, sz});
                    cudaStreamSynchronize(impl_->cs);
                }
            } else {
                if (e->dtype != "BF16") {
                    err = "dflash2_poly: matrix '" + item.name + "' must be BF16";
                    impl_->release_all();
                    return false;
                }
                if (wq == WeightQuant::kBF16) {
                    if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                } else {
                    if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                    const int64_t nblk = nel / 32;
                    Df2Args a;
                    a.p[0] = tmp_dev;
                    a.p[1] = dst;
                    const size_t q_bytes = (wq == WeightQuant::kQ8_0) ? size_t(nel) : size_t(nel / 2);
                    a.p[2] = dst + q_bytes;
                    a.i64[0] = nblk;
                    const gpu::metal::Access m[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                    const size_t sz[3] = {hbuf.size(), q_bytes, size_t(nblk) * 2u};
                    run_df2(wq == WeightQuant::kQ8_0 ? "df2_bf16_to_q8_row" : "df2_bf16_to_q4_row",
                            a, impl_->cs, {grid_div(nblk, 256), 1, 1}, 256, {a.p, 3, true, nullptr, m, sz});
                    cudaStreamSynchronize(impl_->cs);
                }
            }
        }
        cudaStreamSynchronize(impl_->cs);
    } catch (const std::exception& ex) {
        err = std::string("dflash2_poly: Metal conversion failed: ") + ex.what();
        impl_->release_all();
        return false;
    }

    auto mat_slot = [&](const std::string& name, int rows, int cols) {
        return Impl::MatSlot{slot_off.at(name), rows, cols, wq};
    };
    auto f32_ptr = [&](const std::string& name) -> const float* {
        return reinterpret_cast<const float*>(impl_->blob + slot_off.at(name));
    };

    impl_->fc_w = mat_slot("fc.weight", N, TAP_N);
    impl_->sel_proj_w = mat_slot("candidate_selector.hidden_projection.weight", R, N);
    impl_->hidden_norm = f32_ptr("hidden_norm.weight");
    impl_->final_norm = f32_ptr("norm.weight");
    impl_->pred_cb = reinterpret_cast<const uint16_t*>(impl_->blob + slot_off.at("candidate_selector.predecessor_codebook"));
    impl_->succ_cb = reinterpret_cast<const uint16_t*>(impl_->blob + slot_off.at("candidate_selector.successor_codebook"));

    impl_->layers.resize((size_t) C.num_layers);
    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Impl::LayerWeights& L = impl_->layers[(size_t) l];
        L.input_norm = f32_ptr(p + "input_layernorm.weight");
        L.post_attn_norm = f32_ptr(p + "post_attention_layernorm.weight");
        L.q_norm = f32_ptr(p + "self_attn.q_norm.weight");
        L.k_norm = f32_ptr(p + "self_attn.k_norm.weight");
        L.attn_conv_base = f32_ptr(p + "attention_conv.base_kernel");
        L.mlp_conv_base = f32_ptr(p + "mlp_conv.base_kernel");
        L.attn_conv_proj = mat_slot(p + "attention_conv.kernel_projection.weight", DYN_R, N);
        L.mlp_conv_proj = mat_slot(p + "mlp_conv.kernel_projection.weight", DYN_R, N);
        L.q_proj = mat_slot(p + "self_attn.q_proj.weight", HQ, N);
        L.k_proj = mat_slot(p + "self_attn.k_proj.weight", KV, N);
        L.v_proj = mat_slot(p + "self_attn.v_proj.weight", KV, N);
        L.o_proj = mat_slot(p + "self_attn.o_proj.weight", N, HQ);
        L.gate_proj = mat_slot(p + "mlp.gate_proj.weight", I, N);
        L.up_proj = mat_slot(p + "mlp.up_proj.weight", I, N);
        L.down_proj = mat_slot(p + "mlp.down_proj.weight", N, I);
    }

    auto dev_alloc = [&](auto** p, size_t cnt) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, cnt * sizeof(T)) != cudaSuccess) return false;
        impl_->vram += cnt * sizeof(T);
        return true;
    };
    const size_t B = kMaxRows;
    const size_t max_k_act = std::max<size_t>({(size_t) TAP_N, (size_t) I, (size_t) HQ, (size_t) N});
    const int n_tiles = C.num_kv_heads * ((C.num_heads / C.num_kv_heads) / 4);

    bool ok = dev_alloc(&impl_->d_meta, 32) &&
              dev_alloc(&impl_->xq_head, kernels::native_q8_1_bytes(N, kMaxRows) + 4096) &&
              dev_alloc(&impl_->xqp, B * max_k_act + 4096) &&
              dev_alloc(&impl_->xdp, B * (max_k_act / 32) + 64) &&
              dev_alloc(&impl_->xqc, B * (size_t) TAP_N + 4096) &&
              dev_alloc(&impl_->xdc, B * ((size_t) TAP_N / 32) + 64) &&
              dev_alloc(&impl_->rt_ctx, 2 * B * 128) &&
              dev_alloc(&impl_->rope_inv_hi, 64) &&
              dev_alloc(&impl_->rope_inv_lo, 64) &&
              dev_alloc(&impl_->fcy, B * N) &&
              dev_alloc(&impl_->hctx, B * N) &&
              dev_alloc(&impl_->kc, B * KV) &&
              dev_alloc(&impl_->vc, B * KV) &&
              dev_alloc(&impl_->h, B * N) &&
              dev_alloc(&impl_->xn, B * N) &&
              dev_alloc(&impl_->xc, B * N) &&
              dev_alloc(&impl_->dyn, B * DYN_R) &&
              dev_alloc(&impl_->q, B * HQ) &&
              dev_alloc(&impl_->qn, B * HQ) &&
              dev_alloc(&impl_->k, B * KV) &&
              dev_alloc(&impl_->v, B * KV) &&
              dev_alloc(&impl_->kblk, B * KV) &&
              dev_alloc(&impl_->ao, B * HQ) &&
              dev_alloc(&impl_->o, B * N) &&
              dev_alloc(&impl_->gate, B * I) &&
              dev_alloc(&impl_->up, B * I) &&
              dev_alloc(&impl_->swi, B * I) &&
              dev_alloc(&impl_->mlp, B * N) &&
              dev_alloc(&impl_->part, (size_t) kMaxAttnChunks * (size_t) n_tiles * 32 * 130) &&
              dev_alloc(&impl_->fn, B * N) &&
              dev_alloc(&impl_->topval, (size_t) kMaxDrafts * kTopK) &&
              dev_alloc(&impl_->toptok, (size_t) kMaxDrafts * kTopK) &&
              dev_alloc(&impl_->hsel, (size_t) kMaxDrafts * R) &&
              dev_alloc(&impl_->topscratch, (size_t) kMaxDrafts * kTopBlocks * kTopK * 2) &&
              dev_alloc(&impl_->landing, B * (size_t) TAP_N) &&
              dev_alloc(&impl_->tag, (size_t) kRing);
    for (int l = 0; ok && l < C.num_layers; ++l) {
        ok = dev_alloc(&impl_->kring[l], (size_t) kRing * C.num_kv_heads * kHd) &&
             dev_alloc(&impl_->vring[l], (size_t) kRing * C.num_kv_heads * kHd);
    }
    if (!ok) {
        err = "dflash2_poly: failed allocating scratch/ring buffers on Metal";
        impl_->release_all();
        return false;
    }

    void *hd = nullptr, *dd = nullptr;
    if (!alloc_mapped(32 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped meta allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_meta = static_cast<int32_t*>(hd);
    impl_->m_meta = static_cast<int32_t*>(dd);
    if (!alloc_mapped(64 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped output allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_out = static_cast<int32_t*>(hd);
    impl_->out_tok = static_cast<int32_t*>(dd);
    impl_->out_prob = reinterpret_cast<float*>(dd) + 16;

    impl_->rt_blk = impl_->rt_ctx + B * 128;
    impl_->ndraft = C.block_size - 1;

    cudaMemset(impl_->rt_ctx, 0, 2 * B * 128 * sizeof(float));
    cudaMemset(impl_->tag, 0xff, (size_t) kRing * sizeof(int64_t));
    cudaMemset(impl_->xqp, 0, B * max_k_act + 4096);
    cudaMemset(impl_->xdp, 0, (B * (max_k_act / 32) + 64) * sizeof(float));
    cudaMemset(impl_->xqc, 0, B * (size_t) TAP_N + 4096);
    cudaMemset(impl_->xdc, 0, (B * ((size_t) TAP_N / 32) + 64) * sizeof(float));
    for (int l = 0; l < C.num_layers; ++l) {
        cudaMemset(impl_->kring[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(float));
        cudaMemset(impl_->vring[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(float));
    }

    float inv_hi[64], inv_lo[64];
    for (int i = 0; i < 64; ++i) {
        const double inv = std::pow((double) C.rope_theta, -(double) (2 * i) / (double) kHd);
        inv_hi[i] = (float) inv;
        inv_lo[i] = (float) (inv - (double) inv_hi[i]);
    }
    cudaMemcpy(impl_->rope_inv_hi, inv_hi, sizeof(inv_hi), cudaMemcpyHostToDevice);
    cudaMemcpy(impl_->rope_inv_lo, inv_lo, sizeof(inv_lo), cudaMemcpyHostToDevice);
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: init sync failed";
        impl_->release_all();
        return false;
    }

    impl_->loaded = true;
    return true;
}

bool DFlash2Drafter::bind_device_embed(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_device_embed()";
        return false;
    }
    if (!tok_embd_dev || n_vocab < impl_->cfg.vocab_size) {
        err = "dflash2_poly: invalid device token_embd pointer or vocab size";
        return false;
    }
    switch (tok_type) {
    case 0u: case 1u: case 2u: case 6u: case 8u:
    case 12u: case 13u: case 14u: case 20u: case 23u: case 30u:
        break;
    default:
        err = "dflash2_poly: unsupported device token_embd GGUF type " + std::to_string(tok_type);
        return false;
    }
    impl_->drop_graphs();
    impl_->embed_kind = Impl::EmbedKind::kDeviceBuf;
    impl_->tok_embd_dev = tok_embd_dev;
    impl_->tok_embd_type = tok_type;
    impl_->tok_embd_vocab = n_vocab;
    impl_->embed_fn = nullptr;
    impl_->host_embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_embed_fn(EmbedFn fn, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_embed_fn()";
        return false;
    }
    if (!fn) {
        err = "dflash2_poly: empty EmbedFn";
        return false;
    }
    impl_->drop_graphs();
    impl_->embed_kind = Impl::EmbedKind::kCallback;
    impl_->embed_fn = std::move(fn);
    impl_->host_embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_host_embed(HostEmbedFn fn, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_host_embed()";
        return false;
    }
    if (!fn) {
        err = "dflash2_poly: empty HostEmbedFn";
        return false;
    }
    impl_->drop_graphs();
    const size_t N = (size_t) impl_->cfg.hidden_size;
    if (!impl_->mask_emb_dev) {
        if (cudaMalloc((void**) &impl_->mask_emb_dev, N * sizeof(float)) != cudaSuccess) {
            err = "dflash2_poly: failed allocating mask embedding buffer";
            return false;
        }
        impl_->vram += N * sizeof(float);
    }
    if (!impl_->h_anchor_emb) {
        void *hd = nullptr, *dd = nullptr;
        if (!alloc_mapped(N * sizeof(float), &hd, &dd)) {
            err = "dflash2_poly: failed allocating mapped anchor embedding buffer";
            return false;
        }
        impl_->h_anchor_emb = static_cast<float*>(hd);
        impl_->m_anchor_emb = static_cast<float*>(dd);
    }
    std::vector<float> mask_row(N);
    fn(impl_->cfg.mask_token_id, mask_row.data());
    if (cudaMemcpy(impl_->mask_emb_dev, mask_row.data(), N * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash2_poly: failed uploading mask token embedding";
        return false;
    }
    impl_->embed_kind = Impl::EmbedKind::kHostFn;
    impl_->host_embed_fn = std::move(fn);
    impl_->embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows,
                               const std::vector<int32_t>& draft_vocab, std::string& err, float head_scale) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_head()";
        return false;
    }
    if (!head_w_dev || head_rows <= 0) {
        err = "dflash2_poly: invalid head_w_dev or head_rows";
        return false;
    }
    if (head_type != 0u && head_type != 30u && !kernels::native_mmvq_supported((int) head_type)) {
        err = "dflash2_poly: unsupported head GGUF type " + std::to_string(head_type);
        return false;
    }

    impl_->drop_graphs();
    if (impl_->dvocab) { cudaFree(impl_->dvocab); impl_->dvocab = nullptr; }
    if (impl_->dhead) { cudaFree(impl_->dhead); impl_->dhead = nullptr; }
    if (impl_->logits) { cudaFree(impl_->logits); impl_->logits = nullptr; }

    const int N = impl_->cfg.hidden_size;
    const void* active_head = head_w_dev;
    int64_t active_rows = head_rows;

    if (!draft_vocab.empty()) {
        const size_t row_bytes = (head_type == 0u)    ? ((size_t) N * 4u)
                                 : (head_type == 30u) ? ((size_t) N * 2u)
                                                      : kernels::native_mmvq_weight_bytes((int) head_type, N, 1);
        for (int32_t id : draft_vocab) {
            if (id < 0 || id >= head_rows) {
                err = "dflash2_poly: draft_vocab id out of range";
                return false;
            }
        }
        const size_t dv_bytes = draft_vocab.size() * sizeof(int32_t);
        const size_t dh_bytes = draft_vocab.size() * row_bytes;
        if (cudaMalloc((void**) &impl_->dvocab, dv_bytes) != cudaSuccess ||
            cudaMalloc((void**) &impl_->dhead, dh_bytes) != cudaSuccess) {
            if (impl_->dvocab) { cudaFree(impl_->dvocab); impl_->dvocab = nullptr; }
            if (impl_->dhead) { cudaFree(impl_->dhead); impl_->dhead = nullptr; }
            err = "dflash2_poly: draft head subset does not fit in VRAM";
            return false;
        }
        cudaMemcpy(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice);
        try {
            Df2Args a;
            a.p[0] = head_w_dev;
            a.p[1] = impl_->dvocab;
            a.p[2] = impl_->dhead;
            a.i64[0] = (int64_t) row_bytes;
            a.i64[1] = (int64_t) draft_vocab.size();
            const gpu::metal::Access m[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sz[3] = {0u, dv_bytes, dh_bytes};
            run_df2("df2_gather_rows", a, impl_->cs, {uint32_t(draft_vocab.size()), 1, 1}, 256,
                    {a.p, 3, true, nullptr, m, sz});
            cudaStreamSynchronize(impl_->cs);
        } catch (const std::exception& ex) {
            err = std::string("dflash2_poly: draft head gather failed: ") + ex.what();
            return false;
        }
        impl_->vram += dv_bytes + dh_bytes;
        active_head = impl_->dhead;
        active_rows = (int64_t) draft_vocab.size();
    }

    if ((active_rows + kTopBlocks - 1) / kTopBlocks > kTopChunkMax) {
        err = "dflash2_poly: head_rows exceeds top-k capacity";
        return false;
    }
    const size_t logits_bytes = (size_t) kMaxDrafts * (size_t) active_rows * sizeof(float);
    if (cudaMalloc((void**) &impl_->logits, logits_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating draft logits buffer";
        return false;
    }
    impl_->vram += logits_bytes;
    impl_->head_w = active_head;
    impl_->head_type = head_type;
    impl_->n_dvocab = active_rows;
    impl_->head_scale = head_scale;
    impl_->bound_head = true;
    return true;
}

void DFlash2Drafter::reset() {
    if (!impl_->loaded) return;
    if (impl_->ctx_pending) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->ctx_pending = false;
    }
    ++impl_->epoch;
    if (impl_->epoch == 0) {
        cudaMemsetAsync(impl_->tag, 0xff, (size_t) kRing * sizeof(int64_t), impl_->cs);
        cudaStreamSynchronize(impl_->cs);
        impl_->epoch = 1;
    }
}

bool DFlash2Drafter::context_wait(std::string& err) {
    if (!impl_->ctx_pending) return true;
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context_wait: ") + cudaGetErrorString(cudaGetLastError());
        impl_->ctx_pending = false;
        return false;
    }
    impl_->ctx_pending = false;
    return true;
}

bool DFlash2Drafter::context_async(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    if (n <= 0) return true;
    if (pos0 < 0) { err = "dflash2_poly: negative pos0"; return false; }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (n > kMaxRows) {
        err = "dflash2_poly: context_async supports at most 8 rows";
        return false;
    }
    if (!context_wait(err)) return false;
    for (int i = 0; i < (int) n; ++i) impl_->h_meta[i] = (int32_t) (pos0 + i);
    impl_->h_meta[18] = impl_->epoch;
    impl_->launch_copy_meta(impl_->cs);
    if (!impl_->record_context(taps_dev, (int) n, impl_->cs, err, true)) return false;
    impl_->ctx_pending = true;
    return true;
}

bool DFlash2Drafter::context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    if (n <= 0) return true;
    if (pos0 < 0) { err = "dflash2_poly: negative pos0"; return false; }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (!context_wait(err)) return false;
    const Clock::time_point t0 = Clock::now();
    const int N = impl_->cfg.hidden_size;
    const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16);

    if (impl_->cfg.use_sliding_window && n > impl_->cfg.sliding_window) {
        const int64_t skip = n - impl_->cfg.sliding_window;
        taps_dev += skip * (int64_t) tap_n;
        pos0 += skip;
        n -= skip;
    }

    impl_->h_meta[18] = impl_->epoch;
    impl_->launch_copy_meta(impl_->cs);

    if (n > kMaxRows && impl_->ensure_ctx_batch()) {
        auto* cb = impl_->ctx_batch;
        constexpr int kB = Impl::CtxBatch::kB;
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kB, n - off);
            const float* src = taps_dev + off * (int64_t) tap_n;
            {
                Df2Args a;
                a.p[0] = cb->pos;
                a.n[0] = (int32_t) (pos0 + off);
                a.n[1] = m;
                const gpu::metal::Access md[1] = {gpu::metal::Access::W};
                const size_t sz[1] = {size_t(m) * 4u};
                run_df2("df2_iota_pos", a, impl_->cs, {grid_div(m, 256), 1, 1}, 256,
                        {a.p, 1, true, nullptr, md, sz});
            }
            impl_->launch_rope_table(cb->pos, m, cb->rt, impl_->cs);
            if (!bf16) impl_->launch_quant_rows(src, tap_n, cb->xqc, cb->xdc, m, impl_->cs);
            const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
            float* fco[1] = {cb->fcy};
            impl_->launch_gemm(fcm, fco, 1, src, cb->xqc, cb->xdc, m, impl_->cs);
            impl_->launch_rms_quant(cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                    impl_->cfg.rms_norm_eps, bf16 ? nullptr : cb->xqc,
                                    bf16 ? nullptr : cb->xdc, m, impl_->cs);
            if (!impl_->record_context_kv(m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc, impl_->cs,
                                          err))
                return false;
            off += m;
        }
    } else {
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kMaxRows, n - off);
            for (int i = 0; i < m; ++i) impl_->h_meta[i] = (int32_t) (pos0 + off + i);
            impl_->h_meta[18] = impl_->epoch;
            impl_->launch_copy_meta(impl_->cs);
            if (!impl_->record_context(taps_dev + off * (int64_t) tap_n, m, impl_->cs, err, true)) return false;
            if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                err = std::string("dflash2_poly: context sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            off += m;
        }
    }

    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

bool DFlash2Drafter::prepare(const float* taps_dev, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before prepare()";
        return false;
    }
    if (!impl_->graphs_on) return true;
    const Clock::time_point t0 = Clock::now();
    if (impl_->graph_taps != taps_dev) {
        impl_->drop_graphs();
        impl_->graph_taps = taps_dev;
    }
    for (int n = 0; n <= kMaxRows; ++n) {
        if (!impl_->capture_graph(n, taps_dev, err)) return false;
    }
    ms_capture += ms_since(t0);
    return true;
}

bool DFlash2Drafter::draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before draft()";
        return false;
    }
    if (n_new < 0 || n_new > kMaxRows) {
        err = "dflash2_poly: n_new must be in 0..8";
        return false;
    }
    if (n_new > 0 && taps_dev == nullptr) {
        err = "dflash2_poly: taps_dev is null with n_new > 0";
        return false;
    }
    if (!context_wait(err)) return false;

    impl_->launch_t0 = Clock::now();
    const int64_t s = pos0 + n_new;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && s > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    const int B = impl_->cfg.block_size;

    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[i] = (int32_t) (i < n_new ? (pos0 + i) : pos0);
    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[8 + i] = (int32_t) (s + i);
    impl_->h_meta[16] = anchor;
    impl_->h_meta[17] = (int32_t) s;
    impl_->h_meta[18] = impl_->epoch;
    impl_->h_meta[24] = anchor;
    for (int i = 1; i < kMaxRows; ++i) impl_->h_meta[24 + i] = impl_->cfg.mask_token_id;
    (void) B;

    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor, impl_->h_anchor_emb);
    }

    const bool use_graph = impl_->graphs_on && (n_new == 0 || taps_dev != nullptr);
    if (use_graph) {
        if (n_new > 0 && impl_->graph_taps != taps_dev) {
            impl_->drop_graphs();
            impl_->graph_taps = taps_dev;
        }
        if (!impl_->exec[n_new]) {
            const Clock::time_point tc = Clock::now();
            if (!impl_->capture_graph(n_new, taps_dev, err)) return false;
            ms_capture += ms_since(tc);
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        const cudaError_t le = cudaGraphLaunch(impl_->exec[n_new], impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    } else {
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        if (!impl_->record_round(taps_dev, n_new, impl_->cs, err)) return false;
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    }

    impl_->launched = true;
    return true;
}

bool DFlash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    if (!impl_->launched) {
        err = "dflash2_poly: draft_finish() without draft_launch()";
        return false;
    }
    impl_->launched = false;
    const cudaError_t se = cudaStreamSynchronize(impl_->cs);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: draft sync: ") + cudaGetErrorString(se);
        return false;
    }
    const float* hp = reinterpret_cast<const float*>(impl_->h_out) + 16;
    const int k_max = impl_->cfg.block_size - 1;
    for (int i = 0; i < k_max; ++i) {
        if (i < impl_->ndraft) {
            if (drafts) drafts[i] = impl_->h_out[i];
            if (probs) probs[i] = hp[i];
        } else {
            if (drafts) drafts[i] = 0;
            if (probs) probs[i] = 0.0f;
        }
    }
    if (impl_->timing) {
        float g = 0.0f;
        cudaEventElapsedTime(&g, impl_->ev_a, impl_->ev_b);
        ms_gpu += g;
    }
    ms_draft += ms_since(impl_->launch_t0);
    ++rounds;
    return true;
}

bool DFlash2Drafter::draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts,
                           float* probs, std::string& err) {
    return draft_launch(taps_dev, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

void DFlash2Drafter::set_max_drafts(int n) {
    const int lim = impl_->loaded ? (impl_->cfg.block_size - 1) : kMaxDrafts;
    n = std::max(1, std::min(n, lim));
    if (n == impl_->ndraft) return;
    if (impl_->device >= 0) {
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
    impl_->ndraft = n;
}

int DFlash2Drafter::max_drafts() const { return impl_->ndraft; }

void DFlash2Drafter::set_graphs_enabled(bool on) {
    if (impl_->graphs_on == on) return;
    impl_->graphs_on = on;
    if (!on && impl_->device >= 0) {
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
}

bool DFlash2Drafter::loaded() const { return impl_->loaded; }
bool DFlash2Drafter::bound() const { return impl_->bound_embed && impl_->bound_head; }
const DFlash2Drafter::Config& DFlash2Drafter::config() const { return impl_->cfg; }
DFlash2Drafter::WeightQuant DFlash2Drafter::weight_quant() const { return impl_->wquant; }
const char* DFlash2Drafter::weight_quant_name() const {
    switch (impl_->wquant) {
    case WeightQuant::kBF16: return "BF16";
    case WeightQuant::kQ8_0: return "Q8_0";
    case WeightQuant::kQ4_0: return "Q4_0";
    default: return "auto";
    }
}
bool DFlash2Drafter::codebook_q4() const { return impl_->cb_q4; }
int DFlash2Drafter::device() const { return impl_->device; }
uint64_t DFlash2Drafter::vram_bytes() const { return impl_->vram; }
float* DFlash2Drafter::landing() const { return impl_->landing; }
void* DFlash2Drafter::stream() const { return impl_->cs; }

bool DFlash2Drafter::debug_final_hidden(std::vector<float>& out, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    const size_t cnt = (size_t) impl_->cfg.block_size * (size_t) impl_->cfg.hidden_size;
    out.resize(cnt);
    if (cudaMemcpy(out.data(), impl_->fn, cnt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dflash2_poly: debug_final_hidden memcpy failed";
        return false;
    }
    return true;
}

bool DFlash2Drafter::debug_topk(std::vector<int32_t>& tok, std::vector<float>& val, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    const size_t cnt = (size_t) impl_->ndraft * kTopK;
    tok.resize(cnt);
    val.resize(cnt);
    if (cudaMemcpy(tok.data(), impl_->toptok, cnt * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(val.data(), impl_->topval, cnt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dflash2_poly: debug_topk memcpy failed";
        return false;
    }
    return true;
}

void DFlash2Drafter::tap_hc_mean(const float* hc_streams, float* out, int64_t out_stride, int n_embd, int hc,
                                 int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0 || hc <= 0) return;
    Df2Args a;
    a.p[0] = hc_streams;
    a.p[1] = out;
    a.i64[0] = out_stride;
    a.n[0] = n_embd;
    a.n[1] = hc;
    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[2] = {size_t(rows) * size_t(hc) * size_t(n_embd) * 4u,
                          (size_t(rows - 1) * size_t(out_stride) + size_t(n_embd)) * 4u};
    run_df2("df2_tap_hc_mean", a, stream, {grid_div(n_embd, 256), uint32_t(rows), 1}, 256,
            {a.p, 2, true, nullptr, m, sz});
}

void DFlash2Drafter::tap_copy_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride, int n_embd,
                                   int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    Df2Args a;
    a.p[0] = src;
    a.p[1] = out;
    a.i64[0] = src_stride;
    a.i64[1] = out_stride;
    a.n[0] = n_embd;
    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[2] = {(size_t(rows - 1) * size_t(src_stride) + size_t(n_embd)) * 4u,
                          (size_t(rows - 1) * size_t(out_stride) + size_t(n_embd)) * 4u};
    run_df2("df2_tap_copy_rows", a, stream, {grid_div(n_embd, 256), uint32_t(rows), 1}, 256,
            {a.p, 2, true, nullptr, m, sz});
}

}  // namespace strata::poly
