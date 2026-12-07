// metal/poly_tests/qwen4_parity.cpp - CPU reference parity tests for all Metal Qwen4 kernels + gdn_step_sigmoid.
#include "test_utils.hpp"
#include "qwen4_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace p = strata::poly;
namespace k = strata::kernels;

namespace {

inline float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

int compare_q8_bytes(const Buffer& got_q, const Buffer& ref_q, size_t nbytes, const char* label) {
    auto gv = got_q.read<uint8_t>(nbytes);
    auto rv = ref_q.read<uint8_t>(nbytes);
    int bad = 0;
    for (size_t i = 0; i < nbytes; ++i) {
        if (gv[i] != rv[i]) {
            // Allow 1-LSB rounding difference in int8 code (bytes 4..35 of each 36-byte block) or half sum (bytes 2..3)
            const size_t off = i % 36;
            if (off >= 4 && std::abs(int(int8_t(gv[i])) - int(int8_t(rv[i]))) <= 1) continue;
            ++bad;
        }
    }
    std::printf("%s: %d byte mismatches out of %zu\n", label, bad, nbytes);
    return bad;
}

int test_gr(g::Stream s) {
    int bad = 0;
    const int n_embd = 256, hc = 4, hc_lr = 128, rows = 3;
    const float eps = 1e-6f;
    auto r = values(rows * hc * n_embd, 0.9f);
    auto bo = values(rows * n_embd, 0.5f);
    auto inj = values(rows * hc, 0.7f);
    auto wn = values(hc * n_embd, 0.2f);
    for (auto& v : wn) v += 1.0f;

    // 1) q4_gr_norm_quant
    {
        Buffer dr(r), dwn(wn), dxn(r.size() * 4);
        const size_t qb = k::native_q8_1_bytes(n_embd, rows * hc);
        Buffer dxq(qb), dxq_ref(qb);
        p::q4_gr_norm_quant(dr.as(), dwn.as(), dxn.as(), dxq.ptr, n_embd, hc, rows, eps, s);
        k::native_quantize_q8_1(dxn.as(), dxq_ref.ptr, n_embd * hc, rows, s);
        ck(g::stream_synchronize(s));

        std::vector<float> ref_xn(r.size());
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                double ss = 0;
                const size_t off = size_t(t * hc + c) * n_embd;
                for (int i = 0; i < n_embd; ++i) ss += double(r[off + i]) * r[off + i];
                const float inv = 1.0f / std::sqrt(float(ss / n_embd) + eps);
                for (int i = 0; i < n_embd; ++i) ref_xn[off + i] = r[off + i] * inv * wn[size_t(c) * n_embd + i];
            }
        }
        bad += compare(dxn.read(ref_xn.size()), ref_xn, "q4_gr_norm_quant xn");
        bad += compare_q8_bytes(dxq, dxq_ref, qb, "q4_gr_norm_quant xq");
    }

    // 2) q4_gr_write + q4_gr_write_norm_quant
    {
        Buffer dr1(r), dr2(r), dbo(bo), dinj(inj), dwn(wn), dxn(r.size() * 4);
        const size_t qb = k::native_q8_1_bytes(n_embd, rows * hc);
        Buffer dxq(qb), dxq_ref(qb);
        p::q4_gr_write(dr1.as(), dbo.as(), dinj.as(), n_embd, hc, rows, s);
        p::q4_gr_write_norm_quant(dr2.as(), dbo.as(), dinj.as(), dwn.as(), dxn.as(), dxq.ptr, n_embd, hc, rows, eps, s);
        k::native_quantize_q8_1(dxn.as(), dxq_ref.ptr, n_embd * hc, rows, s);
        ck(g::stream_synchronize(s));

        std::vector<float> ref_r = r, ref_xn(r.size());
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                const float gw = 2.0f * sig(inj[t * hc + c] / float(hc));
                const size_t off = size_t(t * hc + c) * n_embd;
                double ss = 0;
                for (int i = 0; i < n_embd; ++i) {
                    ref_r[off + i] += bo[size_t(t) * n_embd + i] * gw;
                    ss += double(ref_r[off + i]) * ref_r[off + i];
                }
                const float inv = 1.0f / std::sqrt(float(ss / n_embd) + eps);
                for (int i = 0; i < n_embd; ++i) ref_xn[off + i] = ref_r[off + i] * inv * wn[size_t(c) * n_embd + i];
            }
        }
        bad += compare(dr1.read(ref_r.size()), ref_r, "q4_gr_write r");
        bad += compare(dr2.read(ref_r.size()), ref_r, "q4_gr_write_norm_quant r");
        bad += compare(dxn.read(ref_xn.size()), ref_xn, "q4_gr_write_norm_quant xn");
        bad += compare_q8_bytes(dxq, dxq_ref, qb, "q4_gr_write_norm_quant xq");
    }

    // 3) q4_gr_split_silu_quant + q4_gr_silu_quant
    {
        auto lo_inj = values(rows * (hc_lr + hc), 1.3f);
        Buffer dli(lo_inj), dlo(rows * hc_lr * 4), dinj_out(rows * hc * 4);
        const size_t qb = k::native_q8_1_bytes(hc_lr, rows);
        Buffer dq(qb), dq_ref(qb);
        p::q4_gr_split_silu_quant(dli.as(), dlo.as(), dq.ptr, dinj_out.as(), hc_lr, hc, rows, s);
        k::native_quantize_q8_1(dlo.as(), dq_ref.ptr, hc_lr, rows, s);
        ck(g::stream_synchronize(s));

        std::vector<float> ref_lo(rows * hc_lr), ref_inj(rows * hc);
        for (int t = 0; t < rows; ++t) {
            for (int k0 = 0; k0 < hc_lr; ++k0) {
                const float v = lo_inj[t * (hc_lr + hc) + k0] / float(hc);
                ref_lo[t * hc_lr + k0] = v * sig(v);
            }
            for (int c = 0; c < hc; ++c) ref_inj[t * hc + c] = lo_inj[t * (hc_lr + hc) + hc_lr + c];
        }
        bad += compare(dlo.read(ref_lo.size()), ref_lo, "q4_gr_split_silu_quant lo");
        bad += compare(dinj_out.read(ref_inj.size()), ref_inj, "q4_gr_split_silu_quant inj");
        bad += compare_q8_bytes(dq, dq_ref, qb, "q4_gr_split_silu_quant xq");

        // In-place q4_gr_silu_quant
        auto lo_in = values(rows * hc_lr, 1.1f);
        Buffer dlo2(lo_in), dq2(qb), dq2_ref(qb);
        p::q4_gr_silu_quant(dlo2.as(), dq2.ptr, hc_lr, hc, rows, s);
        k::native_quantize_q8_1(dlo2.as(), dq2_ref.ptr, hc_lr, rows, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref_lo2(rows * hc_lr);
        for (size_t i = 0; i < lo_in.size(); ++i) {
            const float v = lo_in[i] / float(hc);
            ref_lo2[i] = v * sig(v);
        }
        bad += compare(dlo2.read(ref_lo2.size()), ref_lo2, "q4_gr_silu_quant lo");
        bad += compare_q8_bytes(dq2, dq2_ref, qb, "q4_gr_silu_quant xq");
    }

    // 4) q4_gr_gate_mean_quant (hc=4 and hc=3)
    for (int hcv : {4, 3}) {
        auto xn = values(rows * hcv * n_embd, 0.8f);
        auto gate = values(rows * hcv * n_embd, 1.2f);
        const size_t qb = k::native_q8_1_bytes(n_embd, rows);
        Buffer dxn(xn), dgate(gate), dmix(rows * n_embd * 4), dq(qb), dq_ref(qb);
        p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dmix.as(), dq.ptr, n_embd, hcv, rows, s);
        k::native_quantize_q8_1(dmix.as(), dq_ref.ptr, n_embd, rows, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref_mix(rows * n_embd, 0.0f);
        for (int t = 0; t < rows; ++t) {
            for (int d = 0; d < n_embd; ++d) {
                float acc = 0;
                for (int c = 0; c < hcv; ++c) {
                    const size_t idx = (size_t(t) * hcv + c) * n_embd + d;
                    acc += xn[idx] * sig(gate[idx]);
                }
                ref_mix[size_t(t) * n_embd + d] = acc / float(hcv);
            }
        }
        bad += compare(dmix.read(ref_mix.size()), ref_mix, hcv == 4 ? "q4_gr_gate_mean hc=4" : "q4_gr_gate_mean hc=3");
        bad += compare_q8_bytes(dq, dq_ref, qb, hcv == 4 ? "q4_gr_gate_mean xq hc=4" : "q4_gr_gate_mean xq hc=3");
    }

    // 5) q4_shexp_gate_mul (rows=1, 4, 8)
    for (int sr : {1, 4, 8}) {
        auto wg = values(n_embd, 0.7f);
        auto x = values(sr * n_embd, 0.6f);
        auto fo = values(sr * n_embd, 0.9f);
        Buffer dwg(wg), dx(x), dfo(fo);
        p::q4_shexp_gate_mul(dwg.as(), dx.as(), dfo.as(), n_embd, sr, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref(sr * n_embd);
        for (int t = 0; t < sr; ++t) {
            double dot = 0.0;
            for (int d = 0; d < n_embd; ++d) dot += double(wg[d]) * double(x[size_t(t) * n_embd + d]);
            const float gval = sig(float(dot));
            for (int d = 0; d < n_embd; ++d) ref[size_t(t) * n_embd + d] = fo[size_t(t) * n_embd + d] * gval;
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "q4_shexp_gate_mul rows=%d", sr);
        bad += compare(dfo.read(ref.size()), ref, lbl, 1e-5f);
    }

    // 6) q4_gr_up_gate_mean_quant (Q6_K, Q8_0, Q4_K; rows=1, 4, 8; quant=true/false)
    for (int wt : {int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q4_K)}) {
        const auto gt = ggml_type(wt);
        ggml_quantize_init(gt);
        const int ne = 256, hcv = 4, lr = 256;
        auto wf = values(hcv * ne * lr, 0.6f);
        std::vector<float> imp(lr, 1.0f);
        const size_t wb = k::native_mmvq_weight_bytes(wt, lr, hcv * ne);
        std::vector<uint8_t> packed(wb);
        ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, hcv * ne, lr, imp.data());
        Buffer dw(wb);
        dw.put(packed.data(), wb);

        for (int rcnt : {1, 4, 8}) {
            auto lo = values(rcnt * lr, 0.8f);
            auto xn = values(rcnt * hcv * ne, 0.7f);
            const size_t lo_qb = k::native_q8_1_bytes(lr, rcnt);
            const size_t out_qb = k::native_q8_1_bytes(ne, rcnt);
            Buffer dlo(lo), dloq(lo_qb), dxn(xn);
            Buffer dgate(rcnt * hcv * ne * 4), dout_ref(rcnt * ne * 4), dq_ref(out_qb);
            Buffer dout_got(rcnt * ne * 4), dq_got(out_qb);

            k::native_quantize_q8_1(dlo.as(), dloq.ptr, lr, rcnt, s);
            k::native_mmvq(wt, dw.ptr, dloq.ptr, dgate.as(), lr, hcv * ne, rcnt, s);
            p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dout_ref.as(), dq_ref.ptr, ne, hcv, rcnt, s);
            const bool ok = p::q4_gr_up_gate_mean_quant(dw.ptr, wt, dloq.ptr, dxn.as(), dout_got.as(), dq_got.ptr,
                                                        ne, hcv, lr, rcnt, s);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("q4_gr_up_gate_mean_quant returned false for type=%s rows=%d\n", ggml_type_name(gt), rcnt);
                ++bad;
                continue;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up_gate_mean %s r=%d out", ggml_type_name(gt), rcnt);
            bad += compare(dout_got.read(rcnt * ne), dout_ref.read(rcnt * ne), lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up_gate_mean %s r=%d xq", ggml_type_name(gt), rcnt);
            bad += compare_q8_bytes(dq_got, dq_ref, out_qb, lbl);
        }
    }

    // 7) swiglu_rows_quantize_q8_1 parity against swiglu_clamp_rows(INFINITY) + native_quantize_q8_1
    {
        const int nf = 512, sr = 16;
        auto gu = values(sr * 2 * nf, 1.5f);
        const size_t qb = k::native_q8_1_bytes(nf, sr);
        Buffer dgu(gu), dh(sr * nf * 4), dq_ref(qb), dq_got(qb);
        p::swiglu_clamp_rows(dgu.as(), dh.as(), nf, sr, INFINITY, s);
        k::native_quantize_q8_1(dh.as(), dq_ref.ptr, nf * sr, 1, s);
        p::swiglu_rows_quantize_q8_1(dgu.as(), dq_got.ptr, nf, sr, s);
        ck(g::stream_synchronize(s));
        bad += compare_q8_bytes(dq_got, dq_ref, qb, "swiglu_rows_quantize_q8_1");
    }
    return bad;
}

int test_ple(g::Stream s) {
    int bad = 0;
    const int n_embd = 128, hc = 4, channels = n_embd * hc, conv_k = 4, dil = 3, hlen = (conv_k - 1) * dil;
    const float eps = 1e-6f;
    // 1) q4_ple_gate_norm
    {
        const int rows = 5;
        auto pk = values(rows * channels, 0.7f);
        auto pv = values(rows * n_embd, 0.6f);
        auto hid = values(rows * channels, 0.5f);
        auto wnk = values(channels, 0.2f), wnq = values(channels, 0.3f), wnc = values(channels, 0.1f);
        for (int i = 0; i < channels; ++i) { wnk[i] += 1.0f; wnq[i] += 1.0f; wnc[i] += 1.0f; }
        Buffer dpk(pk), dpv(pv), dhid(hid), dwnk(wnk), dwnq(wnq), dwnc(wnc), dgated(rows * channels * 4), dcin(rows * channels * 4);
        p::q4_ple_gate_norm(dpk.as(), dpv.as(), dhid.as(), dwnk.as(), dwnq.as(), dwnc.as(),
                            dgated.as(), dcin.as(), n_embd, hc, rows, eps, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref_g(rows * channels), ref_c(rows * channels);
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                const size_t off = size_t(t * hc + c) * n_embd;
                const size_t woff = size_t(c) * n_embd;
                double ssk = 0, ssq = 0;
                for (int d = 0; d < n_embd; ++d) {
                    ssk += double(pk[off + d]) * pk[off + d];
                    ssq += double(hid[off + d]) * hid[off + d];
                }
                const float ik = 1.0f / std::sqrt(float(ssk / n_embd) + eps);
                const float iq = 1.0f / std::sqrt(float(ssq / n_embd) + eps);
                double dot = 0;
                for (int d = 0; d < n_embd; ++d)
                    dot += double(pk[off + d] * ik * wnk[woff + d]) * double(hid[off + d] * iq * wnq[woff + d]);
                const float sv = float(dot) / std::sqrt(float(n_embd));
                const float mag = std::sqrt(std::max(std::abs(sv), 1e-6f));
                const float sgn = sv > 0 ? 1.0f : (sv < 0 ? -1.0f : 0.0f);
                const float gval = sig(sgn * mag);
                double ssg = 0;
                for (int d = 0; d < n_embd; ++d) {
                    const float gv = pv[size_t(t) * n_embd + d] * gval;
                    ref_g[off + d] = gv;
                    ssg += double(gv) * gv;
                }
                const float ig = 1.0f / std::sqrt(float(ssg / n_embd) + eps);
                for (int d = 0; d < n_embd; ++d) ref_c[off + d] = ref_g[off + d] * ig * wnc[woff + d];
            }
        }
        bad += compare(dgated.read(ref_g.size()), ref_g, "q4_ple_gate_norm gated");
        bad += compare(dcin.read(ref_c.size()), ref_c, "q4_ple_gate_norm conv_in");
    }

    // 2) q4_ple_conv_res (small with snaps AND batch >= 32)
    for (int rows : {6, 40}) {
        auto cin = values(rows * channels, 0.7f);
        auto gated = values(rows * channels, 0.4f);
        auto w = values(channels * conv_k, 0.3f);
        auto hist = values(channels * hlen, 0.2f);
        auto hid = values(rows * channels, 0.5f);
        const unsigned snaps = (rows == 6) ? 0x15u : 0u;
        const size_t stride = size_t(channels * hlen + 13);
        Buffer dcin(cin), dg(gated), dw(w), dhist(hist), dhid(hid), dsnap(stride * 3 * 4);
        ck(g::memset_async(dsnap.ptr, 0, stride * 3 * 4, s));

        std::vector<float> ref_hist = hist, ref_hid = hid, ref_snap(stride * 3, 0.0f);
        int saved = 0;
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < channels; ++c) {
                float* hc_p = ref_hist.data() + size_t(c) * hlen;
                const float* wc = w.data() + size_t(c) * conv_k;
                const float x_cur = cin[size_t(t) * channels + c];
                float sum = 0;
                for (int k0 = 0; k0 < conv_k - 1; ++k0) sum += hc_p[k0 * dil] * wc[k0];
                sum += x_cur * wc[conv_k - 1];
                ref_hid[size_t(t) * channels + c] += gated[size_t(t) * channels + c] + sum * sig(sum);
                for (int r = 0; r < hlen - 1; ++r) hc_p[r] = hc_p[r + 1];
                hc_p[hlen - 1] = x_cur;
            }
            if (snaps && t < 32 && ((snaps >> t) & 1u)) {
                std::copy(ref_hist.begin(), ref_hist.end(), ref_snap.begin() + size_t(saved++) * stride);
            }
        }
        p::q4_ple_conv_res(dcin.as(), dg.as(), dw.as(), dhist.as(), dhid.as(), channels, conv_k, dil, rows, s,
                           snaps ? dsnap.as() : nullptr, stride, snaps);
        ck(g::stream_synchronize(s));
        bad += compare(dhid.read(ref_hid.size()), ref_hid, rows == 6 ? "q4_ple_conv_res small hid" : "q4_ple_conv_res batch hid");
        bad += compare(dhist.read(ref_hist.size()), ref_hist, rows == 6 ? "q4_ple_conv_res small hist" : "q4_ple_conv_res batch hist");
        if (snaps) bad += compare(dsnap.read(ref_snap.size()), ref_snap, "q4_ple_conv_res snaps");
    }
    return bad;
}

int test_qsa(g::Stream s) {
    int bad = 0;
    const int idx_dim = 128, idx_block = 4, n_rot = 64, sections = 24, idx_heads = 4;
    const float theta_scale = std::pow(10000000.0f, -2.0f / float(n_rot));
    const float eps = 1e-6f;

    // 1) q4_idx_store_pool: large batch (41 tokens -> 10 blocks + 1 tail) then small batch (5 tokens -> block 10,11 + 2 tail)
    {
        const int total_rows = 46;
        auto kraw = values(total_rows * idx_dim, 0.6f);
        auto wn = values(idx_dim, 0.2f);
        for (auto& v : wn) v += 1.0f;
        const int max_b = total_rows / idx_block;
        Buffer dkraw(kraw), dwn(wn), dring(32 * idx_dim * 4), dpool(max_b * idx_dim * 4);
        ck(g::memset_async(dring.ptr, 0, 32 * idx_dim * 4, s));
        ck(g::memset_async(dpool.ptr, 0, max_b * idx_dim * 4, s));

        p::q4_idx_store_pool(dkraw.as(), dwn.as(), dring.as(), dpool.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 41, eps, s);
        p::q4_idx_store_pool(dkraw.as() + 41 * idx_dim, dwn.as(), dring.as(), dpool.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections, 41, 41, 5, eps, s);
        ck(g::stream_synchronize(s));

        std::vector<float> ref_pool(max_b * idx_dim, 0.0f);
        for (int b = 0; b < max_b; ++b) {
            std::vector<float> avg(idx_dim, 0.0f);
            for (int k0 = 0; k0 < idx_block; ++k0)
                for (int d = 0; d < idx_dim; ++d) avg[d] += kraw[size_t(b * idx_block + k0) * idx_dim + d];
            double ss = 0;
            for (int d = 0; d < idx_dim; ++d) { avg[d] /= float(idx_block); ss += double(avg[d]) * avg[d]; }
            const float inv = 1.0f / std::sqrt(float(ss / idx_dim) + eps);
            for (int d = 0; d < idx_dim; ++d) avg[d] *= inv * wn[d];
            const int half = n_rot / 2;
            const float rp = float(b * idx_block);
            for (int d = 0; d < half; ++d) {
                const float th = rp * std::pow(theta_scale, float(d));
                const float c = std::cos(th), sn = std::sin(th);
                ref_pool[size_t(b) * idx_dim + d] = avg[d] * c - avg[d + half] * sn;
                ref_pool[size_t(b) * idx_dim + d + half] = avg[d] * sn + avg[d + half] * c;
            }
            for (int d = n_rot; d < idx_dim; ++d) ref_pool[size_t(b) * idx_dim + d] = avg[d];
        }
        bad += compare(dpool.read(ref_pool.size()), ref_pool, "q4_idx_store_pool (large+small)");
    }

    // 2) q4_qsa_score + q4_qsa_topk (including ties!)
    {
        const int rows = 3, nv_max = 700, top_blocks = 512, sel_cap = top_blocks * idx_block + idx_block - 1;
        const int64_t pos = nv_max * idx_block - 2; // pos=2798 -> rows 2798,2799,2800 (nv=699,700,700, tail=3,0,1)
        auto iq = values(rows * idx_heads * idx_dim, 0.5f);
        auto pool = values(nv_max * idx_dim, 0.5f);
        // Force exact ties between several blocks
        for (int d = 0; d < idx_dim; ++d) {
            pool[17 * idx_dim + d] = pool[5 * idx_dim + d];
            pool[303 * idx_dim + d] = pool[5 * idx_dim + d];
        }
        Buffer diq(iq), dpool(pool), dscore(rows * nv_max * 4);
        Buffer dsel(rows * sel_cap * 4), dcnt(rows * 4);
        p::q4_qsa_score(diq.as(), dpool.as(), dscore.as(), nv_max, nv_max, idx_heads, idx_dim, idx_block, pos, rows, s);
        p::q4_qsa_topk(dscore.as(), nv_max, dsel.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), top_blocks, idx_block, pos, rows, s);
        ck(g::stream_synchronize(s));

        auto got_score = dscore.read(rows * nv_max);
        auto got_ids = dsel.read<int32_t>(rows * sel_cap);
        auto got_cnt = dcnt.read<int32_t>(rows);

        std::vector<float> ref_score(rows * nv_max, -INFINITY);
        int topk_bad = 0;
        for (int t = 0; t < rows; ++t) {
            const int n_kv = int(pos + t + 1);
            const int nv = n_kv / idx_block;
            const int n_tail = n_kv - nv * idx_block;
            for (int b = 0; b < nv; ++b) {
                float tot = 0;
                for (int h = 0; h < idx_heads; ++h) {
                    float d = 0;
                    for (int i = 0; i < idx_dim; ++i)
                        d += iq[(size_t(t) * idx_heads + h) * idx_dim + i] * pool[size_t(b) * idx_dim + i];
                    if (d > 0) tot += d;
                }
                ref_score[size_t(t) * nv_max + b] = tot / std::sqrt(float(idx_dim));
            }
            // Reference top-k on exact GPU scores so we test topk tie-breaking independently of 1-ulp score diffs
            std::vector<int> idx(nv);
            std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
                return got_score[size_t(t) * nv_max + a] > got_score[size_t(t) * nv_max + b];
            });
            idx.resize(top_blocks);
            std::sort(idx.begin(), idx.end());
            const int want_cnt = top_blocks * idx_block + n_tail;
            if (got_cnt[t] != want_cnt) ++topk_bad;
            for (int k0 = 0; k0 < top_blocks; ++k0) {
                for (int c = 0; c < idx_block; ++c) {
                    if (got_ids[size_t(t) * sel_cap + k0 * idx_block + c] != idx[k0] * idx_block + c) ++topk_bad;
                }
            }
            for (int c = 0; c < n_tail; ++c) {
                if (got_ids[size_t(t) * sel_cap + top_blocks * idx_block + c] != nv * idx_block + c) ++topk_bad;
            }
        }
        // Mask -inf positions before compare
        for (size_t i = 0; i < ref_score.size(); ++i) {
            if (!std::isfinite(ref_score[i]) && got_score[i] == ref_score[i]) ref_score[i] = got_score[i] = 0.0f;
        }
        bad += compare(got_score, ref_score, "q4_qsa_score");
        std::printf("q4_qsa_topk: %d mismatches\n", topk_bad);
        bad += topk_bad;
    }

    // 3) q4_qsa_attend (FP16 & Q8_0, split-K & batch)
    for (int use_q8 : {0, 1}) {
        for (int rows : {2, 20}) {
            const int dim = 256, n_head = 16, n_kv = 2, n_cache = 200, sel_cap = 150;
            const float scale = 1.0f / std::sqrt(float(dim));
            auto q = values(rows * n_head * dim, 0.4f);
            auto kf = values(n_cache * n_kv * dim, 0.5f);
            auto vf = values(n_cache * n_kv * dim, 0.5f);

            std::vector<int32_t> h_ids(rows * sel_cap, 0), h_cnt(rows, 0);
            for (int r = 0; r < rows; ++r) {
                h_cnt[r] = 70 + (r * 3) % 75;
                for (int j = 0; j < h_cnt[r]; ++j) h_ids[r * sel_cap + j] = (j * 7 + r * 5) % n_cache;
            }

            Buffer dq(q), dkf(kf), dvf(vf), dids(rows * sel_cap * 4), dcnt(rows * 4), dout(rows * n_head * dim * 4);
            dids.put(h_ids.data(), h_ids.size() * 4);
            dcnt.put(h_cnt.data(), h_cnt.size() * 4);

            Buffer dk16(n_cache * n_kv * dim * 2), dv16(n_cache * n_kv * dim * 2);
            Buffer dkc(n_cache * n_kv * dim), dks(n_cache * n_kv * (dim / 32) * 2);
            Buffer dvc(n_cache * n_kv * dim), dvs(n_cache * n_kv * (dim / 32) * 2);
            if (use_q8) {
                p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
                p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
            } else {
                p::store_f16(dkf.as(), dk16.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
                p::store_f16(dvf.as(), dv16.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
            }

            const size_t part_floats = size_t(16) * n_head * ((sel_cap + 63) / 64) * (dim + 2);
            Buffer dpart(part_floats * 4);
            p::Kvq8 kq = use_q8 ? p::Kvq8{dkc.as<int8_t>(), dks.as<uint16_t>()} : p::Kvq8{};
            p::Kvq8 vq = use_q8 ? p::Kvq8{dvc.as<int8_t>(), dvs.as<uint16_t>()} : p::Kvq8{};
            p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                             kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout.as(),
                             dpart.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, s);
            ck(g::stream_synchronize(s));

            // Reconstruct exact dequantized K/V on CPU for reference
            std::vector<float> kd(kf.size()), vd(vf.size());
            if (use_q8) {
                auto kc = dkc.read<int8_t>(kf.size());
                auto ks = dks.read<uint16_t>(kf.size() / 32);
                auto vc = dvc.read<int8_t>(vf.size());
                auto vs = dvs.read<uint16_t>(vf.size() / 32);
                for (size_t i = 0; i < kf.size(); ++i) {
                    kd[i] = float(kc[i]) * ggml_fp16_to_fp32(ks[i / 32]);
                    vd[i] = float(vc[i]) * ggml_fp16_to_fp32(vs[i / 32]);
                }
            } else {
                auto k16 = dk16.read<uint16_t>(kf.size());
                auto v16 = dv16.read<uint16_t>(vf.size());
                for (size_t i = 0; i < kf.size(); ++i) {
                    kd[i] = ggml_fp16_to_fp32(k16[i]);
                    vd[i] = ggml_fp16_to_fp32(v16[i]);
                }
            }

            std::vector<float> ref(rows * n_head * dim, 0.0f);
            const int G = n_head / n_kv;
            for (int r = 0; r < rows; ++r) {
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / G;
                    const int cnt = h_cnt[r];
                    std::vector<double> sc(cnt);
                    double mx = -1e300;
                    for (int j = 0; j < cnt; ++j) {
                        const int cell = h_ids[r * sel_cap + j];
                        double dot = 0;
                        for (int d = 0; d < dim; ++d)
                            dot += double(q[(size_t(r) * n_head + h) * dim + d]) *
                                   double(kd[(size_t(cell) * n_kv + kvh) * dim + d]);
                        sc[j] = dot * scale;
                        if (sc[j] > mx) mx = sc[j];
                    }
                    double sum = 0;
                    for (int j = 0; j < cnt; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                    for (int d = 0; d < dim; ++d) {
                        double acc = 0;
                        for (int j = 0; j < cnt; ++j) {
                            const int cell = h_ids[r * sel_cap + j];
                            acc += sc[j] * double(vd[(size_t(cell) * n_kv + kvh) * dim + d]);
                        }
                        ref[(size_t(r) * n_head + h) * dim + d] = float(acc / sum);
                    }
                }
            }
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "q4_qsa_attend %s %s", use_q8 ? "q8" : "f16", rows <= 16 ? "split" : "batch");
            bad += compare(dout.read(ref.size()), ref, lbl, 1e-4f);
        }
    }

    // 4) q4_qsa_attend batch MMA parity matrix (rows=1,64,512; G=4,8; dim=256; n_ids=0,17,64,512,2048; ring=0 & >0; Q8_0 & FP16) + timing
    {
        struct BatchCase {
            const char* name;
            int rows;
            int G;
            int n_kv;
            int dim;
            int n_cache;
            int sel_cap;
            int n_ids;      // fixed n_ids, or -1 for mixed {0, 17, 64, 512}
            int ring;       // 0 or > 0
            bool strided;   // test non-default Q8 row stride
            bool bench;     // run timing microbenchmark
        };
        const BatchCase cases[] = {
            {"r1_G8_n0",        1,   8, 2, 256, 128,  64,    0,   0, false, false},
            {"r1_G4_n17",       1,   4, 2, 256, 128,  64,   17,   0, false, false},
            {"r1_G8_n64",       1,   8, 2, 256, 128,  64,   64,   0, false, false},
            {"r64_G4_n512_rng", 64,  4, 2, 256, 257, 512,   -1, 257, false, false},
            {"r64_G8_n2048",    64,  8, 2, 256, 2200, 2048, 2048, 0, false, false},
            {"r512_G8_n2048",   512, 8, 2, 256, 2200, 2048, 2048, 0, false, true},
            {"r20_G8_d128_fb",  20,  8, 2, 128, 160, 128,   80,   0, false, false},
            {"r20_G8_strided",  20,  8, 2, 256, 160, 128,   97,   0, true,  false},
        };
        for (const auto& tc : cases) {
            for (int use_q8 : {0, 1}) {
                if (tc.strided && !use_q8) continue;
                const int rows = tc.rows;
                const int n_kv = tc.n_kv;
                const int n_head = tc.G * n_kv;
                const int dim = tc.dim;
                const int n_cache = tc.n_cache;
                const int sel_cap = tc.sel_cap;
                const float scale = 1.0f / std::sqrt(float(dim));

                auto q = values(size_t(rows) * n_head * dim, 0.4f);
                auto kf = values(size_t(n_cache) * n_kv * dim, 0.5f);
                auto vf = values(size_t(n_cache) * n_kv * dim, 0.5f);

                std::vector<int32_t> h_ids(size_t(rows) * sel_cap, 0), h_cnt(rows, 0);
                const int mix_counts[4] = {0, 17, 64, 512};
                for (int r = 0; r < rows; ++r) {
                    const int cnt = (tc.n_ids >= 0) ? tc.n_ids : mix_counts[r & 3];
                    h_cnt[r] = cnt;
                    for (int j = 0; j < cnt; ++j) {
                        // When ring > 0, emit un-wrapped logical indices > ring to exercise modulo wrap
                        const int raw = (tc.ring > 0) ? (j * 7 + r * 13 + tc.ring) : ((j * 7 + r * 5) % n_cache);
                        h_ids[size_t(r) * sel_cap + j] = raw;
                    }
                }

                Buffer dq(q), dids(size_t(rows) * sel_cap * 4), dcnt(size_t(rows) * 4);
                Buffer dout(size_t(rows) * n_head * dim * 4);
                dids.put(h_ids.data(), h_ids.size() * 4);
                dcnt.put(h_cnt.data(), h_cnt.size() * 4);
                // Poison output buffer to prove n_ids == 0 explicitly zeroes out
                ck(g::memset_async(dout.ptr, 0x3f, size_t(rows) * n_head * dim * 4, s));

                const size_t kv_cols = size_t(n_kv) * dim;
                const size_t k_rs = tc.strided ? (kv_cols + 64) : kv_cols;
                const size_t v_rs = tc.strided ? (kv_cols + 96) : kv_cols;

                Buffer dk16(use_q8 ? 4 : size_t(n_cache) * kv_cols * 2);
                Buffer dv16(use_q8 ? 4 : size_t(n_cache) * kv_cols * 2);
                Buffer dkc(use_q8 ? size_t(n_cache) * k_rs : 4);
                Buffer dks(use_q8 ? size_t(n_cache) * (k_rs / 32) * 2 : 4);
                Buffer dvc(use_q8 ? size_t(n_cache) * v_rs : 4);
                Buffer dvs(use_q8 ? size_t(n_cache) * (v_rs / 32) * 2 : 4);

                if (use_q8) {
                    if (tc.strided) {
                        Buffer dkf(kf), dvf(vf);
                        Buffer tkc(size_t(n_cache) * kv_cols), tks(size_t(n_cache) * (kv_cols / 32) * 2);
                        Buffer tvc(size_t(n_cache) * kv_cols), tvs(size_t(n_cache) * (kv_cols / 32) * 2);
                        p::store_q8(dkf.as(), tkc.as<int8_t>(), tks.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                        p::store_q8(dvf.as(), tvc.as<int8_t>(), tvs.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                        ck(g::stream_synchronize(s));
                        auto hkc = tkc.read<int8_t>(size_t(n_cache) * kv_cols);
                        auto hks = tks.read<uint16_t>(size_t(n_cache) * (kv_cols / 32));
                        auto hvc = tvc.read<int8_t>(size_t(n_cache) * kv_cols);
                        auto hvs = tvs.read<uint16_t>(size_t(n_cache) * (kv_cols / 32));
                        std::vector<int8_t> pkc(size_t(n_cache) * k_rs, 0), pvc(size_t(n_cache) * v_rs, 0);
                        std::vector<uint16_t> pks(size_t(n_cache) * (k_rs / 32), 0), pvs(size_t(n_cache) * (v_rs / 32), 0);
                        for (int r = 0; r < n_cache; ++r) {
                            std::memcpy(pkc.data() + size_t(r) * k_rs, hkc.data() + size_t(r) * kv_cols, kv_cols);
                            std::memcpy(pks.data() + size_t(r) * (k_rs / 32), hks.data() + size_t(r) * (kv_cols / 32), (kv_cols / 32) * 2);
                            std::memcpy(pvc.data() + size_t(r) * v_rs, hvc.data() + size_t(r) * kv_cols, kv_cols);
                            std::memcpy(pvs.data() + size_t(r) * (v_rs / 32), hvs.data() + size_t(r) * (kv_cols / 32), (kv_cols / 32) * 2);
                        }
                        dkc.put(pkc.data(), pkc.size());
                        dks.put(pks.data(), pks.size() * 2);
                        dvc.put(pvc.data(), pvc.size());
                        dvs.put(pvs.data(), pvs.size() * 2);
                    } else {
                        Buffer dkf(kf), dvf(vf);
                        p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                        p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                    }
                } else {
                    Buffer dkf(kf), dvf(vf);
                    p::store_f16(dkf.as(), dk16.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                    p::store_f16(dvf.as(), dv16.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                }

                p::Kvq8 kq = use_q8 ? p::Kvq8{dkc.as<int8_t>(), dks.as<uint16_t>(), tc.strided ? k_rs : 0} : p::Kvq8{};
                p::Kvq8 vq = use_q8 ? p::Kvq8{dvc.as<int8_t>(), dvs.as<uint16_t>(), tc.strided ? v_rs : 0} : p::Kvq8{};

                // Pass part_buf = nullptr so even rows == 1 routes through the batch kernel.
                p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                                 kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout.as(),
                                 nullptr, 0, dim, n_head, n_kv, rows, scale, tc.ring, s);
                ck(g::stream_synchronize(s));

                // Reconstruct exact dequantized K/V on CPU
                std::vector<float> kd(size_t(n_cache) * kv_cols), vd(size_t(n_cache) * kv_cols);
                if (use_q8) {
                    auto kc = dkc.read<int8_t>(size_t(n_cache) * k_rs);
                    auto ks = dks.read<uint16_t>(size_t(n_cache) * (k_rs / 32));
                    auto vc = dvc.read<int8_t>(size_t(n_cache) * v_rs);
                    auto vs = dvs.read<uint16_t>(size_t(n_cache) * (v_rs / 32));
                    for (int r = 0; r < n_cache; ++r) {
                        for (size_t c = 0; c < kv_cols; ++c) {
                            kd[size_t(r) * kv_cols + c] = float(kc[size_t(r) * k_rs + c]) * ggml_fp16_to_fp32(ks[size_t(r) * (k_rs / 32) + c / 32]);
                            vd[size_t(r) * kv_cols + c] = float(vc[size_t(r) * v_rs + c]) * ggml_fp16_to_fp32(vs[size_t(r) * (v_rs / 32) + c / 32]);
                        }
                    }
                } else {
                    auto k16 = dk16.read<uint16_t>(size_t(n_cache) * kv_cols);
                    auto v16 = dv16.read<uint16_t>(size_t(n_cache) * kv_cols);
                    for (size_t i = 0; i < kd.size(); ++i) {
                        kd[i] = ggml_fp16_to_fp32(k16[i]);
                        vd[i] = ggml_fp16_to_fp32(v16[i]);
                    }
                }

                // Sample rows for large n_ids cases to keep CPU reference fast while covering boundaries
                std::vector<int> check_rows;
                if (rows <= 64 && sel_cap <= 512) {
                    check_rows.resize(rows);
                    std::iota(check_rows.begin(), check_rows.end(), 0);
                } else {
                    for (int r : {0, 1, 7, 17, 31, 63, 128, 255, 384, rows - 1}) {
                        if (r >= 0 && r < rows && (check_rows.empty() || check_rows.back() != r))
                            check_rows.push_back(r);
                    }
                }

                auto got_all = dout.read(size_t(rows) * n_head * dim);
                std::vector<float> got_sub(check_rows.size() * n_head * dim, 0.0f);
                std::vector<float> ref_sub(check_rows.size() * n_head * dim, 0.0f);
                for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                    const int r = check_rows[ri];
                    std::memcpy(got_sub.data() + ri * n_head * dim,
                                got_all.data() + size_t(r) * n_head * dim,
                                size_t(n_head) * dim * 4);
                    const int cnt = h_cnt[r];
                    if (cnt <= 0) continue;
                    std::vector<double> sc(cnt);
                    for (int h = 0; h < n_head; ++h) {
                        const int kvh = h / tc.G;
                        double mx = -1e300;
                        for (int j = 0; j < cnt; ++j) {
                            int cell = h_ids[size_t(r) * sel_cap + j];
                            if (tc.ring > 0) cell %= tc.ring;
                            double dot = 0.0;
                            for (int d = 0; d < dim; ++d)
                                dot += double(q[(size_t(r) * n_head + h) * dim + d]) *
                                       double(kd[(size_t(cell) * n_kv + kvh) * dim + d]);
                            sc[j] = dot * scale;
                            if (sc[j] > mx) mx = sc[j];
                        }
                        double sum = 0.0;
                        for (int j = 0; j < cnt; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                        for (int d = 0; d < dim; ++d) {
                            double acc = 0.0;
                            for (int j = 0; j < cnt; ++j) {
                                int cell = h_ids[size_t(r) * sel_cap + j];
                                if (tc.ring > 0) cell %= tc.ring;
                                acc += sc[j] * double(vd[(size_t(cell) * n_kv + kvh) * dim + d]);
                            }
                            ref_sub[(ri * n_head + h) * dim + d] = float(acc / sum);
                        }
                    }
                }

                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q4_qsa_attend_batch %s %s", use_q8 ? "q8" : "f16", tc.name);
                const float tol = (dim == 256 && tc.G <= 8) ? 2e-4f : 1e-4f;
                bad += compare(got_sub, ref_sub, lbl, tol);

                if (tc.bench) {
                    const int warmup = 3, iters = 10;
                    for (int it = 0; it < warmup; ++it) {
                        p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                                         kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout.as(),
                                         nullptr, 0, dim, n_head, n_kv, rows, scale, tc.ring, s);
                    }
                    ck(g::stream_synchronize(s));
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < iters; ++it) {
                        p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                                         kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout.as(),
                                         nullptr, 0, dim, n_head, n_kv, rows, scale, tc.ring, s);
                    }
                    ck(g::stream_synchronize(s));
                    const auto t1 = std::chrono::steady_clock::now();
                    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                    const double flops = 4.0 * double(rows) * double(n_head) * double(tc.n_ids) * double(dim);
                    const double tflops = (flops / (ms * 1e-3)) / 1e12;
                    std::printf("  bench %s: %.3f ms/call (%.2f TFLOP/s)\n", lbl, ms, tflops);
                }
            }
        }
    }
    return bad;
}

int test_mtp_split_and_gdn(g::Stream s) {
    int bad = 0;
    // 1) q4_mtp_eh_concat
    {
        const int n_embd = 256, hc = 4, rows = 3;
        const float eps = 1e-6f;
        auto e = values(rows * n_embd, 0.9f);
        auto h = values(rows * hc * n_embd, 0.7f);
        auto we = values(n_embd, 0.2f), wh = values(hc * n_embd, 0.2f);
        for (auto& v : we) v += 1.0f;
        for (auto& v : wh) v += 1.0f;
        Buffer de(e), dh(h), dwe(we), dwh(wh), dout(rows * hc * 2 * n_embd * 4);
        p::q4_mtp_eh_concat(de.as(), dh.as(), dwe.as(), dwh.as(), dout.as(), n_embd, hc, rows, eps, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref(rows * hc * 2 * n_embd);
        for (int t = 0; t < rows; ++t) {
            double sse = 0;
            for (int d = 0; d < n_embd; ++d) sse += double(e[size_t(t) * n_embd + d]) * e[size_t(t) * n_embd + d];
            const float ie = 1.0f / std::sqrt(float(sse / n_embd) + eps);
            for (int c = 0; c < hc; ++c) {
                double ssh = 0;
                const size_t hoff = (size_t(t) * hc + c) * n_embd;
                for (int d = 0; d < n_embd; ++d) ssh += double(h[hoff + d]) * h[hoff + d];
                const float ih = 1.0f / std::sqrt(float(ssh / n_embd) + eps);
                const size_t doff = (size_t(t) * hc + c) * 2 * n_embd;
                for (int d = 0; d < n_embd; ++d) {
                    ref[doff + d] = e[size_t(t) * n_embd + d] * ie * we[d];
                    ref[doff + n_embd + d] = h[hoff + d] * ih * wh[size_t(c) * n_embd + d];
                }
            }
        }
        bad += compare(dout.read(ref.size()), ref, "q4_mtp_eh_concat");
    }

    // 2) q4_split_2d
    {
        const int na = 97, nb = 61, rows = 5;
        auto in = values(rows * (na + nb), 1.0f);
        Buffer din(in), da(rows * na * 4), db(rows * nb * 4);
        p::q4_split_2d(din.as(), da.as(), db.as(), na, nb, rows, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ra(rows * na), rb(rows * nb);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < na; ++c) ra[r * na + c] = in[r * (na + nb) + c];
            for (int c = 0; c < nb; ++c) rb[r * nb + c] = in[r * (na + nb) + na + c];
        }
        bad += compare(da.read(ra.size()), ra, "q4_split_2d A");
        bad += compare(db.read(rb.size()), rb, "q4_split_2d B");
    }

    // 3) gdn_step_sigmoid (rows=5 and rows=40) + q4_gdn_decode_fused parity against conv4_silu + gdn_step_sigmoid
    {
        const int s_dim = 128, v_heads = 8, k_heads = 4, rows = 4;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const int d_inner = v_heads * s_dim;
        const size_t past_n = size_t(3) * conv_dim, state_n = size_t(v_heads) * s_dim * s_dim;
        const size_t stride = past_n + state_n + 19;
        const unsigned snaps = 0x5u;

        auto qg = values(rows * (conv_dim + d_inner), 0.5f);
        auto ba = values(rows * 2 * v_heads, 0.3f);
        auto cw = values(conv_dim * 4, 0.25f);
        auto past0 = values(past_n, 0.1f);
        auto dt = values(v_heads, 0.1f);
        auto a_vec = values(v_heads, 0.1f);
        for (auto& v : a_vec) v = -0.4f - std::abs(v);
        auto state0 = values(state_n, 0.02f);
        auto onorm = values(s_dim, 0.1f);
        for (auto& v : onorm) v += 1.0f;

        // Reference via split + conv4_silu + gdn_step_sigmoid + native_quantize_q8_1
        Buffer dqg(qg), dba(ba), dcw(cw), ddt(dt), da_vec(a_vec), donorm(onorm);
        Buffer dproj(rows * conv_dim * 4), dz(rows * d_inner * 4);
        Buffer dbeta(rows * v_heads * 4), dalpha(rows * v_heads * 4);
        Buffer dpast_r(past0), dqkv_r(rows * conv_dim * 4), dstate_r(state0), dout_r(rows * d_inner * 4);
        Buffer dsnap_r(stride * 2 * 4);
        const size_t qb = k::native_q8_1_bytes(d_inner, rows);
        Buffer dxq_r(qb);
        ck(g::memset_async(dsnap_r.ptr, 0, stride * 2 * 4, s));

        p::q4_split_2d(dqg.as(), dproj.as(), dz.as(), conv_dim, d_inner, rows, s);
        p::q4_split_2d(dba.as(), dbeta.as(), dalpha.as(), v_heads, v_heads, rows, s);
        p::conv4_silu(dproj.as(), dpast_r.as(), dcw.as(), dqkv_r.as(), conv_dim, rows, s, dsnap_r.as(), stride, snaps);
        p::gdn_step_sigmoid(dqkv_r.as(), dalpha.as(), dbeta.as(), ddt.as(), da_vec.as(), dstate_r.as(),
                            dz.as(), donorm.as(), dout_r.as(), s_dim, v_heads, k_heads, rows, 1e-6f, s,
                            dsnap_r.as() + past_n, stride, snaps);
        k::native_quantize_q8_1(dout_r.as(), dxq_r.ptr, d_inner, rows, s);

        // Fused path
        Buffer dpast_f(past0), dqkv_f(rows * conv_dim * 4), dalpha_f(rows * v_heads * 4), dbeta_f(rows * v_heads * 4);
        Buffer dstate_f(state0), dout_f(rows * d_inner * 4), dxq_f(qb), dsnap_f(stride * 2 * 4);
        ck(g::memset_async(dsnap_f.ptr, 0, stride * 2 * 4, s));
        p::q4_gdn_decode_fused(dqg.as(), dba.as(), dcw.as(), dpast_f.as(), dqkv_f.as(), dalpha_f.as(), dbeta_f.as(),
                               ddt.as(), da_vec.as(), dstate_f.as(), donorm.as(), dout_f.as(), dxq_f.ptr,
                               s_dim, v_heads, k_heads, rows, 1e-6f, s, dsnap_f.as(), dsnap_f.as() + past_n,
                               stride, snaps);
        ck(g::stream_synchronize(s));

        bad += compare(dout_f.read(rows * d_inner), dout_r.read(rows * d_inner), "q4_gdn_decode_fused out", 1e-4f);
        bad += compare(dpast_f.read(past_n), dpast_r.read(past_n), "q4_gdn_decode_fused past", 1e-5f);
        bad += compare(dstate_f.read(state_n), dstate_r.read(state_n), "q4_gdn_decode_fused state", 1e-4f);
        bad += compare(dsnap_f.read(stride * 2), dsnap_r.read(stride * 2), "q4_gdn_decode_fused snaps", 1e-4f);
        bad += compare_q8_bytes(dxq_f, dxq_r, qb, "q4_gdn_decode_fused out_xq");
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s;
    ck(g::stream_create(&s));
    int bad = 0;
    bad += test_gr(s);
    bad += test_ple(s);
    bad += test_qsa(s);
    bad += test_mtp_split_and_gdn(s);
    ck(g::stream_destroy(s));
    if (bad) std::printf("FAIL: %d total mismatches\n", bad);
    else std::printf("PASS: all Qwen4 Metal parity checks\n");
    return bad ? 1 : 0;
}
