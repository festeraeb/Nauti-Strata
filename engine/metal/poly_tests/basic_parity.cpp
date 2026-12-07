#include "strata/poly/kernels.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/metal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace g = strata::gpu;
namespace p = strata::poly;
void ck(g::Error e) { if(e != g::kSuccess) throw std::runtime_error(g::error_string(e)); }
struct Dev {
    void* ptr;
    explicit Dev(size_t n) { ck(g::malloc_device_raw(&ptr, n)); }
    ~Dev() { g::free_device(ptr); }
    float* f() { return static_cast<float*>(ptr); }
    int32_t* i32() { return static_cast<int32_t*>(ptr); }
    void put(const void* x,size_t n) { ck(g::memcpy_sync(ptr,x,n,g::kHostToDevice)); }
    std::vector<float> read(size_t n) { std::vector<float> v(n); ck(g::memcpy_sync(v.data(),ptr,n*4,g::kDeviceToHost)); return v; }
    std::vector<int32_t> read_i32(size_t n) { std::vector<int32_t> v(n); ck(g::memcpy_sync(v.data(),ptr,n*4,g::kDeviceToHost)); return v; }
};
bool near(float a, double b) { return std::isfinite(a) && std::abs(a-b) <= 3e-5 * (1+std::abs(b)); }

// Exact CPU reference matching Engine::route_cached() for gate == 4 (kGateSoftmaxLogitAdd):
// Top-K selected by `logits * in_scale + bias` (lower expert index wins ties), final weights are softmax over ONLY
// the chosen `n_used` unbiased scaled logits `exp(raw[id_k] - mx_chosen) / sum`, then optional norm / escale / w_scale.
static void cpu_route_gate4(const float* logits, int n_expert, int n_used, int rows, float in_scale,
                            const float* bias, const float* escale, bool norm, float w_scale,
                            std::vector<int32_t>& ids, std::vector<float>& w) {
    ids.assign(size_t(rows) * size_t(n_used), -1);
    w.assign(size_t(rows) * size_t(n_used), 0.0f);
    std::vector<float> raw(static_cast<size_t>(n_expert)), pick(static_cast<size_t>(n_expert));
    for (int r = 0; r < rows; ++r) {
        const float* lg = logits + size_t(r) * size_t(n_expert);
        for (int e = 0; e < n_expert; ++e) {
            raw[size_t(e)] = lg[e] * in_scale;
            pick[size_t(e)] = raw[size_t(e)] + (bias ? bias[e] : 0.0f);
        }
        int32_t* rid = ids.data() + size_t(r) * size_t(n_used);
        float* rw = w.data() + size_t(r) * size_t(n_used);
        for (int k = 0; k < n_used; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert; ++e) {
                if (pick[size_t(e)] > pick[size_t(best)]) best = e;
            }
            rid[k] = best;
            pick[size_t(best)] = -INFINITY;
        }
        float mx = raw[size_t(rid[0])];
        for (int k = 1; k < n_used; ++k) mx = std::max(mx, raw[size_t(rid[k])]);
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            rw[k] = std::exp(raw[size_t(rid[k])] - mx);
            sum += rw[k];
        }
        for (int k = 0; k < n_used; ++k) {
            if (norm) rw[k] /= std::max(sum, 6.103515625e-5f);
            if (escale) rw[k] *= escale[rid[k]];
            if (w_scale != 0.0f) rw[k] *= w_scale;
        }
    }
}

static int check_route_gate4_case(g::Stream stream, const char* label, const std::vector<float>& logits,
                                  int n_expert, int n_used, int rows, float in_scale,
                                  const std::vector<float>* bias, const std::vector<float>* escale,
                                  bool norm, float w_scale) {
    Dev d_lg(logits.size() * sizeof(float));
    d_lg.put(logits.data(), logits.size() * sizeof(float));
    Dev d_bias(std::max<size_t>(1, bias ? bias->size() : 1) * sizeof(float));
    if (bias) d_bias.put(bias->data(), bias->size() * sizeof(float));
    Dev d_es(std::max<size_t>(1, escale ? escale->size() : 1) * sizeof(float));
    if (escale) d_es.put(escale->data(), escale->size() * sizeof(float));
    Dev d_ids(size_t(rows) * size_t(n_used) * sizeof(int32_t));
    Dev d_w(size_t(rows) * size_t(n_used) * sizeof(float));

    p::route_rows(d_lg.f(), n_expert, n_used, rows, p::kGateSoftmaxLogitAdd, in_scale,
                  bias ? d_bias.f() : nullptr, escale ? d_es.f() : nullptr, norm, w_scale,
                  d_ids.i32(), d_w.f(), stream);
    ck(g::stream_synchronize(stream));

    const auto gpu_ids = d_ids.read_i32(size_t(rows) * size_t(n_used));
    const auto gpu_w = d_w.read(size_t(rows) * size_t(n_used));
    std::vector<int32_t> ref_ids;
    std::vector<float> ref_w;
    cpu_route_gate4(logits.data(), n_expert, n_used, rows, in_scale,
                    bias ? bias->data() : nullptr, escale ? escale->data() : nullptr, norm, w_scale,
                    ref_ids, ref_w);

    int case_fails = 0;
    for (size_t i = 0; i < ref_ids.size(); ++i) {
        if (gpu_ids[i] != ref_ids[i] || !near(gpu_w[i], ref_w[i])) {
            if (case_fails < 4) {
                std::fprintf(stderr, "route gate=4 mismatch [%s] idx=%zu: gpu=(%d, %.8g) ref=(%d, %.8g)\n",
                             label, i, gpu_ids[i], gpu_w[i], ref_ids[i], ref_w[i]);
            }
            ++case_fails;
        }
    }
    return case_fails;
}

static int test_route_gate4(g::Stream stream) {
    int fails = 0;
    // 1. Grid sweep: n_expert in {64, 128, 256}, n_used = 8, rows in {1, 2, 4, 8},
    //    cache_bias in {0.0, 0.5, 1.0, 8.0, 16.0} with partial cache (~35% cached).
    for (int ne : {64, 128, 256}) {
        const int n_used = 8;
        for (int rows : {1, 2, 4, 8}) {
            std::vector<float> logits(size_t(rows) * size_t(ne));
            for (int r = 0; r < rows; ++r) {
                for (int e = 0; e < ne; ++e) {
                    const double x = double(r * 131 + e * 17 + ne * 3);
                    logits[size_t(r) * size_t(ne) + size_t(e)] =
                        float(4.5 * std::sin(x * 0.23) + 2.25 * std::cos(x * 0.71) - 0.015 * double(e % 29));
                }
            }
            for (float cb : {0.0f, 0.5f, 1.0f, 8.0f, 16.0f}) {
                std::vector<float> bias(size_t(ne), 0.0f);
                for (int e = 0; e < ne; ++e) {
                    if ((e * 7 + 3) % 10 < 3) bias[size_t(e)] = cb;
                }
                fails += check_route_gate4_case(stream, "grid-partial", logits, ne, n_used, rows,
                                                1.0f, &bias, nullptr, true, 0.0f);
            }
            // Also verify bias == nullptr and 0-cached / all-cached match gate == 0 exactly!
            std::vector<float> zero_bias(size_t(ne), 0.0f);
            std::vector<float> all_bias(size_t(ne), 8.0f);
            fails += check_route_gate4_case(stream, "null-bias", logits, ne, n_used, rows,
                                            1.0f, nullptr, nullptr, true, 0.0f);
            fails += check_route_gate4_case(stream, "zero-cached", logits, ne, n_used, rows,
                                            1.0f, &zero_bias, nullptr, true, 0.0f);
            fails += check_route_gate4_case(stream, "all-cached", logits, ne, n_used, rows,
                                            1.0f, &all_bias, nullptr, true, 0.0f);

            // Compare gate=4 (0-cached and all-cached) directly against GPU gate=0 (unbiased softmax).
            Dev d_lg(logits.size() * sizeof(float)), d_all(all_bias.size() * sizeof(float));
            d_lg.put(logits.data(), logits.size() * sizeof(float));
            d_all.put(all_bias.data(), all_bias.size() * sizeof(float));
            Dev id0(size_t(rows) * n_used * 4), w0(size_t(rows) * n_used * 4);
            Dev id4(size_t(rows) * n_used * 4), w4(size_t(rows) * n_used * 4);
            p::route_rows(d_lg.f(), ne, n_used, rows, 0, 1.0f, nullptr, nullptr, true, 0.0f, id0.i32(), w0.f(), stream);
            p::route_rows(d_lg.f(), ne, n_used, rows, p::kGateSoftmaxLogitAdd, 1.0f, d_all.f(), nullptr, true, 0.0f,
                          id4.i32(), w4.f(), stream);
            ck(g::stream_synchronize(stream));
            const auto g_id0 = id0.read_i32(size_t(rows) * n_used), g_id4 = id4.read_i32(size_t(rows) * n_used);
            const auto g_w0 = w0.read(size_t(rows) * n_used), g_w4 = w4.read(size_t(rows) * n_used);
            for (size_t i = 0; i < g_id0.size(); ++i) {
                if (g_id0[i] != g_id4[i] || !near(g_w0[i], g_w4[i])) ++fails;
            }
        }
    }

    // 2. Extreme logit gaps (-120 vs +10) with cache_bias = 16.0 and huge bias = 150.0:
    //    Must never produce NaN or 0-sum underflow, and must match CPU route_cached().
    {
        const int ne = 256, n_used = 8, rows = 4;
        std::vector<float> logits(size_t(rows) * size_t(ne), -135.0f);
        std::vector<float> bias16(size_t(ne), 0.0f);
        std::vector<float> bias150(size_t(ne), 0.0f);
        for (int e = 0; e < 8; ++e) {
            const int id = 11 + e * 29;
            bias16[size_t(id)] = 16.0f;
            bias150[size_t(id)] = 150.0f;
        }
        // Row 0: cached experts at -120, uncached experts at +10 (cache_bias=16 selects uncached +10 + 7 cached;
        //        bias=150 selects ALL 8 cached -120 experts over +10, where global exp(-120-10) would underflow to 0!)
        for (int r = 0; r < rows; ++r) {
            float* lg = logits.data() + size_t(r) * size_t(ne);
            lg[3] = 10.0f;
            if (r == 1) { lg[7] = 10.0f; lg[9] = 9.5f; }
            for (int e = 0; e < 8; ++e) {
                const int id = 11 + e * 29;
                lg[id] = (r == 2) ? (-120.0f - 0.25f * float(e)) : -120.0f;
            }
            if (r == 3) {
                // Uncached experts at -105, cached at -120 -> with cache_bias=16, -120+16=-104 beats -105!
                for (int e = 0; e < ne; ++e) lg[e] = -105.0f;
                for (int e = 0; e < 8; ++e) lg[11 + e * 29] = -120.0f;
            }
        }
        fails += check_route_gate4_case(stream, "extreme-bias16", logits, ne, n_used, rows,
                                        1.0f, &bias16, nullptr, true, 0.0f);
        fails += check_route_gate4_case(stream, "extreme-bias150-all-low", logits, ne, n_used, rows,
                                        1.0f, &bias150, nullptr, true, 0.0f);
    }

    // 3. Exact tie-breaking: lower expert index MUST win on equal biased score (both equal raw logits and
    //    cross-boundary cached vs uncached exact ties where unbiased weights differ!).
    {
        const int ne = 128, n_used = 8, rows = 2;
        std::vector<float> logits(size_t(rows) * size_t(ne), -5.0f);
        std::vector<float> bias(size_t(ne), 0.0f);
        // Row 0: 12 experts all have biased score == 3.0f, alternating cached (raw=2.0, bias=1.0) and uncached (raw=3.0, bias=0.0).
        const int tied[12] = {5, 19, 31, 32, 33, 63, 64, 65, 95, 96, 111, 127};
        for (int i = 0; i < 12; ++i) {
            const int e = tied[i];
            if ((i & 1) == 0) {
                logits[size_t(e)] = 2.0f;
                bias[size_t(e)] = 1.0f;
            } else {
                logits[size_t(e)] = 3.0f;
                bias[size_t(e)] = 0.0f;
            }
        }
        // Row 1: all 128 experts tied at biased score 0.0f (cached at -1.0f, uncached at 0.0f) -> experts 0..7 must win!
        for (int e = 0; e < ne; ++e) {
            logits[size_t(ne) + size_t(e)] = (bias[size_t(e)] > 0.0f) ? -1.0f : 0.0f;
        }
        fails += check_route_gate4_case(stream, "tie-break", logits, ne, n_used, rows,
                                        1.0f, &bias, nullptr, true, 0.0f);
    }

    // 4. Non-unit in_scale, escale, and w_scale with gate == 4.
    {
        const int ne = 64, n_used = 8, rows = 2;
        std::vector<float> logits(size_t(rows) * size_t(ne)), bias(size_t(ne), 0.0f), escale(static_cast<size_t>(ne));
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = float(std::sin(double(i) * 0.41) * 3.0);
        for (int e = 0; e < ne; ++e) {
            bias[size_t(e)] = (e % 3 == 0) ? 0.75f : 0.0f;
            escale[size_t(e)] = 0.5f + 0.02f * float(e);
        }
        fails += check_route_gate4_case(stream, "scaled", logits, ne, n_used, rows,
                                        0.5f, &bias, &escale, true, 2.5f);
    }

    // 5. Degenerate rows (all-NaN, all--inf, sparse finite) must never emit OOB ids or NaN weights.
    {
        const int ne = 64, n_used = 8, rows = 3;
        std::vector<float> logits(size_t(rows) * size_t(ne), -INFINITY);
        std::vector<float> bias(size_t(ne), 1.0f);
        for (int e = 0; e < ne; ++e) logits[size_t(e)] = NAN;
        // Row 2: only 3 finite logits, all negative -> their softmax weights must sum to 1 without pollution from empty slots.
        logits[2 * size_t(ne) + 5] = -10.0f;
        logits[2 * size_t(ne) + 17] = -11.0f;
        logits[2 * size_t(ne) + 42] = -10.0f;
        Dev d_lg(logits.size() * sizeof(float)), d_bias(bias.size() * sizeof(float));
        Dev d_ids(size_t(rows) * size_t(n_used) * sizeof(int32_t)), d_w(size_t(rows) * size_t(n_used) * sizeof(float));
        d_lg.put(logits.data(), logits.size() * sizeof(float));
        d_bias.put(bias.data(), bias.size() * sizeof(float));
        p::route_rows(d_lg.f(), ne, n_used, rows, p::kGateSoftmaxLogitAdd, 1.0f, d_bias.f(), nullptr, true, 0.0f,
                      d_ids.i32(), d_w.f(), stream);
        ck(g::stream_synchronize(stream));
        const auto ids = d_ids.read_i32(size_t(rows) * size_t(n_used));
        const auto w = d_w.read(size_t(rows) * size_t(n_used));
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= ne || !std::isfinite(w[i])) ++fails;
        }
        double sum2 = 0.0;
        for (int k = 0; k < n_used; ++k) sum2 += w[2 * size_t(n_used) + size_t(k)];
        if (!near(float(sum2), 1.0)) ++fails;
    }

    // 6. Invalid gate validation: gate < 0 and gate > 4 must still throw std::invalid_argument.
    {
        Dev d_lg(64 * 4), d_ids(8 * 4), d_w(8 * 4);
        for (int bad_gate : {-1, 5}) {
            bool threw = false;
            try {
                p::route_rows(d_lg.f(), 64, 8, 1, bad_gate, 1.0f, nullptr, nullptr, true, 0.0f,
                              d_ids.i32(), d_w.f(), stream);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) ++fails;
        }
    }
    return fails;
}
int main() {
    int fails = 0;
    g::Stream stream; ck(g::stream_create(&stream));
    for(int n : {17,256,769,4096}) {
        const int rows=3, outputs=12, group=4, stride=n+7;
        std::vector<float> x(rows*3*n), w(outputs*n), scale(n), bias(n);
        for(size_t i=0;i<x.size();++i) x[i]=std::sin(double(i)*.37f);
        for(size_t i=0;i<w.size();++i) w[i]=std::cos(double(i)*.21f)*.03f;
        for(int i=0;i<n;++i) { scale[i]=.7f+.01f*(i%7); bias[i]=.01f*(i%3); }
        Dev dx(x.size()*4), dw(w.size()*4), ds(n*4), db(n*4), dy(rows*stride*4);
        dx.put(x.data(),x.size()*4); dw.put(w.data(),w.size()*4); ds.put(scale.data(),n*4); db.put(bias.data(),n*4);
        for(int kind=0;kind<2;++kind) {
            if(kind) p::layer_norm(dx.f(),ds.f(),db.f(),dy.f(),n,rows,1e-5,stream);
            else p::rms_norm(dx.f(),ds.f(),dy.f(),n,rows,1e-5,stream,stride);
            ck(g::stream_synchronize(stream)); auto y=dy.read(rows*stride);
            for(int r=0;r<rows;++r) {
                double mean=0,ss=0;
                if(kind) { for(int i=0;i<n;++i) mean+=x[r*n+i]; mean/=n; }
                for(int i=0;i<n;++i) { double z=x[r*n+i]-mean; ss+=z*z; }
                for(int i=0;i<n;++i) fails+=!near(y[r*(kind?n:stride)+i],(x[r*n+i]-mean)/std::sqrt(ss/n+1e-5)*scale[i]+(kind?bias[i]:0));
            }
        }
        for(int bf=0;bf<2;++bf) {
            std::vector<uint16_t> bits(w.size()); std::vector<float> weights=w;
            if(bf) {
                for(size_t i=0;i<w.size();++i) { uint32_t v; std::memcpy(&v,&w[i],4); bits[i]=v>>16; v &= 0xffff0000; std::memcpy(&weights[i],&v,4); }
                dw.put(bits.data(),bits.size()*2);
                p::gemv_bf16(static_cast<uint16_t*>(dw.ptr),dx.f(),dy.f(),n,outputs,group,rows,stream);
            } else p::gemv_f32(dw.f(),dx.f(),dy.f(),n,outputs,group,rows,stream);
            ck(g::stream_synchronize(stream)); auto y=dy.read(rows*outputs);
            for(int r=0;r<rows;++r) for(int o=0;o<outputs;++o) {
                double sum=0; for(int i=0;i<n;++i) sum+=double(weights[o*n+i])*x[(r*3+o/group)*n+i];
                fails+=!near(y[r*outputs+o],sum);
            }
        }
        p::axpy(dx.f(),.25f,dy.f(),n,false,stream); p::axpy(dx.f(),.5f,dy.f(),n,true,stream);
        p::add_bias(db.f(),dy.f(),n,1,stream); p::softcap(dy.f(),n,2,stream);
        ck(g::stream_synchronize(stream)); auto y=dy.read(n);
        for(int i=0;i<n;++i) fails+=!near(y[i],2*std::tanh((.75*x[i]+bias[i])/2));
    }
    // Extended parity: poly_gemv_v4_1 / r2 / r4 / r8 (group == no, ni == 2048) with NaN-initialized output
    {
        const int ni = 2048, no = 257;
        std::vector<float> wf(size_t(no) * ni);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::cos(double(i) * 0.17) * 0.025f;
        std::vector<uint16_t> wbf(wf.size());
        std::vector<float> wf_bf(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            uint32_t u; std::memcpy(&u, &wf[i], 4);
            wbf[i] = uint16_t(u >> 16);
            u &= 0xffff0000u;
            std::memcpy(&wf_bf[i], &u, 4);
        }
        Dev dwf(wf.size() * 4), dwbf(wbf.size() * 2);
        dwf.put(wf.data(), wf.size() * 4);
        dwbf.put(wbf.data(), wbf.size() * 2);
        for (bool opt : {false, true}) {
            g::metal::set_optimize(opt);
            for (int rows : {1, 2, 3, 4, 5, 8}) {
                std::vector<float> x(size_t(rows) * ni);
                for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(double(i) * 0.31 + rows);
                std::vector<float> nan_y(size_t(rows) * no, NAN);
                Dev dx(x.size() * 4), dy(nan_y.size() * 4);
                dx.put(x.data(), x.size() * 4);
                for (int bf = 0; bf < 2; ++bf) {
                    dy.put(nan_y.data(), nan_y.size() * 4);
                    if (bf) p::gemv_bf16(static_cast<uint16_t*>(dwbf.ptr), dx.f(), dy.f(), ni, no, no, rows, stream);
                    else p::gemv_f32(dwf.f(), dx.f(), dy.f(), ni, no, no, rows, stream);
                    ck(g::stream_synchronize(stream));
                    auto y = dy.read(size_t(rows) * no);
                    const auto& wr = bf ? wf_bf : wf;
                    for (int r = 0; r < rows; ++r) {
                        for (int o = 0; o < no; ++o) {
                            double sum = 0;
                            for (int i = 0; i < ni; ++i) sum += double(wr[size_t(o) * ni + i]) * x[size_t(r) * ni + i];
                            fails += !near(y[size_t(r) * no + o], sum);
                        }
                    }
                }
            }
        }
        g::metal::set_optimize(true);
    }
    // Extended parity: moe_sum (vectorized poly_moe_sum_v4 K=8 fast path, general K, and scalar fallback)
    for (bool opt : {false, true}) {
        g::metal::set_optimize(opt);
        for (int n : {17, 256, 2048}) {
            for (int used : {1, 4, 8, 10}) {
                for (int rows : {1, 2, 4}) {
                    std::vector<float> x(size_t(rows) * used * n);
                    std::vector<float> w(size_t(rows) * used);
                    std::vector<float> acc0(size_t(rows) * n);
                    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(double(i) * 0.23 + used);
                    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.1f + 0.07f * std::cos(double(i) * 0.51);
                    for (size_t i = 0; i < acc0.size(); ++i) acc0[i] = std::cos(double(i) * 0.13) * 0.5f;
                    Dev dx(x.size() * 4), dw(w.size() * 4), dacc(acc0.size() * 4);
                    dx.put(x.data(), x.size() * 4);
                    dw.put(w.data(), w.size() * 4);
                    dacc.put(acc0.data(), acc0.size() * 4);
                    p::moe_sum(dx.f(), dw.f(), dacc.f(), n, used, rows, stream);
                    ck(g::stream_synchronize(stream));
                    auto got = dacc.read(acc0.size());
                    for (int r = 0; r < rows; ++r) {
                        for (int c = 0; c < n; ++c) {
                            double ref = acc0[size_t(r) * n + c];
                            for (int k = 0; k < used; ++k)
                                ref += double(w[size_t(r) * used + k]) * x[size_t(r * used + k) * n + c];
                            fails += !near(got[size_t(r) * n + c], ref);
                        }
                    }
                }
            }
        }
    }
    g::metal::set_optimize(true);
    fails += test_route_gate4(stream);
    ck(g::stream_destroy(stream));
    std::printf("poly basic CPU-reference mismatches: %d\n",fails);
    return fails ? 1 : 0;
}
