// tools/vision/own/own_reader.cpp - see own_reader.h
#include "own_reader.h"

#include "cpu_caps.h"
#include "strata/core/vision_shm.hpp"
#include "vit_cpu.h"
#include "vit_ref.h"
#ifdef STRATA_VIT_GPU
#include "vit_gpu.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <thread>
#include <unordered_map>

namespace strata_vit {

namespace {

// "ENC <image> <out>" or "ENCS <in_spec> <out_spec>": split at the last space before the output spec
bool parse_two_after(const std::string& line, const char* prefix, std::string& a, std::string& b) {
    if (line.rfind(prefix, 0) != 0) return false;
    const std::string rest = line.substr(std::strlen(prefix));
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    a = rest.substr(0, sp);
    b = rest.substr(sp + 1);
    return !a.empty() && !b.empty();
}

bool parse_inshm(const std::string& line, std::string& name, size_t& bytes) {
    if (line.rfind("INSHM ", 0) != 0) return false;
    const std::string rest = line.substr(6);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    name = rest.substr(0, sp);
    const std::string bstr = rest.substr(sp + 1);
    if (name.empty() || bstr.empty()) return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(bstr.c_str(), &end, 10);
    if (end == bstr.c_str() || *end != '\0' || v == 0 || v > (1ULL << 31)) return false;
    bytes = (size_t) v;
    return true;
}

bool parse_shm_in_spec(const std::string& spec, std::string& name, size_t& bytes) {
    if (spec.rfind("shm:", 0) != 0) return false;
    const std::string body = spec.substr(4);
    const size_t col = body.rfind(':');
    if (col == std::string::npos || col == 0) return false;
    name = body.substr(0, col);
    const std::string bstr = body.substr(col + 1);
    if (name.empty() || bstr.empty()) return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(bstr.c_str(), &end, 10);
    if (end == bstr.c_str() || *end != '\0' || v == 0 || v > (1ULL << 31)) return false;
    bytes = (size_t) v;
    return true;
}

struct SveRec {
    int nx, ny;
    std::vector<float> rows;
};

// MiniCPM-V 4.7: the overview and the slices through the tower one at a time, written as poly.10's reader wrote mtmd's canvas chunk: one record
// per tile, and after each tile but the last one 1x1 record per text separator (</image><slice> after the overview, </slice><slice> between two
// slices of a row, </slice>\n<slice> at the end of a row), each a row of v.tok_embd_sep.  No token limit applies: the tiling bounds a picture.
template <class Enc>
bool encode_tiles_recs(const ImageU8& src, const VitGeometry& g, const std::vector<float>& seps, Enc& encode, std::vector<SveRec>& recs, int& n_all,
                       int& nx0, int& ny0, std::string& err) {
    TiledImage ti;
    if (!prepare_tiles(src, g, ti, err)) { err = "the image could not be preprocessed (" + err + ")"; return false; }
    recs.clear();
    auto sep = [&](const std::vector<int>& idx) {
        for (int i : idx) recs.push_back({1, 1, std::vector<float>(seps.begin() + (ptrdiff_t) i * g.out_dim, seps.begin() + (ptrdiff_t) (i + 1) * g.out_dim)});
    };
    const int tiles = 1 + (int) ti.slices.size();
    for (int k = 0; k < tiles; ++k) {
        if (k == 1) sep({0, 1});
        else if (k > 1) sep((k - 2) % ti.grid_x == ti.grid_x - 1 ? std::vector<int>{2, 3, 1} : std::vector<int>{2, 1});
        SveRec r;
        if (!encode(k == 0 ? ti.overview : ti.slices[(size_t) k - 1], r.rows, r.nx, r.ny, err)) { err = "the vision encoder failed (" + err + ")"; return false; }
        recs.push_back(std::move(r));
    }
    n_all = 0;
    for (const SveRec& r : recs) n_all += r.nx * r.ny;
    nx0 = recs[0].nx;
    ny0 = recs[0].ny;
    return true;
}

bool write_recs_to_file(const std::string& path, int out_dim, const std::vector<SveRec>& recs, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "cannot write " + path; return false; }
    bool ok = true;
    for (const SveRec& r : recs) {
        const int n = r.nx * r.ny;
        const int32_t hdr[5] = {0x31455653, n, r.nx, r.ny, out_dim};
        ok = ok && std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(r.rows.data(), sizeof(float) * (size_t) out_dim, (size_t) n, f) == (size_t) n;
    }
    std::fclose(f);
    if (!ok) { err = "short write to " + path; return false; }
    return true;
}

bool write_recs_to_shm(const std::string& out_name, int out_dim, const std::vector<SveRec>& recs, size_t total_bytes,
                       std::unordered_map<std::string, strata::vision_shm::ShmRegion>& held, std::string& err) {
    strata::vision_shm::ShmRegion reg;
    if (!reg.create(out_name, total_bytes, false, err)) return false;
    uint8_t* dst = (uint8_t*) reg.ptr;
    size_t off = 0;
    for (const SveRec& r : recs) {
        const int n = r.nx * r.ny;
        const int32_t hdr[5] = {0x31455653, n, r.nx, r.ny, out_dim};
        std::memcpy(dst + off, hdr, sizeof hdr);
        off += sizeof hdr;
        const size_t fbytes = sizeof(float) * (size_t) out_dim * (size_t) n;
        std::memcpy(dst + off, r.rows.data(), fbytes);
        off += fbytes;
    }
    reg.unmap_view();
#if defined(_WIN32)
    held[out_name] = std::move(reg);
#else
    (void) held;
#endif
    return true;
}

}  // namespace

bool own_reader_inject_failure(const char* point) {
    const char* v = std::getenv("STRATA_VIT_TEST_FAIL");
    return v && point && std::string(v) == point;
}

int own_reader_run(const OwnReaderOptions& o) {
    using clock = std::chrono::steady_clock;
    const auto load_t0 = clock::now();
    // every return before READY goes through here: an "ERR ..." line (the server then starts the CPU reader where this was the GPU one)
    auto fail = [](const std::string& msg, int code) {
        std::printf("ERR %s\n", msg.c_str());
        std::fflush(stdout);
        return code;
    };
    const std::string injected = " (injected for a test: STRATA_VIT_TEST_FAIL)";
#ifndef STRATA_VIT_GPU
    if (o.gpu) return fail("this build has no GPU backend for the own tower", 3);
#endif
    Gguf gg;
    VitGeometry geo;
    std::string err;
    if (!gg.open(o.mmproj, err) || !vit_geometry_from_gguf(gg, geo, err) || !vit_geometry_supported(geo, err))
        return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
    std::vector<float> seps;   // minicpmv4_7: the separator rows written between a picture's tiles
    if (geo.minicpmv()) {
        const GgufTensorInfo* t = gg.tensor("v.tok_embd_sep");
        seps.resize((size_t) t->nelem());
        if (!gg.read_f32(*t, seps.data(), err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
    }
    int threads = o.threads;
    std::unique_ptr<VitRef> cpu;
    std::unique_ptr<VitCpu> fast;
#ifdef STRATA_VIT_GPU
    std::unique_ptr<VitGpu> gpu;
    if (o.gpu) {
        std::string why;
        if (geo.head_dim > kVitGpuMaxHeadDim)
            return fail("this picture reader file has attention heads of size " + std::to_string(geo.head_dim) + "; the GPU picture reader handles up to " +
                            std::to_string(kVitGpuMaxHeadDim) + " (the CPU picture reader reads it)", 1);
        if (own_reader_inject_failure("gpu")) return fail("this picture reader found no GPU" + injected, 3);
        if (!VitGpu::available(why)) return fail("this picture reader found no GPU (" + why + ")", 3);
        gpu.reset(new VitGpu());
        // buffers for the warm-up picture below (2048 x 2048: 4,096 tokens at most, fewer under a lower limit): claimed now, before READY.  A larger limit
        // (the app allows up to 16,384 image tokens) grows them when such a picture comes: slower for that picture, never an error.
        // (MiniCPM-V reads a picture tile by tile, each about one slice: twice a slice's patches leaves room for the stretched shapes)
        const int tokens = std::min(o.max_tokens > 0 ? o.max_tokens : geo.max_tokens, 4096);
        const int side = geo.minicpmv() ? geo.slice_size / geo.patch : 0;
        if (!gpu->load(gg, geo, 0, geo.minicpmv() ? 2 * side * side : tokens * 4, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        if (own_reader_inject_failure("load")) return fail("cannot load the vision encoder " + o.mmproj + injected, 1);   // after the load: its memory is freed on return
    }
#endif
    if (!o.gpu) {
        // the CPU path of the own tower is the fast tower (VitCpu); STRATA_VIT_CPU=ref selects the float32 reference (VitRef: the oracle, for tests)
        const char* sel = std::getenv("STRATA_VIT_CPU");
        if (!(sel && std::string(sel) == "ref")) {
            fast.reset(new VitCpu());
            if (!fast->load(gg, geo, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        } else {
            cpu.reset(new VitRef());
            if (!cpu->load(gg, geo, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        }
        if (own_reader_inject_failure("load")) return fail("cannot load the vision encoder " + o.mmproj + injected, 1);
        if (threads <= 0) threads = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    }
    std::fprintf(stderr, "strata-vision: own tower (%s, %d layers, width %d) loaded in %.1f s, %s\n", geo.projector.c_str(), geo.layers, geo.width,
                 std::chrono::duration<double>(clock::now() - load_t0).count(), o.gpu ? "on the GPU" : ("on the CPU, " + std::to_string(threads) + " threads").c_str());
    auto encode = [&](const PreparedImage& prep, std::vector<float>& rows, int& nx, int& ny, std::string& e) {
#ifdef STRATA_VIT_GPU
        if (gpu) return gpu->encode(prep, rows, nx, ny, e);
#endif
        if (fast) return fast->encode(prep, threads, rows, nx, ny, e);
        return cpu->encode(prep, threads, rows, nx, ny, e);
    };
#ifdef STRATA_VIT_GPU
    if (gpu) {   // warm up at the largest picture before READY: the work buffers are taken now, not at the first real picture
        const auto w0 = clock::now();
        ImageU8 gray;
        gray.w = gray.h = 2048;
        gray.rgb.assign((size_t) 2048 * 2048 * 3, 128);
        PreparedImage wp;
        TiledImage wt;
        std::vector<float> rows;
        int nx = 0, ny = 0;
        err.clear();
        if (own_reader_inject_failure("warmup")) err = "out of GPU memory" + injected;
        const bool prepared = err.empty() && (geo.minicpmv() ? prepare_tiles(gray, geo, wt, err) : prepare_image(gray, geo, o.min_tokens, o.max_tokens, wp, err));
        if (prepared && geo.minicpmv()) wp = std::move(wt.overview);
        if (prepared && encode(wp, rows, nx, ny, err))
            std::fprintf(stderr, "strata-vision: warmed up at %d image tokens in %.1f s, %.0f MiB of GPU memory\n", nx * ny,
                         std::chrono::duration<double>(clock::now() - w0).count(), (double) gpu->device_bytes() / 1048576.0);
        else
            return fail("the vision encoder failed its warm-up (" + err + ")", 1);
    }
#endif
    std::printf("READY %d own shm=1\n", geo.out_dim);   // the third word names the reader (a server reads only the start: "READY")
    std::fflush(stdout);

    strata::vision_shm::ShmRegion in_shm;
    std::unordered_map<std::string, strata::vision_shm::ShmRegion> held_handles;

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        if (line.rfind("REL ", 0) == 0) {
            const std::string out_name = line.substr(4);
            held_handles.erase(out_name);
            continue;
        }
        if (line.rfind("INSHM ", 0) == 0) {
            std::string shm_name;
            size_t shm_bytes = 0;
            if (!parse_inshm(line, shm_name, shm_bytes)) {
                std::printf("ERR expected: INSHM <name> <bytes>\n");
                std::fflush(stdout);
                continue;
            }
            if (!in_shm.create(shm_name, shm_bytes, true, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            std::printf("OK %zu\n", shm_bytes);
            std::fflush(stdout);
            continue;
        }
        std::string img, out;
        const bool is_encs = parse_two_after(line, "ENCS ", img, out);
        if (!is_encs && !parse_two_after(line, "ENC ", img, out)) {
            std::printf("ERR expected: ENC <image> <output> or ENCS <in_spec> <out_spec>\n");
            std::fflush(stdout);
            continue;
        }
        const auto t0 = clock::now();
        ImageU8 src;
        PreparedImage prep;
        bool decoded = false;
        if (is_encs && img.rfind("shm:", 0) == 0) {
            std::string in_name;
            size_t in_bytes = 0;
            if (!parse_shm_in_spec(img, in_name, in_bytes)) {
                std::printf("ERR bad input shm spec %s\n", img.c_str());
                std::fflush(stdout);
                continue;
            }
            if (in_shm.ptr && in_shm.name == in_name) {
                if (in_bytes > in_shm.size) {
                    std::printf("ERR input shm %s smaller than %zu bytes\n", in_name.c_str(), in_bytes);
                    std::fflush(stdout);
                    continue;
                }
                decoded = image_decode((const uint8_t*) in_shm.ptr, in_bytes, src, err);
            } else {
                strata::vision_shm::ShmView tmp_view;
                if (!strata::vision_shm::ShmView::open(in_name, in_bytes, tmp_view, err)) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
                decoded = image_decode((const uint8_t*) tmp_view.ptr, in_bytes, src, err);
            }
            if (!decoded) {
                std::printf("ERR cannot decode the image (%s)\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
        } else {
            if (!image_load_file(img, src, err)) {
                std::printf("ERR cannot read the image %s\n", img.c_str());
                std::fflush(stdout);
                continue;
            }
        }
        const bool out_is_shm = is_encs && out.rfind("shm:", 0) == 0;
        const std::string out_target = out_is_shm ? out.substr(4) : out;
        if (geo.minicpmv()) {
            std::vector<SveRec> recs;
            int n = 0, nx0 = 0, ny0 = 0;
            if (!encode_tiles_recs(src, geo, seps, encode, recs, n, nx0, ny0, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            const size_t total_bytes = recs.size() * 20 + (size_t) n * (size_t) geo.out_dim * sizeof(float);
            const bool wrote = out_is_shm
                ? write_recs_to_shm(out_target, geo.out_dim, recs, total_bytes, held_handles, err)
                : write_recs_to_file(out_target, geo.out_dim, recs, err);
            if (!wrote) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
            if (is_encs) std::printf("OK %d %d %d %.0f %zu\n", n, nx0, ny0, ms, total_bytes);
            else std::printf("OK %d %d %d %.0f\n", n, nx0, ny0, ms);
            std::fflush(stdout);
            continue;
        }
        if (!prepare_image(src, geo, o.min_tokens, o.max_tokens, prep, err)) { std::printf("ERR the image could not be preprocessed (%s)\n", err.c_str()); std::fflush(stdout); continue; }
        const int n_expect = (prep.w / geo.align()) * (prep.h / geo.align());
        // never silently produce many times the budget (I7, #3690): over the limit (a rounding margin of an eighth) the picture is refused
        if (o.max_tokens > 0 && n_expect > o.max_tokens + o.max_tokens / 8) {
            std::printf("ERR the picture became %d image tokens, over the limit of %d (vision.max_tokens); send a smaller picture or raise the limit\n", n_expect,
                        o.max_tokens);
            std::fflush(stdout);
            continue;
        }
        std::vector<float> rows;
        int nx = 0, ny = 0;
        if (std::getenv("STRATA_VIT_PROF"))
            std::fprintf(stderr, "vit-prof: read + decode + prepare %.2f ms\n", std::chrono::duration<double, std::milli>(clock::now() - t0).count());
        if (!encode(prep, rows, nx, ny, err)) { std::printf("ERR the vision encoder failed (%s)\n", err.c_str()); std::fflush(stdout); continue; }
        const int n = nx * ny;
        const size_t total_bytes = 20 + sizeof(float) * (size_t) geo.out_dim * (size_t) n;
        if (out_is_shm) {
            strata::vision_shm::ShmRegion reg;
            if (!reg.create(out_target, total_bytes, false, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            const int32_t hdr[5] = {0x31455653, n, nx, ny, geo.out_dim};
            uint8_t* dst = (uint8_t*) reg.ptr;
            std::memcpy(dst, hdr, sizeof hdr);
            std::memcpy(dst + sizeof hdr, rows.data(), total_bytes - sizeof hdr);
            reg.unmap_view();
#if defined(_WIN32)
            held_handles[out_target] = std::move(reg);
#endif
        } else {
            FILE* f = std::fopen(out_target.c_str(), "wb");
            if (!f) { std::printf("ERR cannot write %s\n", out_target.c_str()); std::fflush(stdout); continue; }
            const int32_t hdr[5] = {0x31455653, n, nx, ny, geo.out_dim};
            const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(rows.data(), sizeof(float) * (size_t) geo.out_dim, (size_t) n, f) == (size_t) n;
            std::fclose(f);
            if (!ok) { std::printf("ERR short write to %s\n", out_target.c_str()); std::fflush(stdout); continue; }
        }
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        if (is_encs) std::printf("OK %d %d %d %.0f %zu\n", n, nx, ny, ms, total_bytes);
        else std::printf("OK %d %d %d %.0f\n", n, nx, ny, ms);
        std::fflush(stdout);
    }
    held_handles.clear();
    in_shm.close();
    return 0;
}

}  // namespace strata_vit
