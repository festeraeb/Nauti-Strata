// metal/tests/wrap_ranges_test.cpp - Context::wrap_ranges() with an unaligned excluded middle span
// (e.g. per_layer_token_embd.weight in a Gyro GGUF): rounding inward to [ceil(ple_off), floor(ple_end))
// keeps tensors touching either side of the excluded span (such as token_embd.weight) mapped and readable on GPU.
#include "mtl_rt.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

static std::vector<std::pair<size_t, size_t>> ple_wrap_ranges(size_t map_bytes, size_t ple_off, size_t ple_bytes, size_t pg,
                                                              size_t& head, size_t& tail) {
    std::vector<std::pair<size_t, size_t>> ranges;
    head = std::min<size_t>((ple_off + pg - 1) / pg * pg, map_bytes);
    tail = std::min<size_t>((ple_off + ple_bytes) / pg * pg, map_bytes);
    if (head < tail) {
        if (head > 0) ranges.push_back({0, head});
        if (tail < map_bytes) ranges.push_back({tail, map_bytes});
    }
    return ranges;
}

int main() {
    mtl::Context cx;
    const size_t pg = 16384;
    const size_t total = 16 * pg;

    // Small unaligned span (< 2 pages): no interior pages to exclude -> empty ranges (falls back to wrap())
    {
        size_t head = 0, tail = 0;
        const auto tiny = ple_wrap_ranges(total, 3 * pg + 4096, pg, pg, head, tail);
        check(tiny.empty() && head >= tail, "tiny unaligned span emits no inverted range");
    }

    // Normal unaligned middle span: rounding inward keeps neighboring tensors on both sides inside the wrapped ranges.
    const size_t ple_off = 3 * pg + 4096;
    const size_t ple_bytes = 7 * pg;   // ends at 10 * pg + 4096 (unaligned)
    const size_t ple_end = ple_off + ple_bytes;
    size_t head = 0, tail = 0;
    const auto ranges = ple_wrap_ranges(total, ple_off, ple_bytes, pg, head, tail);
    check(ranges.size() == 2 && head == 4 * pg && tail == 10 * pg, "inward page rounding [ceil(off), floor(end))");
    check(head >= ple_off && tail <= ple_end && head < tail, "excluded span stays strictly inside PLE tensor");

    char path[] = "/tmp/wrap_ranges_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0 || ftruncate(fd, (off_t) total) != 0) {
        std::printf("FAIL cannot create temp file\n");
        return 1;
    }
    unlink(path);
    void* map = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        std::printf("FAIL mmap\n");
        close(fd);
        return 1;
    }

    const int lib = cx.compile({"wrap_probe.metal"});
    const mtl::Pipeline pipe = cx.pipeline(lib, "probe_copy");
    mtl::Buffer wr = cx.wrap_ranges(map, ranges);
    const uint32_t m = 256;
    mtl::Buffer dst = cx.alloc(2 * m * 4), par = cx.alloc(8);
    auto* P = par.as<uint32_t>();
    P[0] = m;
    P[1] = m;

    int bad = 0;
    // Test tensor ending right at ple_off, tensor starting right at ple_end (token_embd.weight position), and page-0 / tail.
    for (size_t off : {size_t(0), ple_off - 2 * m * 4, ple_end, total - 2 * m * 4}) {
        auto* f = reinterpret_cast<float*>(static_cast<uint8_t*>(map) + off);
        for (uint32_t i = 0; i < m; ++i) {
            f[i] = 100.0f + (float) (off / 256) + (float) i;
            f[m + i] = -200.0f - (float) (off / 256) - (float) i;
        }
        std::memset(dst.ptr, 0, dst.bytes);
        mtl::Dispatch d;
        d.p = &pipe;
        d.args = {mtl::Arg::B(wr, off), mtl::Arg::B(dst), mtl::Arg::B(par)};
        d.grid[0] = m / 64;
        d.tg[0] = 64;
        cx.run({d});
        const float* o = dst.as<float>();
        for (uint32_t i = 0; i < m; ++i)
            bad += o[i] != f[i] || o[m + i] != f[m + i];
    }
    check(bad == 0, "wrap_ranges(): tensors touching unaligned excluded PLE span read bit-identically on GPU");

    cx.free(wr);
    cx.free(dst);
    cx.free(par);
    munmap(map, total);
    close(fd);
    std::printf(failures ? "FAILED\n" : "PASS\n");
    return failures ? 1 : 0;
}
