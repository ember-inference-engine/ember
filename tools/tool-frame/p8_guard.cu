// Offline qualification of a C1/P8 device handoff. No model or request state is mutated.
// Input: private P8G2/G3 stream from the Rust scalar-mask replay. CUDA 13+, little endian.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

using Word = uint32_t;
static constexpr Word miss = UINT32_MAX, width = 8, words = 4040;
struct Window {
    Word mode, depth, ids[width - 1], k, hints[width - 1], arm;
    Word splice_modes[width];
};
struct Tables {
    Word bound;
    const Word *valid, *plain, *stop_row; // stop_row has zero bits for the request's stops
    const Word *neutral_safe; // G3 only: ordinary or invisible, including invisible stops
};
// A hit writes hint_rows exact rows, stop_rows stop masks, then neutral rows.
// A miss is always {miss, 0}, including in the qualification readback.
struct Decision { Word hint_rows, stop_rows; };

__host__ __device__ static bool bit(const Word *map, Word id) {
    return (map[id / 32] >> (id % 32)) & 1u;
}

// Window-local image, independent of any previous request. First k+1 words
// point to rows. Sparse rows carry a base bit and one offset per 32 words;
// nonempty groups carry a membership bitmap followed by the exceptional words.
// Guard and writer use the same constant-time lookup, without unpacking on host.
static constexpr Word groups = (words + 31) / 32, dense = 2, constant = 3;
static void pack(const Word *src, Word n, std::vector<Word> &image) {
    image.clear();
    image.resize(n);
    for (Word r = 0; r < n; ++r) {
        const Word *row = src + r * words;
        Word prev = 0;
        while (prev < r && std::memcmp(src + prev * words, row, words * 4)) ++prev;
        if (prev < r) { image[r] = image[prev]; continue; }
        // The last word may be vocabulary padding, not the row's typical value.
        unsigned zeros = 0, ones = 0;
        for (Word i = 0; i < words; ++i) {
            zeros += row[i] == 0;
            ones += row[i] == UINT32_MAX;
        }
        const Word off = image.size(), base = zeros > ones ? 0 : UINT32_MAX;
        image[r] = off;
        image.resize(off + 1 + groups, 0);
        image[off] = base != 0;
        for (Word i = 0; i < words; i += 32) {
            Word mask = 0;
            for (Word j = 0; j < 32 && i+j < words; ++j)
                mask |= Word(row[i+j] != base) << j;
            if (!mask) continue;
            image[off + 1 + i/32] = image.size() - off;
            image.push_back(mask);
            for (; mask; mask &= mask-1) image.push_back(row[i + __builtin_ctz(mask)]);
            if (image.size() - off >= words + 1) {
                image.resize(off + 1);
                image[off] = dense;
                image.insert(image.end(), row, row + words);
                break;
            }
        }
        if (image.size() == off + 1 + groups) {
            image.resize(off + 1);
            image[off] = constant + (base != 0);
        }
    }
}
__host__ __device__ static Word hint_word(const Word *image, Word r, Word i) {
    const Word *row = image + image[r];
    const Word tag = row[0];
    if (tag == dense) return row[1+i];
    if (tag >= constant) return -(tag - constant);
    const Word offset = row[1+i/32];
    if (!offset) return -tag;
    const Word mask = row[offset], bit = 1u << (i%32);
    if (!(bit & mask)) return -tag;
#ifdef __CUDA_ARCH__
    return row[offset + 1 + __popc(mask & (bit-1))];
#else
    return row[offset + 1 + __builtin_popcount(mask & (bit-1))];
#endif
}
// Called only after checking every proposed ID, including IDs beyond a veto.
__host__ __device__ static Word compact_tail(Tables t, const Window &w, Word j, Word mode) {
    if (mode != 1 && mode != 2) return miss;
    for (Word i = j; i < w.depth; ++i) {
        const Word id = w.ids[i];
        if (mode == 1 && w.arm == 2) {
            if (!bit(t.neutral_safe, id)) return miss;
            continue;
        }
        if (!bit(t.stop_row, id)) return mode == 2 ? i - j + 1 : miss;
        if (!bit(t.plain, id)) return miss;
    }
    return mode == 2 ? w.depth - j + 1 : 0;
}

__host__ __device__ static bool hint_allows(const Word *rows, Word j, Word id) {
    return (hint_word(rows, j, id / 32) >> (id % 32)) & 1u;
}

__host__ __device__ static Decision choose(Tables t, const Window &w, const Word *rows) {
    if (w.depth >= width || w.k > w.depth) return {miss, 0};
    for (Word i = 0; i < w.depth; ++i)
        if (w.ids[i] >= t.bound || !bit(t.valid, w.ids[i])) return {miss, 0};
    if (w.arm == 0) {
        const Word n = compact_tail(t, w, 0, w.mode);
        if (n != miss) return {0, n};
    } else if (w.arm == 1) {
        for (Word j = 0; j < w.depth; ++j) {
            // A veto fixes the current row even when the chain has no further hint.
            if (!hint_allows(rows, j, w.ids[j])) return {j + 1, 0};
            if (j == w.k || w.ids[j] != w.hints[j]) return {miss, 0};
        }
        return {w.depth + 1, 0};
    } else {
        for (Word j = 0; ; ++j) {
            const Word n = compact_tail(t, w, j, w.splice_modes[j]);
            if (n != miss) return {j, n};
            if (j == w.k || w.ids[j] != w.hints[j] || !hint_allows(rows, j, w.ids[j])) break;
        }
    }
    return {miss, 0};
}

__host__ __device__ static Word plane_word(Decision d, const Word *rows, const Word *stop_row, Word i) {
    const Word r = i / words;
    if (r < d.hint_rows) return hint_word(rows, r, i % words);
    if (r < d.hint_rows + d.stop_rows) return stop_row[i % words];
    return UINT32_MAX;
}

__global__ void guard(Tables tables, const Window *frame, const Word *rows, Decision *selected,
                      cudaGraphConditionalHandle handle) {
    const Decision d = choose(tables, *frame, rows);
    *selected = d;
    cudaGraphSetConditional(handle, d.hint_rows != miss);
}
__global__ void write_plane(const Decision *selected, const Word *stop_row, const Word *rows, Word *plane) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width * words) plane[i] = plane_word(*selected, rows, stop_row, i);
}

[[noreturn]] static void fail(const char *s) {
    std::fprintf(stderr, "p8_guard: %s\n", s);
    std::exit(1);
}
static void check(cudaError_t err) { if (err != cudaSuccess) fail(cudaGetErrorString(err)); }
static void read(std::istream &f, void *p, size_t n) {
    if (n && !f.read(static_cast<char *>(p), n)) fail("short guard stream");
}
template<class T> static T *device(size_t count) {
    T *p;
    check(cudaMalloc(&p, count * sizeof(T)));
    return p;
}
static Word *upload(const std::vector<Word> &v) {
    Word *p = device<Word>(v.size());
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(Word), cudaMemcpyHostToDevice));
    return p;
}
static cudaGraphNode_t kernel(cudaGraph_t graph, void *func, void **args, unsigned grid, unsigned block) {
    cudaKernelNodeParams p{};
    p.func = func; p.kernelParams = args; p.gridDim = dim3(grid); p.blockDim = dim3(block);
    cudaGraphNode_t node;
    check(cudaGraphAddKernelNode(&node, graph, nullptr, 0, &p));
    return node;
}

int main(int argc, char **argv) {
    if (argc != 3 || (std::strcmp(argv[1], "--cpu") && std::strcmp(argv[1], "--cuda")))
        fail("usage: p8_guard --cpu|--cuda private.p8g");
    const bool gpu = !std::strcmp(argv[1], "--cuda");
    std::ifstream f(argv[2], std::ios::binary);
    char magic[4];
    Word bound, active, nstops;
    read(f, magic, 4); read(f, &bound, 4); read(f, &active, 4); read(f, &nstops, 4);
    const bool g3 = !std::memcmp(magic, "P8G3", 4);
    if ((!g3 && std::memcmp(magic, "P8G2", 4)) || active != words * 32 || !bound || bound > active || nstops > bound)
        fail("incompatible tokenizer/plane extent");
    std::vector<Word> valid((bound + 31) / 32), plain(valid.size()), stops(words, UINT32_MAX);
    read(f, valid.data(), valid.size() * 4); read(f, plain.data(), plain.size() * 4);
    std::vector<Word> neutral_safe(g3 ? valid.size() : 0);
    read(f, neutral_safe.data(), neutral_safe.size() * sizeof(Word));
    for (Word i = 0; i < nstops; ++i) {
        Word id; read(f, &id, 4);
        if (id >= bound || !bit(valid.data(), id)) fail("invalid stop id");
        stops[id / 32] &= ~(1u << (id % 32));
    }
    Tables t{bound, valid.data(), plain.data(), stops.data(), neutral_safe.data()};
    Window *frame = nullptr;
    Decision *selected = nullptr;
    Word *plane = nullptr, *device_rows = nullptr;
    std::vector<Word> rows(width * words);
    std::vector<Word> packed;
    packed.reserve(width * (words + 2) + 33); // at most one overshooting group before dense fallback
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    std::vector<Word> received(gpu ? width * words : 0);
    if (gpu) {
        t = {bound, upload(valid), upload(plain), upload(stops), g3 ? upload(neutral_safe) : nullptr};
        frame = device<Window>(1); selected = device<Decision>(1); plane = device<Word>(width * words);
        device_rows = device<Word>(width * (words + 2));
        check(cudaGraphCreate(&graph, 0));
        cudaGraphConditionalHandle handle;
        check(cudaGraphConditionalHandleCreate(&handle, graph, 0, 0));
        void *guard_args[] = {&t, &frame, &device_rows, &selected, &handle};
        auto parent = kernel(graph, (void *)guard, guard_args, 1, 1);
        cudaGraphNodeParams branch{};
        branch.type = cudaGraphNodeTypeConditional;
        branch.conditional.handle = handle;
        branch.conditional.type = cudaGraphCondTypeIf;
        branch.conditional.size = 1;
        cudaGraphNode_t condition;
        check(cudaGraphAddNode(&condition, graph, &parent, nullptr, 1, &branch));
        void *writer_args[] = {&selected, &t.stop_row, &device_rows, &plane};
        kernel(branch.conditional.phGraph_out[0], (void *)write_plane, writer_args,
               (width * words + 255) / 256, 256);
        check(cudaGraphInstantiate(&exec, graph, 0));
    }
    size_t count = 0, hits[3]{}, either = 0, incremental = 0;
    size_t raw_bytes = 0, packed_bytes = 0, splice_mode_bytes = 0;
    while (f.peek() != std::char_traits<char>::eof()) {
        Window w{};
        Word expected[2];
        read(f, &w.mode, 4); read(f, &w.depth, 4); read(f, expected, 4);
        if (w.depth >= width || w.mode > 2 || (expected[0] != miss && expected[0] > w.depth + 1))
            fail("bad window descriptor");
        read(f, w.ids, w.depth * 4);
        read(f, &w.k, 4); read(f, expected + 1, 4);
        if (w.k > w.depth || (expected[1] != miss && (!expected[1] || expected[1] > w.k + 1)))
            fail("bad hint descriptor");
        read(f, w.hints, w.k * 4);
        const size_t row_bytes = (w.k + 1) * words * sizeof(Word);
        read(f, rows.data(), row_bytes);
        Decision want[3] = {{miss, 0}, {expected[1], 0}, {miss, 0}};
        if (expected[0] != miss) want[0] = {0, expected[0]};
        const size_t mode_bytes = (w.k + 1) * sizeof(Word);
        if (g3) {
            read(f, w.splice_modes, mode_bytes);
            for (Word j = 0; j <= w.k; ++j)
                if (w.splice_modes[j] > 2) fail("invalid splice mode");
            Word j, n;
            read(f, &j, 4); read(f, &n, 4);
            if (j == miss ? n != 0 : (j > w.k || n > w.depth - j + 1))
                fail("bad expected splice decision");
            want[2] = {j, n};
            splice_mode_bytes += mode_bytes;
        }
        for (Word i = 0; i < w.k; ++i)
            if (w.hints[i] >= bound || !bit(valid.data(), w.hints[i])) fail("invalid hint id");
        pack(rows.data(), w.k + 1, packed);
        for (Word i = 0; i < (w.k + 1) * words; ++i)
            if (hint_word(packed.data(), i / words, i % words) != rows[i]) fail("lossy hint image");
        raw_bytes += row_bytes;
        packed_bytes += packed.size() * sizeof(Word);
        if (gpu) check(cudaMemcpy(device_rows, packed.data(), packed.size() * sizeof(Word), cudaMemcpyHostToDevice));
        for (Word arm = 0; arm < (g3 ? 3u : 2u); ++arm) {
            w.arm = arm;
            Decision got;
            if (gpu) {
                check(cudaMemset(plane, 0xa5, width * words * 4));
                const size_t frame_bytes = offsetof(Window, splice_modes) + (arm == 2 ? mode_bytes : 0);
                check(cudaMemcpy(frame, &w, frame_bytes, cudaMemcpyHostToDevice));
                check(cudaGraphLaunch(exec, nullptr));
                // Qualification readbacks are AFTER the entire graph, never a midpoint.
                check(cudaMemcpy(&got, selected, sizeof(got), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(received.data(), plane, received.size() * 4, cudaMemcpyDeviceToHost));
            } else got = choose(t, w, packed.data());
            const Decision d = want[arm];
            if (got.hint_rows != d.hint_rows || got.stop_rows != d.stop_rows)
                fail("guard decision disagrees with replay");
            if (got.hint_rows == miss && !gpu) continue; // no CPU writer on fallback
            for (Word i = 0; i < width * words; ++i) {
                const Word r = i / words;
                const Word reference = d.hint_rows == miss ? 0xa5a5a5a5u :
                    r < d.hint_rows ? rows[i] :
                    r - d.hint_rows < d.stop_rows ? stops[i % words] : UINT32_MAX;
                const Word actual = gpu ? received[i] : plane_word(got, packed.data(), stops.data(), i);
                if (actual != reference) fail("plane disagrees with scalar replay");
            }
            hits[arm] += got.hint_rows != miss;
        }
        ++count; either += expected[0] != miss || expected[1] != miss;
        incremental += want[2].hint_rows != miss && expected[0] == miss && expected[1] == miss;
    }
    if (f.bad() || !count) fail("unreadable or empty guard stream");
    if (gpu) {
        check(cudaGraphExecDestroy(exec)); check(cudaGraphDestroy(graph));
        for (const Word *p : {t.valid, t.plain, t.stop_row}) check(cudaFree((void *)p));
        if (g3) check(cudaFree((void *)t.neutral_safe));
        check(cudaFree(plane)); check(cudaFree(selected)); check(cudaFree(frame));
        check(cudaFree(device_rows));
    }
    if (g3) {
        const size_t all = either + incremental;
        std::printf("mode=%s windows=%zu compact=%zu hint=%zu splice=%zu compact_hint_union=%zu "
                    "union=%zu incremental=%zu misses=%zu\n",
                    argv[1]+2, count, hits[0], hits[1], hits[2], either, all, incremental, count-all);
        // Only the modes go to the guard; the two expected words stay with the oracle.
        const size_t table = neutral_safe.size() * sizeof(Word);
        std::printf("splice_descriptor_bytes=%zu resident_class_bytes=%zu splice_stream_overhead_bytes=%zu\n",
                    splice_mode_bytes, table, table + splice_mode_bytes + count * 2 * sizeof(Word));
    } else {
        std::printf("mode=%s windows=%zu compact=%zu hint=%zu union=%zu misses=%zu\n",
                    argv[1]+2, count, hits[0], hits[1], either, count-either);
    }
    std::printf("dense_hint_bytes=%zu encoded_hint_bytes=%zu (independent frames, including row offsets)\n",
                raw_bytes, packed_bytes);
}
