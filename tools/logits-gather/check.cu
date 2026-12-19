// Standalone 4-rank logits-gather prototype: correctness (bit-exact vs CPU
// reference) and timing. Driver API only, one process, four primary contexts.
//
// Build:  nvcc -ptx -arch=sm_120 -O3 -o logits_gather.ptx logits_gather.cu
//         g++ -O2 -o check check.cu -lcuda
// Run:    ./check logits_gather.ptx
//
// Nothing here is allowed to work around a peer-write failure: if a kernel
// faults writing to an owner's VA the harness reports the faulting call and
// stops.

#include <cuda.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const int NP = 4;
static const unsigned kLocalPacks = 8080u;  // 32320 FP32 / 4
static const unsigned kRows[3] = {1u, 8u, 32u};
static const int kIters = 50;
static const double kDeadlineSec = 60.0;

static CUdevice dev[NP];
static CUcontext ctx[NP];
static CUmodule mod[NP];
static CUfunction fn[NP];
static CUstream stream_[NP];
static CUevent ev_start[NP], ev_stop[NP];

// Shared allocation table: "register each allocation's VA and size".
struct Mapped {
  int rank;
  CUdeviceptr va;
  size_t size;
  const char* kind;
};
static std::vector<Mapped> g_table;

static CUdeviceptr src_va[NP][3];
static CUdeviceptr out_va[NP][3];
static CUdeviceptr sig_va[NP][3];

[[noreturn]] static void fail(CUresult r, const char* expr, const char* file, int line) {
  const char* name = "?";
  const char* str = "?";
  cuGetErrorName(r, &name);
  cuGetErrorString(r, &str);
  fprintf(stderr, "FAIL %s:%d  %s  ->  %s (%d): %s\n", file, line, expr, name, (int)r, str);
  fflush(stderr);
  exit(1);
}
#define CK(x) do { CUresult _r = (x); if (_r != CUDA_SUCCESS) fail(_r, #x, __FILE__, __LINE__); } while (0)

// ---------------------------------------------------------------- sha256 ---
struct Sha256 {
  uint32_t s[8];
  uint64_t total;
  uint8_t buf[64];
  size_t n;

  static uint32_t ror(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }

  void init() {
    static const uint32_t iv[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    memcpy(s, iv, sizeof iv);
    total = 0;
    n = 0;
  }
  void block(const uint8_t* p) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) |
             ((uint32_t)p[4 * i + 2] << 8) | (uint32_t)p[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
      uint32_t ch = (e & f) ^ (~e & g);
      uint32_t t1 = h + S1 + ch + K[i] + w[i];
      uint32_t S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
      uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + mj;
      h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    s[0] += a; s[1] += b; s[2] += c; s[3] += d; s[4] += e; s[5] += f; s[6] += g; s[7] += h;
  }
  void update(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    total += len;
    while (len) {
      size_t take = std::min(len, (size_t)64 - n);
      memcpy(buf + n, p, take);
      n += take; p += take; len -= take;
      if (n == 64) { block(buf); n = 0; }
    }
  }
  void final(uint8_t out[32]) {
    uint64_t bits = total * 8;
    uint8_t pad = 0x80;
    update(&pad, 1);
    uint8_t z = 0;
    while (n != 56) update(&z, 1);
    uint8_t lenbuf[8];
    for (int i = 0; i < 8; ++i) lenbuf[i] = (uint8_t)(bits >> (56 - 8 * i));
    update(lenbuf, 8);
    for (int i = 0; i < 8; ++i) {
      out[4 * i + 0] = (uint8_t)(s[i] >> 24);
      out[4 * i + 1] = (uint8_t)(s[i] >> 16);
      out[4 * i + 2] = (uint8_t)(s[i] >> 8);
      out[4 * i + 3] = (uint8_t)(s[i]);
    }
  }
};

static std::string sha256_hex(const void* data, size_t len) {
  Sha256 h;
  h.init();
  h.update(data, len);
  uint8_t d[32];
  h.final(d);
  char txt[65];
  for (int i = 0; i < 32; ++i) snprintf(txt + 2 * i, 3, "%02x", d[i]);
  return std::string(txt);
}

static std::string sha256_hex_file(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "FAIL cannot open %s\n", path); exit(1); }
  Sha256 h;
  h.init();
  std::vector<uint8_t> buf(1 << 20);
  size_t got;
  while ((got = fread(buf.data(), 1, buf.size(), f)) > 0) h.update(buf.data(), got);
  fclose(f);
  uint8_t d[32];
  h.final(d);
  char txt[65];
  for (int i = 0; i < 32; ++i) snprintf(txt + 2 * i, 3, "%02x", d[i]);
  return std::string(txt);
}

// ------------------------------------------------------------------ utils ---
static size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

static double now_ms() {
  using clock = std::chrono::steady_clock;
  static const clock::time_point t0 = clock::now();
  return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

static std::string read_text(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "FAIL cannot open %s\n", path); exit(1); }
  std::string s;
  char buf[65536];
  size_t got;
  while ((got = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, got);
  fclose(f);
  return s;
}

// Allocate `bytes` on `rank`'s device at VA hint `hint`, map it, and register
// it in the shared table. Access grants happen later, after every allocation
// in the table exists.
static CUdeviceptr alloc_mapped(int rank, CUdeviceptr hint, size_t bytes, const char* kind) {
  CUmemAllocationProp prop;
  memset(&prop, 0, sizeof prop);
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev[rank];

  size_t gran = 0;
  CK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  const size_t size = round_up(bytes, gran);
  CUmemGenericAllocationHandle handle;
  CK(cuMemCreate(&handle, size, &prop, 0));

  CUdeviceptr va = 0;
  CK(cuMemAddressReserve(&va, size, gran, hint, 0));
  CK(cuMemMap(va, size, 0, handle, 0));
  CK(cuMemRelease(handle));  // the mapping keeps the allocation alive

  g_table.push_back({rank, va, size, kind});
  if (hint != 0 && va != hint)
    fprintf(stderr, "note: VA hint 0x%llx ignored, got 0x%llx (%s, rank %d)\n",
            (unsigned long long)hint, (unsigned long long)va, kind, rank);
  return va;
}

// ------------------------------------------------------------- wait / poll ---
// Deadline-guarded completion check so a hung rendezvous is reported instead of
// blocking the process forever.
static void wait_streams(const std::string& tag) {
  bool done[NP] = {false, false, false, false};
  int pending = NP;
  const double t0 = now_ms();
  for (;;) {
    for (int r = 0; r < NP; ++r) {
      if (done[r]) continue;
      CK(cuCtxSetCurrent(ctx[r]));
      CUresult q = cuStreamQuery(stream_[r]);
      if (q == CUDA_SUCCESS) {
        done[r] = true;
        --pending;
      } else if (q != CUDA_ERROR_NOT_READY) {
        const char* name = "?";
        const char* str = "?";
        cuGetErrorName(q, &name);
        cuGetErrorString(q, &str);
        fprintf(stderr, "FAIL %s: cuStreamQuery(rank %d) -> %s (%d): %s\n", tag.c_str(), r, name, (int)q, str);
        fflush(stderr);
        printf("%s barrier=FAULT\n", tag.c_str());
        fflush(stdout);
        exit(1);
      }
    }
    if (pending == 0) return;
    if (now_ms() - t0 > kDeadlineSec * 1000.0) {
      printf("%s barrier=DEADLOCK waited_ms=%.0f\n", tag.c_str(), now_ms() - t0);
      fflush(stdout);
      fprintf(stderr, "FAIL %s: rendezvous did not complete within %.0fs\n", tag.c_str(), kDeadlineSec);
      exit(2);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

// ---------------------------------------------------------------- helpers ---
static int g_grid = 64;   // deliverable launch geometry is 64 x 1 x 1
static int g_dst = -1;    // probe: opaque destination selector passed via sig0
static int g_seq = 0;     // probe: one launch per destination, sequentially
static int g_fast = 0;    // fast variant: 4 dst launches + 1 rendezvous launch
static CUmodule fastmod[NP];
static CUfunction fndst[NP], fnrdv[NP];

static void launch_all(unsigned rows) {
  for (int r = 0; r < NP; ++r) {
    CK(cuCtxSetCurrent(ctx[r]));
    int c = 0;
    for (int i = 0; i < 3; ++i)
      if (kRows[i] == rows) c = i;
    CUdeviceptr src = src_va[r][c];
    CUdeviceptr o0 = out_va[0][c], o1 = out_va[1][c], o2 = out_va[2][c], o3 = out_va[3][c];
    CUdeviceptr s0 = sig_va[0][c], s1 = sig_va[1][c], s2 = sig_va[2][c], s3 = sig_va[3][c];
    unsigned rv = rows, packs = kLocalPacks, rankv = (unsigned)r;
    if (g_fast) {
      // one launch per destination (stream-ordered), then one rendezvous launch
      for (int m = 0; m < NP; ++m) {
        CUdeviceptr tgt = out_va[m][c];
        void* args[] = {&src, &tgt, &rv, &packs, &rankv};
        CK(cuLaunchKernel(fndst[r], (unsigned)g_grid, 1, 1, 256, 1, 1, 0, stream_[r], args,
                          nullptr));
      }
      void* rargs[] = {&s0, &s1, &s2, &s3, &rankv};
      // The Ember rendezvous is one CTA and one counter increment per rank
      // per launch, so the target is `old + 1` (not a gridDim epoch).
      CK(cuLaunchKernel(fnrdv[r], 1, 1, 1, 1, 1, 1, 0, stream_[r], rargs, nullptr));
      continue;
    }
    const int nlaunch = g_seq ? NP : 1;
    for (int m = 0; m < nlaunch; ++m) {
      if (g_seq || g_dst >= 0) {
        const CUdeviceptr sel = (CUdeviceptr)(g_seq ? m + 1 : g_dst + 1);
        s0 = s1 = s2 = s3 = sel;  // opaque selector, kernel must not dereference
      }
      void* args[] = {&src,  &o0,  &o1,  &o2,  &o3,  &s0,   &s1,   &s2,   &s3,
                      &rv,   &packs, &rankv};
      CK(cuLaunchKernel(fn[r], (unsigned)g_grid, 1, 1, 256, 1, 1, 0, stream_[r], args, nullptr));
    }
  }
}

static inline uint64_t xs_next(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

// Deterministic per-(rank,rows) pattern. The first 256 bytes are a fixed
// permutation loop so every byte value is present by construction; the rest is
// xorshift64 keyed on rank and rows.
static void fill_pattern(std::vector<uint8_t>& b, int rank, unsigned rows) {
  uint64_t s = 0x9E3779B97F4A7C15ULL ^ (0x100000001ULL * (uint64_t)(rank + 1)) ^
               (0x9E3779B1ULL * (uint64_t)rows) ^ ((uint64_t)rows << 40);
  for (size_t i = 0; i < b.size(); ++i) {
    uint64_t w = xs_next(s);
    b[i] = (uint8_t)(w ^ (w >> 8) ^ (w >> 16) ^ (w >> 24) ^ (w >> 32) ^ (w >> 40) ^
                     (w >> 48) ^ (w >> 56));
  }
  for (size_t i = 0; i < 256 && i < b.size(); ++i) b[i] = (uint8_t)(i + 91 * rank + 7 * rows);
}

static int distinct_bytes(const std::vector<uint8_t>& b) {
  bool seen[256] = {false};
  for (uint8_t v : b) seen[v] = true;
  int n = 0;
  for (bool x : seen) n += x ? 1 : 0;
  return n;
}

int main(int argc, char** argv) {
  const char* ptx_path = argc > 1 ? argv[1] : "logits_gather.ptx";
  // Optional: run a variant kernel from a probe PTX (timing attribution only).
  const char* kern = argc > 2 ? argv[2] : "fast";
  if (const char* g = getenv("GRID")) g_grid = atoi(g);
  if (const char* d = getenv("DST")) g_dst = atoi(d);
  if (const char* q = getenv("SEQ")) g_seq = atoi(q);
  g_fast = 1;
  const char* fast_ptx = getenv("FAST_PTX");
  if (!fast_ptx) fast_ptx = ptx_path;
  const std::string ptx = read_text(ptx_path);
  printf("ptx=%s ptx_bytes=%zu ptx_sha256=%s kernel=%s grid=%d\n", ptx_path, ptx.size(),
         sha256_hex_file(ptx_path).c_str(), kern, g_grid);
  if (g_fast)
    printf("fast_ptx=%s fast_ptx_sha256=%s mode=split_launch\n", fast_ptx,
           sha256_hex_file(fast_ptx).c_str());

  CK(cuInit(0));
  int drv = 0;
  CK(cuDriverGetVersion(&drv));
  printf("driver_version=%d\n", drv);

  for (int r = 0; r < NP; ++r) {
    CK(cuDeviceGet(&dev[r], r));
    char name[128] = {0};
    CK(cuDeviceGetName(name, sizeof name, dev[r]));
    int maj = 0, min = 0;
    CK(cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev[r]));
    CK(cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev[r]));
    CK(cuDevicePrimaryCtxRetain(&ctx[r], dev[r]));
    printf("rank=%d dev=%d name=\"%s\" cc=%d.%d\n", r, r, name, maj, min);
  }

  // Peer matrix + per-ordered-pair peer access enablement.
  printf("peer_matrix=");
  for (int a = 0; a < NP; ++a) {
    for (int b = 0; b < NP; ++b) {
      if (a == b) { printf("1"); continue; }
      int can = 0;
      CK(cuDeviceCanAccessPeer(&can, dev[a], dev[b]));
      printf("%d", can ? 1 : 0);
    }
    printf(a + 1 == NP ? "\n" : ",");
  }
  for (int a = 0; a < NP; ++a) {
    CK(cuCtxSetCurrent(ctx[a]));
    for (int b = 0; b < NP; ++b) {
      if (a == b) continue;
      CUresult pr = cuCtxEnablePeerAccess(ctx[b], 0);
      const char* name = "?";
      cuGetErrorName(pr, &name);
      printf("peer_enable src=%d dst=%d -> %s%s\n", a, b, name,
             (pr == CUDA_SUCCESS || pr == CUDA_ERROR_TOO_MANY_PEERS) ? "" : " (nonsuccess)");
    }
  }

  // Modules, functions, streams, events.
  for (int r = 0; r < NP; ++r) {
    CK(cuCtxSetCurrent(ctx[r]));
    CK(cuModuleLoadData(&mod[r], ptx.c_str()));
    if (!g_fast) CK(cuModuleGetFunction(&fn[r], mod[r], kern));
    CK(cuStreamCreate(&stream_[r], CU_STREAM_NON_BLOCKING));
    CK(cuEventCreate(&ev_start[r], CU_EVENT_DEFAULT));
    CK(cuEventCreate(&ev_stop[r], CU_EVENT_DEFAULT));
    if (!g_fast) {
      int maxThreads = 0;
      CK(cuFuncGetAttribute(&maxThreads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn[r]));
      printf("module rank=%d %s max_threads=%d\n", r, kern, maxThreads);
    }
    if (g_fast) {
      const std::string fptx = read_text(fast_ptx);
      CK(cuModuleLoadData(&fastmod[r], fptx.c_str()));
      CK(cuModuleGetFunction(&fndst[r], fastmod[r], "ember_logits_gather_dst"));
      CK(cuModuleGetFunction(&fnrdv[r], fastmod[r], "ember_logits_gather_rendezvous"));
    }
  }

  // ---- allocate the whole table (all three row counts), then grant access ----
  for (int c = 0; c < 3; ++c) {
    const unsigned rows = kRows[c];
    const size_t src_bytes = (size_t)rows * kLocalPacks * 16;
    const size_t out_bytes = (size_t)rows * 4 * kLocalPacks * 16 + 4096;
    for (int r = 0; r < NP; ++r) {
      CK(cuCtxSetCurrent(ctx[r]));
      const CUdeviceptr base = 0x10000000000ULL + (CUdeviceptr)r * 0x1000000000ULL +
                               (CUdeviceptr)c * 0x100000000ULL;
      src_va[r][c] = alloc_mapped(r, base, src_bytes, "src");
      out_va[r][c] = alloc_mapped(r, base + 0x10000000ULL, out_bytes, "out");
      sig_va[r][c] = out_va[r][c] + (CUdeviceptr)rows * 4 * kLocalPacks * 16;
    }
  }

  printf("va_table entries=%zu\n", g_table.size());
  for (const Mapped& m : g_table)
    printf("  va_rank=%d kind=%s va=0x%llx size=%zu\n", m.rank, m.kind,
           (unsigned long long)m.va, m.size);

  CUmemAccessDesc descs[NP];
  memset(descs, 0, sizeof descs);
  for (int d = 0; d < NP; ++d) {
    descs[d].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    descs[d].location.id = dev[d];
    descs[d].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  }
  for (const Mapped& m : g_table) {
    for (int d = 0; d < NP; ++d) {
      CK(cuCtxSetCurrent(ctx[d]));
      CUresult ar = cuMemSetAccess(m.va, m.size, descs, NP);
      if (ar != CUDA_SUCCESS) {
        if (d == m.rank) {
          // Owner-context grant must work: without it the whole test is moot.
          fail(ar, "cuMemSetAccess(owner ctx, 4 descs)", __FILE__, __LINE__);
        } else {
          const char* name = "?";
          cuGetErrorName(ar, &name);
          printf("  set_access_from_ctx=%d va=0x%llx -> %s (owner grant already in place)\n", d,
                 (unsigned long long)m.va, name);
        }
      }
    }
  }
  printf("set_access=all_4_devices ok (%zu allocations)\n", g_table.size());

  int total_mismatch = 0;
  bool all_done = true;
  std::string first_sha;

  for (int c = 0; c < 3; ++c) {
    const unsigned rows = kRows[c];
    const size_t src_bytes = (size_t)rows * kLocalPacks * 16;
    const size_t logits_bytes = (size_t)rows * 4 * kLocalPacks * 16;

    // --- deterministic source data, uploaded per rank ---
    std::vector<uint8_t> src_host[NP];
    for (int r = 0; r < NP; ++r) {
      src_host[r].resize(src_bytes);
      fill_pattern(src_host[r], r, rows);
      CK(cuCtxSetCurrent(ctx[r]));
      CK(cuMemcpyHtoD(src_va[r][c], src_host[r].data(), src_bytes));
    }
    printf("rows=%u src_bytes_per_rank=%zu logits_bytes_per_rank=%zu bytevalues=", rows,
           src_bytes, logits_bytes);
    for (int r = 0; r < NP; ++r) printf("%d%s", distinct_bytes(src_host[r]), r + 1 == NP ? "\n" : ",");

    // --- CPU reference: plain concatenation of the four shards ---
    std::vector<uint8_t> ref(logits_bytes);
    for (unsigned row = 0; row < rows; ++row)
      for (int r = 0; r < NP; ++r)
        memcpy(ref.data() + ((size_t)row * 4 + r) * kLocalPacks * 16,
               src_host[r].data() + (size_t)row * kLocalPacks * 16, (size_t)kLocalPacks * 16);

    // --- correctness launch: outputs prefilled with 0xAA, counters zeroed ---
    for (int r = 0; r < NP; ++r) {
      CK(cuCtxSetCurrent(ctx[r]));
      CK(cuMemsetD8Async(out_va[r][c], 0xAA, logits_bytes, stream_[r]));
      CK(cuMemsetD32Async(sig_va[r][c], 0, 1, stream_[r]));
    }
    launch_all(rows);
    wait_streams("rows=" + std::to_string(rows));

    std::vector<uint8_t> got[NP];
    unsigned mism = 0;
    size_t first_bad = (size_t)-1;
    int first_bad_rank = -1;
    for (int r = 0; r < NP; ++r) {
      got[r].resize(logits_bytes);
      CK(cuCtxSetCurrent(ctx[r]));
      CK(cuMemcpyDtoH(got[r].data(), out_va[r][c], logits_bytes));
      size_t m = 0;
      for (size_t i = 0; i < logits_bytes; ++i)
        if (got[r][i] != ref[i]) {
          if (first_bad == (size_t)-1) { first_bad = i; first_bad_rank = r; }
          ++m;
        }
      mism += (unsigned)m;
      // Padding after the 4-byte counter must be untouched (buffer is zeroed here).
      uint8_t tail[4096];
      CK(cuMemcpyDtoH(tail, sig_va[r][c] + 4, sizeof tail - 4));
      unsigned tail_bad = 0;
      for (size_t i = 0; i < sizeof tail - 4; ++i) tail_bad += tail[i] != 0;
      unsigned counter = 0;
      CK(cuMemcpyDtoH(&counter, sig_va[r][c], 4));
      const std::string sh = sha256_hex(got[r].data(), logits_bytes);
      if (first_sha.empty()) first_sha = sha256_hex(ref.data(), logits_bytes);
      printf("  rank=%d rows=%u mismatches=%zu sha256=%s counter=%u tail_nonzero=%u\n", r, rows,
             m, sh.c_str(), counter, tail_bad);
      if (tail_bad) total_mismatch += (int)tail_bad;
    }
    const std::string ref_sha = sha256_hex(ref.data(), logits_bytes);
    if (first_bad != (size_t)-1)
      printf("  first_mismatch_rank=%d byte=%zu got=0x%02x want=0x%02x\n", first_bad_rank, first_bad,
             first_bad_rank == -1 ? 0u : got[first_bad_rank][first_bad], ref[first_bad]);
    total_mismatch += (int)mism;

    // --- timing: 50 iterations, events per launch, outputs dirtied each time ---
    std::vector<double> per_rank_ms[NP];
    std::vector<double> wall_ms;
    for (int it = 0; it < kIters; ++it) {
      const double w0 = now_ms();
      for (int r = 0; r < NP; ++r) {
        CK(cuCtxSetCurrent(ctx[r]));
        CK(cuMemsetD8Async(out_va[r][c], 0xAA, logits_bytes, stream_[r]));
        CK(cuEventRecord(ev_start[r], stream_[r]));
      }
      launch_all(rows);
      for (int r = 0; r < NP; ++r) {
        CK(cuCtxSetCurrent(ctx[r]));
        CK(cuEventRecord(ev_stop[r], stream_[r]));
      }
      wait_streams("rows=" + std::to_string(rows) + " iter=" + std::to_string(it));
      wall_ms.push_back(now_ms() - w0);
      for (int r = 0; r < NP; ++r) {
        CK(cuCtxSetCurrent(ctx[r]));
        float ms = 0.f;
        CK(cuEventElapsedTime(&ms, ev_start[r], ev_stop[r]));
        per_rank_ms[r].push_back(ms);
      }
    }
    double best_median = 0.0;
    for (int r = 0; r < NP; ++r) {
      std::vector<double> v = per_rank_ms[r];
      std::sort(v.begin(), v.end());
      const double med = v[v.size() / 2];
      if (r == 0) best_median = med;
      printf("  rank=%d rows=%u median_ms=%.4f min_ms=%.4f\n", r, rows, med, v.front());
    }
    std::vector<double> wv = wall_ms;
    std::sort(wv.begin(), wv.end());
    printf("rows=%u mismatches=%u sha=%s median_ms=%.4f wall_ms=%.4f iters=%d barrier=ok\n", rows,
           mism, ref_sha.c_str(), best_median, wv[wv.size() / 2], kIters);
    if (mism) all_done = false;

    // --- optional: raw fabric benchmark with cuMemcpyPeerAsync (rows=32 only) ---
    if (c == 2 && argc > 3 && strcmp(argv[3], "fabric") == 0) {
      const int nPeer = 3;
      for (int pat = 1; pat <= 3; ++pat) {  // 1: ring, 2: all peers, 3: all peers at once
        std::vector<double> el[NP];
        double wsum = 0;
        int iters = pat == 3 ? 10 : 20;
        for (int it = 0; it < iters; ++it) {
          const double w0 = now_ms();
          for (int r = 0; r < NP; ++r) {
            CK(cuCtxSetCurrent(ctx[r]));
            CK(cuEventRecord(ev_start[r], stream_[r]));
            for (int k = 1; k <= nPeer; ++k) {
              if (pat == 1 && k != 1) continue;  // ring only
              if (pat == 3 && it % nPeer != k - 1) continue;  // one peer at a time
              const int p = (r + k) & 3;
              CK(cuMemcpyPeerAsync(out_va[p][2] + (size_t)r * src_bytes, ctx[p], src_va[r][2],
                                   ctx[r], src_bytes, stream_[r]));
            }
            CK(cuEventRecord(ev_stop[r], stream_[r]));
          }
          wait_streams("fabric pat=" + std::to_string(pat));
          wsum += now_ms() - w0;
          for (int r = 0; r < NP; ++r) {
            CK(cuCtxSetCurrent(ctx[r]));
            float ms = 0.f;
            CK(cuEventElapsedTime(&ms, ev_start[r], ev_stop[r]));
            el[r].push_back(ms);
          }
        }
        double maxmed = 0;
        for (int r = 0; r < NP; ++r) {
          std::sort(el[r].begin(), el[r].end());
          maxmed = std::max(maxmed, el[r][el[r].size() / 2]);
        }
        const double remote_bytes = (double)NP * (pat == 3 ? 1 : nPeer) * src_bytes;
        const double per_iter_ms = wsum / iters;
        printf("fabric pat=%d peers_per_rank=%d remote_MB=%.2f median_ms=%.4f "
               "aggregate_GBs=%.2f\n",
               pat, pat == 3 ? 1 : nPeer, remote_bytes / 1e6, maxmed,
               remote_bytes / (maxmed * 1e6));
      }
    }
  }

  printf("%s\n", (all_done && total_mismatch == 0) ? "PASS" : "FAIL");
  fflush(stdout);
  return (all_done && total_mismatch == 0) ? 0 : 3;
}
