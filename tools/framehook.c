/* Capture the scheduler's request frame, and identify which graph it launches.
 *
 * Flare dlopens libcuda and resolves entry points with dlsym(handle, name), so
 * LD_PRELOAD interposition of a CUDA function never fires: dlsym on an explicit
 * handle returns that library's symbol. Interpose dlsym itself and hand back
 * wrappers for the names we care about. The real dlsym comes from dlvsym (a
 * different symbol), so there is no recursion trap.
 *
 *   gcc -shared -fPIC -O2 -o framehook.so framehook.c -ldl
 *   FRAME_LOG=/tmp/frame.log LD_PRELOAD=./framehook.so ./flare run ...
 *
 * Log lines:
 *   HtoD/HtoDAsync addr=0x.. len=.. data=<hex up to 512 B>
 *   NodeCount graph=0x.. nodes=..
 *   Instantiate exec=0x.. nodes=..
 *   GraphLaunch exec=0x.. nodes=..
 *
 * The node count identifies the graph: the manifest's execution rows give the
 * record counts, and a graph's kernel-node count is unique among the 88.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <sys/time.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static FILE *out;
static void parse_dump(void);
static void note_small_host(void *p, size_t n);
static void note_host(void *p, size_t n);
static void scan_host_for_token_v(int idx, int verbose);
static void scan_host_for_token(int idx);
static void dump_windows(int idx);
static void dump_dev_windows(int idx);
static void dump_dev_windows_tagged(const char *tag, int idx);
static void dump_host_windows_tagged(const char *tag, int idx);
static void hexdump_stream(const char *tag, uint64_t addr, const void *src, size_t n, void *stream);
static void parse_hostdump(void);
static void parse_hostwatch(void);
static void hw_bind_alloc(void *p, size_t n);
static void maybe_evdump(int n_ev);
static void watch_burst(void);
static void *(*real_dlsym_fn)(void *, const char *);
static void *g_cuda_handle;   /* handle the runtime dlopens libcuda with */

#define MAXG 1024
/* FRAME_WATCH="0xaddr[:interval_us]" samples 16 bytes of device memory from a
 * background thread and logs every change. A pipeline counter that a kernel
 * waits on moves *during* a launch, so nothing driven by stream or event syncs
 * can see it. */
static volatile int g_watch_run;
static unsigned long long g_watch_addr;
static long g_watch_us = 200;
static void *g_ctx;

static unsigned long long now_us(void) {
    struct timeval tv; gettimeofday(&tv, 0);
    return (unsigned long long)tv.tv_sec * 1000000ULL + tv.tv_usec;
}

/* Sample the watched window right after a graph launch: the launch is async, so
 * this lands inside the kernel's execution window without racing the runtime's
 * allocator. Bursts of 40 x g_watch_us. */
static void watch_burst(void) {
    static int (*real_dtoh)(void *, unsigned long long, size_t);
    if (!g_watch_run || !g_ctx) return;
    if (!g_cuda_handle) g_cuda_handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!real_dtoh && g_cuda_handle)
        real_dtoh = (int (*)(void *, unsigned long long, size_t))
            real_dlsym_fn(g_cuda_handle, "cuMemcpyDtoH_v2");
    if (!real_dtoh) return;
    static int (*setctx)(void *) = 0;
    if (!setctx && g_cuda_handle)
        setctx = (int (*)(void *)) real_dlsym_fn(g_cuda_handle, "cuCtxSetCurrent");
    if (setctx) setctx(g_ctx);
    unsigned char cur[16], prev[16];
    memset(prev, 0, sizeof(prev));
    fprintf(out, "Watch burst start addr=0x%llx\n", g_watch_addr);
    for (int i = 0; i < 40; i++) {
        if (real_dtoh(cur, g_watch_addr, 16) == 0 && memcmp(cur, prev, 16) != 0) {
            fprintf(out, "Watch t=%llu data=", now_us());
            for (int k = 0; k < 16; k++) fprintf(out, "%02x", cur[k]);
            fprintf(out, "\n");
            memcpy(prev, cur, 16);
        }
        usleep(g_watch_us);
    }
    fprintf(out, "Watch burst end\n");
    fflush(out);
}

static void *watch_thread(void *arg) {
    (void)arg;
    static int (*real_dtoh)(void *, unsigned long long, size_t);
    if (!g_cuda_handle) g_cuda_handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!real_dtoh && g_cuda_handle)
        real_dtoh = (int (*)(void *, unsigned long long, size_t))
            real_dlsym_fn(g_cuda_handle, "cuMemcpyDtoH_v2");
    if (!real_dtoh) return 0;
    while (g_watch_run && !g_ctx) usleep(1000);
    fprintf(out, "Watch start addr=0x%llx interval_us=%ld ctx=%p dtoh=%p\n",
            g_watch_addr, g_watch_us, g_ctx, (void *)real_dtoh);
    fflush(out);
    if (!g_ctx) return 0;
    {
        static int (*setctx)(void *) = 0;
        if (!setctx && g_cuda_handle)
            setctx = (int (*)(void *)) real_dlsym_fn(g_cuda_handle, "cuCtxSetCurrent");
        if (setctx) setctx(g_ctx);
    }
    unsigned char prev[16] = {0}, cur[16];
    int n = 0;
    while (g_watch_run && n < 4000) {
        if (real_dtoh(cur, g_watch_addr, 16) == 0) {
            if (memcmp(cur, prev, 16) != 0) {
                fprintf(out, "Watch t=%llu data=", now_us());
                for (int i = 0; i < 16; i++) fprintf(out, "%02x", cur[i]);
                fprintf(out, "\n");
                fflush(out);
                memcpy(prev, cur, 16);
                n++;
            }
        }
        usleep(g_watch_us);
    }
    return 0;
}

static unsigned long long g_graph[MAXG];
static unsigned long long g_nodes[MAXG];
static int g_ngraphs;
static unsigned long long g_exec[MAXG];
static unsigned long long g_exec_nodes[MAXG];
static int g_nexecs;

__attribute__((constructor)) static void init(void) {
    const char *p = getenv("FRAME_LOG");
    out = fopen(p ? p : "/tmp/frame.log", "a");
    if (!out) out = stderr;
    real_dlsym_fn = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    if (!real_dlsym_fn)
        real_dlsym_fn = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    fprintf(out, "# framehook pid=%d\n", (int)getpid());
    parse_dump();
    parse_hostdump();
    parse_hostwatch();
    {
        const char *w = getenv("FRAME_WATCH");
        if (w && *w) {
            char *end = 0;
            g_watch_addr = strtoull(w, &end, 0);
            if (end && *end == ':') g_watch_us = strtol(end + 1, 0, 0);
            g_watch_run = 1;   /* sampled in cuGraphLaunch, see watch_burst */
        }
    }
    fflush(out);
}

static int graph_index(unsigned long long g) {
    for (int i = 0; i < g_ngraphs; i++)
        if (g_graph[i] == g) return i;
    if (g_ngraphs < MAXG) {
        g_graph[g_ngraphs] = g;
        g_nodes[g_ngraphs] = 0;
        return g_ngraphs++;
    }
    return -1;
}

static int exec_index(unsigned long long e) {
    for (int i = 0; i < g_nexecs; i++)
        if (g_exec[i] == e) return i;
    return -1;
}

static void hexdump(const char *tag, uint64_t addr, const void *src, size_t n) {
    const unsigned char *b = src;
    fprintf(out, "%s addr=0x%llx len=%zu data=", tag, (unsigned long long)addr, n);
    size_t m = n < 32768 ? n : 32768;
    for (size_t i = 0; i < m; i++) fprintf(out, "%02x", b[i]);
    if (m < n) fprintf(out, "...");
    fprintf(out, "\n");
    fflush(out);
}

/* Same as hexdump, with the stream appended; kept separate so every existing
 * parser of the plain `data=` form still works. */
static void hexdump_stream(const char *tag, uint64_t addr, const void *src, size_t n,
                           void *stream) {
    const unsigned char *b = src;
    fprintf(out, "%s addr=0x%llx len=%zu data=", tag, (unsigned long long)addr, n);
    size_t m = n < 32768 ? n : 32768;
    for (size_t i = 0; i < m; i++) fprintf(out, "%02x", b[i]);
    if (m < n) fprintf(out, "...");
    fprintf(out, " stream=0x%llx\n", (unsigned long long)(uintptr_t)stream);
    fflush(out);
}

static int cuMemcpyHtoD_v2_shim(uint64_t dst, const void *src, size_t n) {
    static int (*real)(uint64_t, const void *, size_t);
    if (!real) real = (int (*)(uint64_t, const void *, size_t))
        real_dlsym_fn(g_cuda_handle, "cuMemcpyHtoD_v2");
    if (!g_ctx) {
        static int (*getctx)(void **) = 0;
        if (!getctx) getctx = (int (*)(void **)) real_dlsym_fn(g_cuda_handle, "cuCtxGetCurrent");
        void *c = 0;
        if (getctx && getctx(&c) == 0 && c) g_ctx = c;
    }
    if (out && n <= 65536) {
        if (n <= 32768) hexdump("HtoD", dst, src, n);
        else fprintf(out, "HtoD addr=0x%llx len=%zu\n", (unsigned long long)dst, n);
        fflush(out);
    }
    return real ? real(dst, src, n) : -1;
}

static int cuMemcpyHtoDAsync_v2_shim(uint64_t dst, const void *src, size_t n, void *stream) {
    static int (*real)(uint64_t, const void *, size_t, void *);
    if (!real) real = (int (*)(uint64_t, const void *, size_t, void *))
        real_dlsym_fn(g_cuda_handle, "cuMemcpyHtoDAsync_v2");
    if (out && n <= 65536) {
        /* The stream matters: the runtime issues some staging copies on a
         * different stream from the one the graph runs on, so their effect is
         * *not* visible at the launch boundary even though they are logged
         * before it. A replay that applies every logged copy in order feeds
         * kernels data the publisher had not written yet. */
        if (n <= 32768) hexdump_stream("HtoDAsync", dst, src, n, stream);
        else fprintf(out, "HtoDAsync addr=0x%llx len=%zu stream=0x%llx\n",
                     (unsigned long long)dst, n, (unsigned long long)(uintptr_t)stream);
        fflush(out);
    }
    return real ? real(dst, src, n, stream) : -1;
}

static int cuMemcpyDtoD_v2_shim(uint64_t dst, uint64_t src, size_t n) {
    static int (*real)(uint64_t, uint64_t, size_t);
    if (!real) real = (int (*)(uint64_t, uint64_t, size_t))
        real_dlsym_fn(g_cuda_handle, "cuMemcpyDtoD_v2");
    if (out && n <= 65536) {
        fprintf(out, "DtoD dst=0x%llx src=0x%llx len=%zu\n",
                (unsigned long long)dst, (unsigned long long)src, n);
        fflush(out);
    }
    return real ? real(dst, src, n) : -1;
}

static int cuMemsetD8_v2_shim(uint64_t dst, unsigned char v, size_t n) {
    static int (*real)(uint64_t, unsigned char, size_t);
    if (!real) real = (int (*)(uint64_t, unsigned char, size_t))
        real_dlsym_fn(g_cuda_handle, "cuMemsetD8_v2");
    if (out && n <= 65536) {
        fprintf(out, "MemsetD8 dst=0x%llx val=0x%02x len=%zu\n",
                (unsigned long long)dst, v, n);
        fflush(out);
    }
    return real ? real(dst, v, n) : -1;
}

/* The readback target: cuMemcpyDtoHAsync fills a pinned host buffer, but the
 * bytes are only valid after a sync. Remember the destinations and decode them
 * as int64 rows at the sync following each launch - completion_records is
 * int64[16][48], and the runtime copies back 3072 B (8 records) per launch. */
#define MAXRB 64
static void *g_rb_ptr[MAXRB];
static size_t g_rb_len[MAXRB];
static int g_nrb;

static void dump_i64_rows(const char *tag, const void *p, size_t n) {
    const long long *v = p;
    size_t words = n / 8, per = 48;
    fprintf(out, "%s rows=%zu\n", tag, words / per);
    for (size_t r = 0; r + per <= words; r += per) {
        fprintf(out, "%s[%zu]", tag, r / per);
        for (size_t i = 0; i < per; i++) fprintf(out, " %lld", v[r + i]);
        fprintf(out, "\n");
    }
    fflush(out);
}

/* Device -> host: the readback side of the protocol. A sampled token has to
 * reach the CPU somehow; either an explicit copy shows up here, or the runtime
 * reads host-mapped memory directly and nothing fires at all - which is itself
 * the answer. */
static int cuMemcpyDtoH_v2_shim(void *dst, uint64_t src, size_t n) {
    static int (*real)(void *, uint64_t, size_t);
    if (!real) real = (int (*)(void *, uint64_t, size_t))
        real_dlsym_fn(g_cuda_handle, "cuMemcpyDtoH_v2");
    int rc = real ? real(dst, src, n) : -1;
    if (out && n <= 65536) {
        if (n <= 32768) hexdump("DtoH", src, dst, n);
        else fprintf(out, "DtoH src=0x%llx len=%zu\n", (unsigned long long)src, n);
        fflush(out);
    }
    return rc;
}

static int cuMemcpyDtoHAsync_v2_shim(void *dst, uint64_t src, size_t n, void *stream) {
    static int (*real)(void *, uint64_t, size_t, void *);
    if (!real) real = (int (*)(void *, uint64_t, size_t, void *))
        real_dlsym_fn(g_cuda_handle, "cuMemcpyDtoHAsync_v2");
    if (out && n <= 65536) {
        fprintf(out, "DtoHAsync src=0x%llx len=%zu\n", (unsigned long long)src, n);
        fflush(out);
    }
    if (g_nrb < MAXRB) { g_rb_ptr[g_nrb] = dst; g_rb_len[g_nrb] = n; g_nrb++; }
    return real ? real(dst, src, n, stream) : -1;
}

/* Host memory: host-* allocations in the plan are registered host memory, which
 * is how a device kernel can write a value the CPU then reads with no copy. */
static int cuMemHostRegister_v2_shim(void *p, size_t n, unsigned int flags) {
    static int (*real)(void *, size_t, unsigned int);
    if (!real) real = (int (*)(void *, size_t, unsigned int))
        real_dlsym_fn(g_cuda_handle, "cuMemHostRegister_v2");
    int rc = real ? real(p, n, flags) : -1;
    if (rc == 0) { note_small_host(p, n); note_host(p, n); }
    if (out) {
        fprintf(out, "HostRegister ptr=0x%llx len=%zu flags=%u rc=%d\n",
                (unsigned long long)(uintptr_t)p, n, flags, rc);
        fflush(out);
    }
    return rc;
}

static int cuMemHostGetDevicePointer_v2_shim(uint64_t *dptr, void *p, unsigned int flags) {
    static int (*real)(uint64_t *, void *, unsigned int);
    if (!real) real = (int (*)(uint64_t *, void *, unsigned int))
        real_dlsym_fn(g_cuda_handle, "cuMemHostGetDevicePointer_v2");
    int rc = real ? real(dptr, p, flags) : -1;
    if (out) {
        fprintf(out, "HostDevicePtr host=0x%llx dev=0x%llx flags=%u rc=%d\n",
                (unsigned long long)(uintptr_t)p,
                rc == 0 ? (unsigned long long)*dptr : 0ULL, flags, rc);
        fflush(out);
    }
    return rc;
}

static int cuMemHostAlloc_shim(void **p, size_t n, unsigned int flags) {
    static int (*real)(void **, size_t, unsigned int);
    if (!real) real = (int (*)(void **, size_t, unsigned int))
        real_dlsym_fn(g_cuda_handle, "cuMemHostAlloc");
    int rc = real ? real(p, n, flags) : -1;
    if (rc == 0 && p && *p) { note_small_host(*p, n); note_host(*p, n); hw_bind_alloc(*p, n); }
    if (out) {
        fprintf(out, "HostAlloc ptr=0x%llx len=%zu flags=%u rc=%d\n",
                (rc == 0 ? (unsigned long long)(uintptr_t)*p : 0ULL), n, flags, rc);
        fflush(out);
    }
    return rc;
}

static int cuMemAllocHost_v2_shim(void **p, size_t n) {
    static int (*real)(void **, size_t);
    if (!real) real = (int (*)(void **, size_t))
        real_dlsym_fn(g_cuda_handle, "cuMemAllocHost_v2");
    int rc = real ? real(p, n) : -1;
    if (out) {
        fprintf(out, "AllocHost ptr=0x%llx len=%zu rc=%d\n",
                (rc == 0 ? (unsigned long long)(uintptr_t)*p : 0ULL), n, rc);
        fflush(out);
    }
    return rc;
}

/* A launch is asynchronous; sync is the only point at which the CPU may read a
 * result, so mark it to give the readback its position in the timeline. */
static void scan_host_for_token(int idx) { scan_host_for_token_v(idx, 1); }

/* The runtime does not sync the stream after a launch; it waits on events. Scan
 * there, quietly, so a host-visible copy of the sampled token shows up. */
/* Only the plan's host allocation is scanned: it is a fixed mapping for the
 * process lifetime (528,384 B at 0xc0000000000, device pointer == host pointer),
 * so a kernel can write a result the CPU reads with no copy - and scanning it
 * cannot touch a freed pointer. */
static void scan_plan_host(int idx) {
    const char *env = getenv("FRAME_TOKENS");
    if (!env || !*env) return;
    long long toks[8]; int nt = 0;
    while (*env && nt < 8) { toks[nt++] = strtoll(env, (char **)&env, 0); if (*env == ',') env++; }
    const unsigned char *b = (const unsigned char *)(uintptr_t)0xc0000000000ULL;
    size_t n = 528384;
    for (size_t off = 0; off + 8 <= n; off += 4) {
        long long v; memcpy(&v, b + off, 8);
        int v32; memcpy(&v32, b + off, 4);
        for (int t = 0; t < nt; t++)
            if (v == toks[t] || v32 == toks[t]) {
                fprintf(out, "PlanHost%d +0x%zx value=%lld as=%s\n", idx, off, toks[t],
                        v == toks[t] ? "int64" : "int32");
                fflush(out);
            }
    }
}

static int cuEventSynchronize_shim(void *event) {
    static int (*real)(void *);
    static int n_ev;
    if (!real) real = (int (*)(void *))
        real_dlsym_fn(g_cuda_handle, "cuEventSynchronize");
    int rc = real ? real(event) : -1;
    if (out && n_ev < 400) {
        n_ev++;
        /* FRAME_EVDUMP=<n> dumps the FRAME_DUMP windows at event sync n and
         * every 10th after it: the counter a stalled kernel waits on changes
         * *during* a launch, so stream-level syncs are too coarse. */
        maybe_evdump(n_ev);
        scan_plan_host(n_ev);
    }
    return rc;
}

static int cuEventQuery_shim(void *event) {
    static int (*real)(void *);
    static int n_q;
    if (!real) real = (int (*)(void *))
        real_dlsym_fn(g_cuda_handle, "cuEventQuery");
    int rc = real ? real(event) : -1;
    if (out && n_q < 4000) { n_q++; if (n_q <= 40) { fprintf(out, "EventQuery rc=%d\n", rc); fflush(out); } }
    return rc;
}

/* cuMemcpyBatchAsync_v2 is the one copy entry point the runtime references that
 * was still unwrapped: a batched read of small device scalars (the sampled
 * token, accepted counts) would go through it, invisible to the DtoH hooks. */
static int cuMemcpyBatchAsync_v2_shim(void **dsts, void **srcs, size_t *sizes,
                                      size_t count, void *attrs, size_t *attr_idxs,
                                      size_t num_attrs, void *stream) {
    static int (*real)(void **, void **, size_t *, size_t, void *, size_t *, size_t, void *);
    if (!real) real = (int (*)(void **, void **, size_t *, size_t, void *, size_t *, size_t, void *))
        real_dlsym_fn(g_cuda_handle, "cuMemcpyBatchAsync_v2");
    if (out) {
        /* The next runtime batches a launch's whole staging block through one
         * call, so every entry matters and each source has to carry its bytes:
         * a frame without the data cannot be replayed. Sources that are device
         * VAs are never dereferenced - this runtime's device addresses start at
         * 0x8_0000_0000_00 while host pointers sit at 0x7f.. or 0xc0.. */
        const char *cap_env = getenv("FRAME_BATCHDATA");
        size_t cap = cap_env ? (size_t)strtoul(cap_env, NULL, 0) : 4096;
        fprintf(out, "BatchAsync count=%zu attrs=%zu\n", count, num_attrs);
        for (size_t i = 0; i < count && i < 256; i++) {
            uint64_t src = (uint64_t)(uintptr_t)srcs[i];
            /* Device VAs in this runtime are 11 hex digits starting with 0x8
             * (0x8_0000_0000_00 upward); everything else - 0x72.., 0x7f.. and
             * the registered host block at 0xc0000000000 - is host memory and
             * safe to read here. */
            int host = !(src >= 0x80000000000ULL && src < 0x90000000000ULL);
            fprintf(out, "BatchAsync[%zu] dst=0x%llx src=0x%llx len=%zu data=", i,
                    (unsigned long long)(uintptr_t)dsts[i],
                    (unsigned long long)src, sizes[i]);
            if (!host) {
                fputs("-\n", out);
                continue;
            }
            size_t n = sizes[i] < cap ? sizes[i] : cap;
            const unsigned char *b = (const unsigned char *)srcs[i];
            for (size_t k = 0; k < n; k++) fprintf(out, "%02x", b[k]);
            if (n < sizes[i]) fprintf(out, "..truncated");
            fputc('\n', out);
        }
        fflush(out);
    }
    return real ? real(dsts, srcs, sizes, count, attrs, attr_idxs, num_attrs, stream) : -1;
}

/* Virtual-memory placement: the package's allocations are mapped at recorded
 * VAs, but the KV cache is allocated by the runtime after load. Logging the
 * reserves and maps at boot gives its layout without guessing. */
static int cuMemAddressReserve_shim(uint64_t *ptr, size_t size, size_t align,
                                    uint64_t addr, unsigned long long flags) {
    static int (*real)(uint64_t *, size_t, size_t, uint64_t, unsigned long long);
    if (!real) real = (int (*)(uint64_t *, size_t, size_t, uint64_t, unsigned long long))
        real_dlsym_fn(g_cuda_handle, "cuMemAddressReserve");
    int rc = real ? real(ptr, size, align, addr, flags) : -1;
    if (out && rc == 0) {
        fprintf(out, "Reserve base=0x%llx size=%zu align=%zu flags=%llu\n",
                (unsigned long long)*ptr, size, align, flags);
        fflush(out);
    }
    return rc;
}

/* cuMemCreate carries the one fact a VMM trace cannot otherwise show: whether
 * a handle is device or host memory. CUmemAllocationProp begins with
 * {type, requestedHandleTypes, location{type, id}}, so the first four ints say
 * whether a later cuMemMap maps host physical memory into the device address
 * space - which is how a buffer can be written by the host with no HtoD copy. */
static int cuMemCreate_shim(unsigned long long *handle, size_t size, const void *prop,
                            unsigned long long flags) {
    static int (*real)(unsigned long long *, size_t, const void *, unsigned long long);
    if (!real) real = (int (*)(unsigned long long *, size_t, const void *, unsigned long long))
        real_dlsym_fn(g_cuda_handle, "cuMemCreate");
    int rc = real ? real(handle, size, prop, flags) : -1;
    if (out && rc == 0) {
        const int *p = (const int *)prop;
        fprintf(out, "Create handle=0x%llx size=%zu type=%d loc=%d id=%d flags=%llu\n",
                (unsigned long long)*handle, size, p ? p[0] : -1, p ? p[2] : -1,
                p ? p[3] : -1, flags);
        fflush(out);
    }
    return rc;
}

static int cuMemMap_shim(uint64_t ptr, size_t size, size_t offset, unsigned long long handle,
                         unsigned long long flags) {
    static int (*real)(uint64_t, size_t, size_t, unsigned long long, unsigned long long);
    if (!real) real = (int (*)(uint64_t, size_t, size_t, unsigned long long, unsigned long long))
        real_dlsym_fn(g_cuda_handle, "cuMemMap");
    int rc = real ? real(ptr, size, offset, handle, flags) : -1;
    if (out && rc == 0 && size >= (64u << 20)) {
        fprintf(out, "Map base=0x%llx size=%zu handle=0x%llx\n",
                (unsigned long long)ptr, size, (unsigned long long)handle);
        fflush(out);
    }
    return rc;
}

static int cuStreamSynchronize_shim(void *stream) {
    static int (*real)(void *);
    static int n_sync;
    if (!real) real = (int (*)(void *))
        real_dlsym_fn(g_cuda_handle, "cuStreamSynchronize");
    int rc = real ? real(stream) : -1;
    if (out) {
        if (g_nrb > 0) {
            for (int i = 0; i < g_nrb && i < 2; i++)
                dump_i64_rows("CompletionRecord", g_rb_ptr[i], g_rb_len[i]);
            g_nrb = 0;
        }
        int idx = ++n_sync;
        if (idx <= 6) { dump_windows(idx); scan_host_for_token(idx); }
        if (idx <= 4000)
            fprintf(out, "Sync stream=0x%llx rc=%d\n",
                    (unsigned long long)(uintptr_t)stream, rc);
        else if (n_sync == 4001)
            fprintf(out, "Sync ... (further syncs not logged)\n");
        fflush(out);
    }
    return rc;
}

/* Dump windows after a sync: FRAME_DUMP="0xaddr:len,0xaddr:len,...". Reading
 * them with the real cuMemcpyDtoH_v2 (never the shim) keeps the log clean. */
#define MAXWIN 16
static uint64_t g_win_addr[MAXWIN];
static size_t g_win_len[MAXWIN];
static int g_nwin;
static unsigned char *g_win_buf;
static size_t g_win_bufcap;

static int g_ldump_on;
static int g_dump_at_sync;   /* only when FRAME_DUMP itself is set */
static void parse_dump(void) {
    const char *s = getenv("FRAME_DUMP");
    const char *ld = getenv("FRAME_LAUNCHDUMP");
    if (ld && *ld) g_ldump_on = 1;
    if (s && *s) g_dump_at_sync = 1;
    if (!s) s = (ld && *ld) ? ld : NULL;
    if (!s) return;
    while (*s && g_nwin < MAXWIN) {
        uint64_t a = strtoull(s, (char **)&s, 0);
        if (*s == ':') s++;
        size_t n = strtoul(s, (char **)&s, 0);
        if (*s == ',') s++;
        g_win_addr[g_nwin] = a; g_win_len[g_nwin] = n;
        if (n > g_win_bufcap) g_win_bufcap = n;
        g_nwin++;
    }
    g_win_buf = malloc(g_win_bufcap ? g_win_bufcap : 1);
}

/* FRAME_HOSTDUMP="0xva:len,...": host-memory windows, dumped after every
 * launch. The publisher serves PLE/Engram embedding rows out of a registered
 * host mailbox (plan buffer `ple_requests`, host-0 at 0xc0000000000) by plain
 * CPU stores - no cuMemcpyHtoD is ever issued for it, so a frame built from
 * HtoD captures alone cannot reproduce that traffic. Host memory is mapped in
 * this process, so reading it needs neither the driver nor a sync. */
static uint64_t g_hwin_addr[MAXWIN];
static size_t g_hwin_len[MAXWIN];
static int g_nhwin;
static int g_hdump_on;
static void parse_hostdump(void) {
    const char *s = getenv("FRAME_HOSTDUMP");
    if (!s || !*s) return;
    g_hdump_on = 1;
    while (*s && g_nhwin < MAXWIN) {
        uint64_t a = strtoull(s, (char **)&s, 0);
        if (*s == ':') s++;
        size_t n = strtoul(s, (char **)&s, 0);
        if (*s == ',') s++;
        g_hwin_addr[g_nhwin] = a; g_hwin_len[g_nhwin] = n;
        g_nhwin++;
    }
}
static void dump_host_windows_tagged(const char *tag, int idx) {
    for (int i = 0; i < g_nhwin; i++) {
        const unsigned char *b = (const unsigned char *)(uintptr_t)g_hwin_addr[i];
        fprintf(out, "%s[%d] addr=0x%llx len=%zu data=",
                tag, idx, (unsigned long long)g_hwin_addr[i], g_hwin_len[i]);
        for (size_t k = 0; k < g_hwin_len[i]; k++) fprintf(out, "%02x", b[k]);
        fprintf(out, "\n");
    }
    fflush(out);
}

/* FRAME_HOSTWATCH="0xva:len[:interval_us]": sample a host window after every
 * launch and log each change with its timestamp and first differing offset.
 * The PLE/Engram responder is a host thread doing plain CPU stores into the
 * registered mailbox, so dumps taken at launch boundaries see only its start
 * and end states - never the handshake in between. Reading host memory needs
 * neither the driver nor a sync. */
/* Up to HW_MAX windows. FRAME_HOSTWATCH takes comma-separated specs of
 * "addr:len[:interval_us[:samples]]". FRAME_HOSTAUTO binds a window to the
 * next cuMemHostAlloc of a given byte length, which is how the PLE row cache
 * (5,242,880 + 655,360 = 5,898,240 B) is found without knowing its ASLR base:
 * "FRAME_HOSTAUTO=len:window_len[:interval_us[:samples]]". */
#define HW_MAX 4
static struct {
    int on, bound;
    unsigned long long addr;
    size_t len;
    long us;
    int samples;
    size_t auto_len;
    unsigned char *prev, *cur;
} g_hw[HW_MAX];
static int g_nhw;

static void hw_add(unsigned long long addr, size_t len, long us, int samples,
                   size_t auto_len) {
    if (g_nhw >= HW_MAX) return;
    if (!len) len = 256;
    if (len > 65536) len = 65536;
    if (samples <= 0) samples = 40;
    g_hw[g_nhw].addr = addr;
    g_hw[g_nhw].len = len;
    g_hw[g_nhw].us = us > 0 ? us : 200;
    g_hw[g_nhw].samples = samples;
    g_hw[g_nhw].auto_len = auto_len;
    g_hw[g_nhw].bound = auto_len ? 0 : 1;
    g_hw[g_nhw].on = 1;
    g_nhw++;
}

static void parse_hostwatch(void) {
    const char *s = getenv("FRAME_HOSTWATCH");
    while (s && *s) {
        unsigned long long a = strtoull(s, (char **)&s, 0);
        size_t len = 256; long us = 200; int samples = 40;
        if (*s == ':') { s++; len = strtoul(s, (char **)&s, 0); }
        if (*s == ':') { s++; us = strtol(s + 1, 0, 0); while (*s && *s != ':' && *s != ',') s++; }
        if (*s == ':') { s++; samples = (int)strtol(s + 1, 0, 0); while (*s && *s != ',') s++; }
        hw_add(a, len, us, samples, 0);
        if (*s == ',') s++;
    }
    const char *t = getenv("FRAME_HOSTAUTO");
    if (t && *t) {
        size_t alen = strtoul(t, (char **)&t, 0);
        size_t len = 65536; long us = 500; int samples = 4000;
        if (*t == ':') { t++; len = strtoul(t, (char **)&t, 0); }
        if (*t == ':') { t++; us = strtol(t + 1, 0, 0); while (*t && *t != ':') t++; }
        if (*t == ':') { t++; samples = (int)strtol(t + 1, 0, 0); }
        hw_add(0, len, us, samples, alen);
    }
}

static void hw_bind_alloc(void *p, size_t n) {
    for (int w = 0; w < g_nhw; w++)
        if (g_hw[w].on && !g_hw[w].bound && g_hw[w].auto_len == n) {
            g_hw[w].addr = (unsigned long long)(uintptr_t)p;
            g_hw[w].bound = 1;
            if (out) fprintf(out, "HWatch w%d bound addr=0x%llx len=%zu alloc=%zu\n",
                             w, g_hw[w].addr, g_hw[w].len, n);
        }
}

static void hostwatch_burst(void) {
    if (!g_nhw || !out) return;
    for (int w = 0; w < g_nhw; w++) {
        if (!g_hw[w].on || !g_hw[w].bound) continue;
        size_t len = g_hw[w].len;
        if (!g_hw[w].prev) {
            g_hw[w].prev = malloc(len);
            g_hw[w].cur = malloc(len);
            if (!g_hw[w].prev || !g_hw[w].cur) { free(g_hw[w].prev); free(g_hw[w].cur);
                                               g_hw[w].prev = g_hw[w].cur = 0; continue; }
            memset(g_hw[w].prev, 0, len);
        }
        fprintf(out, "HWatch w%d burst start addr=0x%llx len=%zu\n",
                w, g_hw[w].addr, len);
        for (int i = 0; i < g_hw[w].samples; i++) {
            memcpy(g_hw[w].cur, (const void *)(uintptr_t)g_hw[w].addr, len);
            if (memcmp(g_hw[w].cur, g_hw[w].prev, len) != 0) {
                size_t first = 0;
                while (first < len && g_hw[w].cur[first] == g_hw[w].prev[first]) first++;
                size_t words = len / 8, changed = 0, shown = 0;
                fprintf(out, "HWatch w%d t=%llu first=%zu words=", w, now_us(), first);
                for (size_t k = 0; k < words; k++) {
                    unsigned long long a, b;
                    memcpy(&a, g_hw[w].cur + k * 8, 8);
                    memcpy(&b, g_hw[w].prev + k * 8, 8);
                    if (a == b) continue;
                    changed++;
                    if (shown < 48) { fprintf(out, " %zu:%016llx", k, a); shown++; }
                }
                if (changed > shown) fprintf(out, " +%zu", changed - shown);
                fprintf(out, "\n");
                memcpy(g_hw[w].prev, g_hw[w].cur, len);
            }
            usleep(g_hw[w].us);
        }
        fprintf(out, "HWatch w%d burst end\n", w);
    }
    fflush(out);
}

#define MAXHOST 8
static void *g_host_ptr[MAXHOST];
static size_t g_host_len[MAXHOST];
static int g_nhost;

static void note_host(void *p, size_t n) {
    if (!p || n == 0) return;
    for (int i = 0; i < g_nhost; i++) if (g_host_ptr[i] == p) return;
    if (g_nhost < MAXHOST) { g_host_ptr[g_nhost] = p; g_host_len[g_nhost] = n; g_nhost++; }
}

/* Scan host-visible memory for values the caller knows were produced (the
 * sampled token ids). Pure memcpy - never a CUDA call - so it is safe to run
 * inside cuStreamSynchronize where a DtoH from another thread can block. */
static void scan_host_for_token_v(int idx, int verbose) {
    const char *env = getenv("FRAME_TOKENS");
    if (!env || !*env) return;
    long long toks[8];
    int nt = 0;
    while (*env && nt < 8) {
        toks[nt++] = strtoll(env, (char **)&env, 0);
        if (*env == ',') env++;
    }
    for (int h = 0; h < g_nhost; h++) {
        const unsigned char *b = g_host_ptr[h];
        size_t n = g_host_len[h];
        if (verbose)
            fprintf(out, "Scan%d host=0x%llx len=%zu\n", idx,
                    (unsigned long long)(uintptr_t)b, n);
        size_t found = 0;
        for (size_t off = 0; off + 8 <= n && found < 8; off += 4) {
            long long v; memcpy(&v, b + off, 8);
            int v32; memcpy(&v32, b + off, 4);
            for (int t = 0; t < nt; t++) {
                if (v == toks[t] || v32 == toks[t]) {
                    fprintf(out, "Scan%d host=0x%llx +0x%zx value=%lld as=%s\n", idx,
                            (unsigned long long)(uintptr_t)b, off, toks[t],
                            v == toks[t] ? "int64" : "int32");
                    found++;
                    break;
                }
            }
        }
    }
    fflush(out);
}

#define MAXSH 8
static void *g_sh_ptr[MAXSH];
static size_t g_sh_len[MAXSH];
static int g_nsh;

static void note_small_host(void *p, size_t n) {
    if (!p || n == 0 || n > 64) return;
    for (int i = 0; i < g_nsh; i++) if (g_sh_ptr[i] == p) return;
    if (g_nsh < MAXSH) { g_sh_ptr[g_nsh] = p; g_sh_len[g_nsh] = n; g_nsh++; }
}

/* FRAME_DUMP="0xaddr:len,..." - device windows to copy back after a sync.
 * The publisher never reads these itself, so they are the only way to see what
 * its own kernels left in the slots a replay is comparing against. */
static void dump_dev_windows_tagged(const char *tag, int idx) {
    static int (*real_dtoh)(void *, unsigned long long, size_t);
    if (!real_dtoh)
        real_dtoh = (int (*)(void *, unsigned long long, size_t))
            real_dlsym_fn(g_cuda_handle, "cuMemcpyDtoH_v2");
    if (!real_dtoh) return;
    for (int i = 0; i < g_nwin; i++) {
        if (real_dtoh(g_win_buf, g_win_addr[i], g_win_len[i]) != 0) {
            fprintf(out, "%s[%d] addr=0x%llx len=%zu unreadable\n",
                    tag, idx, (unsigned long long)g_win_addr[i], g_win_len[i]);
            continue;
        }
        fprintf(out, "%s[%d] addr=0x%llx len=%zu data=",
                tag, idx, (unsigned long long)g_win_addr[i], g_win_len[i]);
        for (size_t k = 0; k < g_win_len[i]; k++) fprintf(out, "%02x", g_win_buf[k]);
        fprintf(out, "\n");
    }
    fflush(out);
}

static void dump_dev_windows(int idx) {
    /* A cache VA is unmapped until the cache is allocated, and the first event /
     * stream sync happens during weight load - so a sync-time dump of a cache
     * window kills the process. Launch-time dumps are the safe path. */
    if (!g_dump_at_sync) return;
    dump_dev_windows_tagged("DevWin", idx);
}

/* FRAME_EVDUMP=<n>: dump the FRAME_DUMP windows at event sync n and every 10th
 * after it. A counter that a kernel waits on changes *during* a launch, so
 * stream-level syncs are too coarse to see it move. */
static void maybe_evdump(int n_ev) {
    const char *ev = getenv("FRAME_EVDUMP");
    if (!ev || !g_nwin) return;
    int want = atoi(ev);
    if (n_ev == want || (n_ev > want && (n_ev - want) % 10 == 0))
        dump_dev_windows(n_ev);
}

static void dump_windows(int idx) {
    dump_dev_windows(idx);
    for (int i = 0; i < g_nsh; i++) {
        const unsigned char *b = g_sh_ptr[i];
        fprintf(out, "SmallHost%d[%d] host=0x%llx len=%zu words32=", idx, i,
                (unsigned long long)(uintptr_t)g_sh_ptr[i], g_sh_len[i]);
        for (size_t k = 0; k + 4 <= g_sh_len[i]; k += 4)
            fprintf(out, " %d", *(const int *)(b + k));
        fprintf(out, "\n");
    }
    fflush(out);
}


/* The runtime creates its own context (cuCtxCreate_v2/_v4), so the watcher must
 * use *that* handle: device memory is only addressable from the context that
 * allocated it. */
static int cuCtxCreate_v2_shim(void **ctx, unsigned int flags, int dev) {
    static int (*real)(void **, unsigned int, int);
    if (!real) real = (int (*)(void **, unsigned int, int))
        real_dlsym_fn(g_cuda_handle, "cuCtxCreate_v2");
    int rc = real ? real(ctx, flags, dev) : -1;
    if (rc == 0 && ctx && *ctx) g_ctx = *ctx;
    return rc;
}

static int cuCtxCreate_v4_shim(void **ctx, unsigned int flags, int dev, const void *params) {
    static int (*real)(void **, unsigned int, int, const void *);
    if (!real) real = (int (*)(void **, unsigned int, int, const void *))
        real_dlsym_fn(g_cuda_handle, "cuCtxCreate_v4");
    int rc = real ? real(ctx, flags, dev, params) : -1;
    if (rc == 0 && ctx && *ctx) g_ctx = *ctx;
    return rc;
}

static int cuGraphCreate_shim(void **graph, unsigned int flags) {
    static int (*real)(void **, unsigned int);
    if (!real) real = (int (*)(void **, unsigned int))
        real_dlsym_fn(g_cuda_handle, "cuGraphCreate");
    int rc = real ? real(graph, flags) : -1;
    if (rc == 0) {
        /* a new graph handle may reuse a freed address: assign a fresh slot */
        int gi = graph_index((unsigned long long)(*graph));
        if (gi >= 0) { g_nodes[gi] = 0; }
        if (out) {
            fprintf(out, "GraphCreate graph=0x%llx slot=%d\n",
                    (unsigned long long)(*graph), gi);
            fflush(out);
        }
    }
    return rc;
}

/* CUDA_KERNEL_NODE_PARAMS (v1 layout, which is what v2 takes). */
struct knp {
    void *func;
    unsigned int gx, gy, gz;
    unsigned int bx, by, bz;
    unsigned int smem;
    void **params;
    void **extra;
};

static int g_kargs_nargs;
static int cuGraphAddKernelNode_v2_shim(void **node, void *graph, const void *deps,
                                        size_t ndeps, const void *params) {
    static int (*real)(void **, void *, const void *, size_t, const void *);
    if (!real) real = (int (*)(void **, void *, const void *, size_t, const void *))
        real_dlsym_fn(g_cuda_handle, "cuGraphAddKernelNode_v2");
    int gi = graph_index((unsigned long long)graph);
    if (gi >= 0) g_nodes[gi]++;
    /* FRAMEHOOK_ARGS dumps the argument blob of matching kernels. Its value
       selects the shape filter: unset/1 is the three-stage kernel the wait was
       first studied on (grid z = 3, 72 KiB smem); "GX,GY,GZ:BX:SMEM" selects
       any other shape, so a node whose live arguments must be compared against
       the package's can be captured too. */
    if (out && getenv("FRAMEHOOK_ARGS") && params) {
        const struct knp *k = (const struct knp *)params;
        unsigned fx = 0, fy = 0, fz = 3, fbx = 0, fsmem = 73728;
        const char *env = getenv("FRAMEHOOK_ARGS");
        if (env && *env && !(env[0]=='1' && env[1]=='\0')) {
            unsigned a1 = 0, a2 = 0, a3 = 0, b1 = 0, sm = 0, na = 0;
            int got = sscanf(env, "%u,%u,%u:%u:%u:%u", &a1, &a2, &a3, &b1, &sm, &na);
            if (got >= 5) {
                fx = a1; fy = a2; fz = a3; fbx = b1; fsmem = sm;
                if (na > 24) na = 24;
                g_kargs_nargs = (int)na;
            }
        }
        if (k->gz == fz && k->smem == fsmem && (!fx || k->gx == fx)
            && (!fy || k->gy == fy) && (!fbx || k->bx == fbx)
            && k->params && k->params[0]) {
            const unsigned char *a = (const unsigned char *)k->params[0];
            fprintf(out, "KARGS grid=[%u,%u,%u] block=[%u,%u,%u] smem=%u data=",
                    k->gx, k->gy, k->gz, k->bx, k->by, k->bz, k->smem);
            for (int i = 0; i < 512; i++) fprintf(out, "%02x", a[i]);
            /* kernelParams is an array of pointers, one per argument: the packed
               blob at [0] is only the first argument. Dereference every entry so
               live pointers can be compared against the package's captured
               values - that is how a host address baked into a package graph is
               distinguished from one the runtime relocates. */
            fprintf(out, " args=");
            for (int i = 0; i < g_kargs_nargs; i++) {
                const unsigned long long *q = (const unsigned long long *)k->params[i];
                if (!q) break;
                fprintf(out, " %d:0x%llx", i, *q);
            }
            fprintf(out, "\n");
            fflush(out);
        }
    }
    return real ? real(node, graph, deps, ndeps, params) : -1;
}

static int cuGraphInstantiateWithFlags_shim(void **exec, void *graph, unsigned long long flags) {
    static int (*real)(void **, void *, unsigned long long);
    if (!real) real = (int (*)(void **, void *, unsigned long long))
        real_dlsym_fn(g_cuda_handle, "cuGraphInstantiateWithFlags");
    int rc = real ? real(exec, graph, flags) : -1;
    if (rc == 0 && g_nexecs < MAXG) {
        int gi = graph_index((unsigned long long)graph);
        g_exec[g_nexecs] = (unsigned long long)(*exec);
        g_exec_nodes[g_nexecs] = gi >= 0 ? g_nodes[gi] : 0;
        if (out) {
            fprintf(out, "Instantiate exec=0x%llx graph=0x%llx nodes=%llu\n",
                    (unsigned long long)(*exec), (unsigned long long)graph,
                    g_exec_nodes[g_nexecs]);
            fflush(out);
        }
        g_nexecs++;
    }
    return rc;
}

static int cuGraphLaunch_shim(void *exec, void *stream) {
    static int (*real)(void *, void *);
    if (!real) real = (int (*)(void *, void *))
        real_dlsym_fn(g_cuda_handle, "cuGraphLaunch");
    if (out) {
        int ei = exec_index((unsigned long long)exec);
        fprintf(out, "GraphLaunch exec=0x%llx nodes=%llu stream=0x%llx\n",
                (unsigned long long)exec, ei >= 0 ? g_exec_nodes[ei] : 0ULL,
                (unsigned long long)(uintptr_t)stream);
        fflush(out);
        if (g_watch_run) watch_burst();
    }
    int rc = real ? real(exec, stream) : -1;
    /* FRAME_LAUNCHDUMP: the same windows, dumped at launch boundaries instead
     * of event syncs - the point at which a replay's own per-launch reads are
     * taken, so the two processes can be diffed launch by launch. The stream is
     * synced first: the launch is asynchronous, and a dump taken without it
     * would race the kernels it is meant to observe. */
    if (g_ldump_on && rc == 0 && out) {
        static int (*real_sync)(void *);
        static int n_ld;
        if (!real_sync) real_sync = (int (*)(void *))
            real_dlsym_fn(g_cuda_handle, "cuStreamSynchronize");
        if (real_sync) real_sync(stream);
        dump_dev_windows_tagged("LDump", ++n_ld);
    }
    if (g_nhw && rc == 0) hostwatch_burst();
    if (g_hdump_on && rc == 0 && out) {
        static int n_hd;
        dump_host_windows_tagged("HDump", ++n_hd);
    }
    return rc;
}

struct pair { const char *name; void *fn; };
static const struct pair TABLE[] = {
    {"cuMemcpyHtoD_v2", (void *)cuMemcpyHtoD_v2_shim},
    {"cuMemcpyHtoDAsync_v2", (void *)cuMemcpyHtoDAsync_v2_shim},
    {"cuMemcpyDtoD_v2", (void *)cuMemcpyDtoD_v2_shim},
    {"cuMemsetD8_v2", (void *)cuMemsetD8_v2_shim},
    {"cuMemcpyDtoH_v2", (void *)cuMemcpyDtoH_v2_shim},
    {"cuMemcpyDtoHAsync_v2", (void *)cuMemcpyDtoHAsync_v2_shim},
    {"cuMemHostRegister_v2", (void *)cuMemHostRegister_v2_shim},
    {"cuMemHostGetDevicePointer_v2", (void *)cuMemHostGetDevicePointer_v2_shim},
    {"cuMemHostAlloc", (void *)cuMemHostAlloc_shim},
    {"cuMemAllocHost_v2", (void *)cuMemAllocHost_v2_shim},
    {"cuStreamSynchronize", (void *)cuStreamSynchronize_shim},
    {"cuEventSynchronize", (void *)cuEventSynchronize_shim},
    {"cuEventQuery", (void *)cuEventQuery_shim},
    {"cuMemcpyBatchAsync_v2", (void *)cuMemcpyBatchAsync_v2_shim},
    {"cuMemCreate", (void *)cuMemCreate_shim},
    {"cuMemAddressReserve", (void *)cuMemAddressReserve_shim},
    {"cuMemMap", (void *)cuMemMap_shim},
    {"cuCtxCreate_v2", (void *)cuCtxCreate_v2_shim},
    {"cuCtxCreate_v4", (void *)cuCtxCreate_v4_shim},
    {"cuGraphCreate", (void *)cuGraphCreate_shim},
    {"cuGraphAddKernelNode_v2", (void *)cuGraphAddKernelNode_v2_shim},
    {"cuGraphInstantiateWithFlags", (void *)cuGraphInstantiateWithFlags_shim},
    {"cuGraphLaunch", (void *)cuGraphLaunch_shim},
};

void *dlsym(void *handle, const char *name) {
    if (!real_dlsym_fn)
        real_dlsym_fn = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    for (size_t i = 0; i < sizeof(TABLE) / sizeof(TABLE[0]); i++)
        if (strcmp(TABLE[i].name, name) == 0) {
            g_cuda_handle = handle;
            return TABLE[i].fn;
        }
    return real_dlsym_fn ? real_dlsym_fn(handle, name) : NULL;
}
