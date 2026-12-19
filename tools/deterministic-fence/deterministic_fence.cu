// The collective departure fence for `--deterministic` (docs/498 §3.2 D2).
//
// One CTA, one thread. Each rank owns one 64-bit counter in a peer-mapped
// buffer; a fence increments the caller's own counter and returns only when
// every rank's counter is at least that value. Counters are monotonic and never
// reset, so the same node is safe on every launch of a cached CUDA graph and on
// every later step: there is no slot, no generation and no graph ordinal in the
// protocol. It orders control flow, not data: a rank that leaves the fence has
// observed every peer's collective complete, so its next push cannot overwrite
// a partial a peer has not read yet.
//
// The arrive is `atom.add.acq_rel.sys.u64` and every poll is a
// `ld.acquire.sys.b64` (CUDA `cuda::atomic_ref` with `thread_scope_system`
// emits both). Peer-mapped memory is system scope, and the acquire/release pair
// is what orders the collective's peer reads and the rank's local reset against
// the next collective's push. The spin is bounded: a rank that never arrives
// traps instead of hanging four GPUs inside `cuGraphLaunch`, and the launch's
// stream sync reports the trap as a CUDA error the serve path propagates. A
// legitimate barrier takes microseconds; the bound is seconds.
//
// Generated PTX is committed at crates/ember-cli/src/deterministic_fence.ptx;
// regenerate with tools/deterministic-fence/build-ptx.sh.

#include <cuda/atomic>
#include <cuda_runtime.h>

extern "C" __global__ void ember_deterministic_departure(
    unsigned long long* peer0,
    unsigned long long* peer1,
    unsigned long long* peer2,
    unsigned long long* peer3,
    unsigned int rank,
    unsigned long long spin_limit)
{
    if (blockIdx.x | blockIdx.y | blockIdx.z | threadIdx.x) {
        return;
    }
    if (rank > 3u) {
        __trap();
    }
    unsigned long long* peers[4] = {peer0, peer1, peer2, peer3};
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_system> own(*peers[rank]);
    const unsigned long long target = own.fetch_add(1ull, cuda::memory_order_acq_rel) + 1ull;
    const unsigned long long started = clock64();
    for (;;) {
        unsigned ready = 1u;
        for (unsigned i = 0; i < 4u; ++i) {
            if (i == rank) {
                continue;
            }
            cuda::atomic_ref<unsigned long long, cuda::thread_scope_system> peer(*peers[i]);
            if (peer.load(cuda::memory_order_acquire) < target) {
                ready = 0u;
                break;
            }
        }
        if (ready) {
            return;
        }
        if (clock64() - started > spin_limit) {
            __trap();
        }
        __nanosleep(64);
    }
}
