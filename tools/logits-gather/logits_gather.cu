// Fast variant found by the prototype's timing attribution: on this platform a
// single kernel that stores into several peer destinations concurrently
// collapses to ~1.3 GB/s, while one destination per launch reaches ~22 GB/s per
// rank. Same bit-exact data, same monotonic-counter rendezvous, just split into
// one launch per destination plus a rendezvous launch.
//
// Per decode step each rank issues, in stream order:
//     ember_logits_gather_dst(dst = out[0])   // local shard slot 0
//     ember_logits_gather_dst(dst = out[1])
//     ember_logits_gather_dst(dst = out[2])
//     ember_logits_gather_dst(dst = out[3])
//     ember_logits_gather_rendezvous()        // one increment per rank, then spin
//
// Stream order serializes a rank's own four copies, and every dst kernel ends
// with a system-scope fence, so when a rank announces itself in the rendezvous
// all four of its destination writes are system-visible. The rendezvous waits
// for every rank's counter to reach this epoch before consumers can run.

#include <cuda_runtime.h>

extern "C" __global__ void __launch_bounds__(256)
ember_logits_gather_dst(const uint4* __restrict__ src, uint4* dst, unsigned rows,
                        unsigned local_packs, unsigned rank) {
  const unsigned total = rows * local_packs;
  const unsigned step = gridDim.x * blockDim.x;
  for (unsigned e = blockIdx.x * blockDim.x + threadIdx.x; e < total; e += step) {
    const unsigned row = e / local_packs;
    const unsigned pack = e - row * local_packs;
    dst[(row * 4u + rank) * local_packs + pack] = src[e];
  }
  __threadfence_system();
}

extern "C" __global__ void __launch_bounds__(256)
ember_logits_gather_rendezvous(unsigned* sig0, unsigned* sig1, unsigned* sig2, unsigned* sig3,
                               unsigned rank) {
  unsigned* sigs[4] = {sig0, sig1, sig2, sig3};
  __threadfence_system();
  __syncthreads();

  // This launch is one CTA: one counter increment per rank per decode step.
  // The old value is the number of completed rendezvous launches, so the
  // target is `old + 1`; no gridDim arithmetic is needed (and an off-by-one
  // there would make every launch after the first wait for a target it has
  // already passed).
  if (threadIdx.x == 0) {
    const unsigned target = atomicAdd(sigs[rank], 1u) + 1u;
    for (unsigned p = 0; p < 4u; ++p) {
      volatile unsigned* s = (volatile unsigned*)sigs[p];
      while (*s < target) {
      }
    }
    __threadfence_system();
  }
  __syncthreads();
}

// Verification-only kernel (`EMBER_LOGITS_VERIFY=1`): compare the fast
// gather's buffer against the package gather's old output, word for word, and
// accumulate a mismatch count at `out`. The count lives at the end of the fast
// buffer (after the rendezvous counters) and is zeroed at boot; a `0` here on
// real hidden states is the bit-identity receipt.
extern "C" __global__ void __launch_bounds__(256)
ember_logits_gather_compare(const uint4* __restrict__ a,
                            const uint4* __restrict__ b, unsigned count,
                            unsigned* out) {
  const unsigned step = gridDim.x * blockDim.x;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += step) {
    const uint4 x = a[i];
    const uint4 y = b[i];
    if (x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w) {
      atomicAdd(out, 1u);
    }
  }
}
