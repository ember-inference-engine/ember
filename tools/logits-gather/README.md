# Fast logits gather

The DSV41 `decodeN` graphs gather four `[rows, 32320]` FP32 vocab shards into
the `[rows, 129280]` logits buffer with a b12x `AllGatherHeadsLaunch`
(`decode32` node 1582). On this host that call is 8.74 ms at 32 rows while the
link moves 24.82 MB at 28 GB/s. The gather is a pure byte concatenation, so
Ember replaces eligible gathers with four one-destination copy launches and
one cross-rank counter rendezvous. On the four-card C32 sustained run this
raised throughput from 893.5 to 1058.2 tok/s; both arms passed 58/58 feasible
cases. For the original package-only control, use the binaries pinned in the
[receipt](../../docs/history/receipts/logits-gather-2026-11-11/README.md).
For parity on a current binary, use `EMBER_LOGITS_VERIFY=1` (below); it
compares both outputs in one run, not their serving throughput.

Selection is shape-gated, not package-gated: any package whose dense
`decodeN` graph has the frozen 38-argument gather ABI, the `1,010 x 8` shard
layout, the expected batch/rows and no unrewritable reference to the old output
is a candidate, and a padded-up `--decode-wave padded-up` launch of a covering
graph (`decode16` for 8 live rows) takes the fast chain with no environment
variable. A consumer argument that names a row or a rank shard of the old
gathered output (`out + k * 517,120`, `out + k * 129,280`) is relocated to
the same offset in the fast buffer instead of refusing the graph. So is a
`Record::Bind` whose resolved destination starts inside the gathered tensor,
contained or covering, and one whose source lies wholly inside it: a
bind names a device rather than an argument, so the plan carries its absolute
replacement address and the record's own `size` moves with it. That address
translation is the exactness argument: the fast buffer holds the whole
destination range, so a destination that covers the gathered tensor and runs
past its end (the measured `tokens2..7` bind) still mirrors the package bytes,
including the rows past the gathered end. Those past-end bytes are then no
longer written at the package address, so a record left in place that names
them refuses (`Refusal::BindTail`). A bind that starts before the tensor, a
destination whose range would pass the fast buffer's end, and a source that
runs past the gathered end refuse (`Refusal::BindOutside`); so does a graph
whose `Record::Edge`s are not trailing (`Refusal::InterleavedEdges`: the plan's
record ordinals would shift). A bind whose two sides land in the two sites'
old gathered tensors — destination in one, source in the other — is relocated
on both sides: each side comes from the plan whose tensor contains it, and the
builder applies the merged record. A side inside both old outputs (they overlap
in the package) refuses (`Refusal::SplitBind`) and keeps both package nodes.

A `speculative{B}x{W}` / `packed-speculative{B}x{W}-drafts{D}-tokens{P}`
graph has **two** candidate sites. The target site is the verification head:
the 38-argument gather at batch `P` with the `1,010 x 8` shard, whose output
the sampler reads. The draft site is the DSpark proposal head: the 38-argument
gather at batch `D` (the name's `-drafts{D}`, or `W - 1` for the rectangular
form) with the `505 x 8` = 4,040-uint4/row shard = 64,640 B per rank = 258,560 B
across four ranks by the same `row*4 + rank` slot arithmetic, exactly half the
517,120-B FP32 target row. Both are selected independently, each on its own
peer-visible region, and a refusal on one leaves the other claimed.

The draft region is a second 2,068,480-B allocation per rank (eight rows of
258,560 B), published at boot through its own rank-world table after the
target region. The regions never alias. If a rank cannot map the draft region,
every rank keeps the draft site on the package gather and the target site
still claims; a target-region publication failure remains a boot error.

On the bd615c3c package only `packed-speculative1x8-drafts7-tokens8` claimed
the target before the covering-bind rule; SPEC-GATHER-5 measured why
`tokens2..7` refused: each carries a `bind dst` of 4,136,960 B = 8 x 517,120 B
— the whole 8-row logits capacity — at `out+0`, while its own gathered tensor
is only `rows` x 517,120 B. The covering-destination rule above is that
measurement's fix. `tokens7`'s record 184 (batch 7, local_heads 505,
packs_per_head 8, slot_delta 266640) is the draft site's measured shape, not a
half-width target gather: the per-candidate gate claims it as the draft plan
while the target site claims the 8,080-pack verification gather. The target
region holds the default 32 rows; a wider packed or dense target keeps the
package gather. See [packed target capacity](../../docs/history/535-spec-fast-logits-gather.md#6-packed-target-capacity).

The fallback is automatic: a speculative graph whose packed target rows exceed
the buffer (the target site only; the draft site is decided independently), a
graph where no node at the declared row count with the frozen shard
head layout can be claimed (the accepted shards are always `local_heads *
packs_per_head == 1,010 x 8` uint4 per row), an unexpected dense row count
(more than 32, or no numeric `decodeN` width), and any record that references
the old gathered output outside a whole 8-byte argument on a 129,280-byte
shard boundary, outside a relocatable bind range, or inside a covering bind's
tail — a pointer inside a shard (`out + n`), a pointer embedded in a packed
argument or descriptor, a `Node.slots` blob, a memset destination, an
unidentified meta record, an event-wait record (`Refusal::StaleReference`), a
record naming bytes past the gathered end that a covering bind writes
(`Refusal::BindTail`) — keep that site on the package gather with no
configuration. A second `AllGatherHeadsLaunch` at a site's batch whose shard is
a foreign layout is skipped, not a site-level veto: the site refuses
(`Refusal::ForeignLayout`) only when no node with that site's frozen layout
could be claimed, and that refusal line prints the node's four `i32` arguments
(batch, local heads, packs per head, slot delta), their byte extents per rank
and across the four ranks, the expected shard width, the first later
frozen-layout node and its whole-word consumer count (or a note that none has
it), and every other launch width the graph carries. Boot lists built graphs
under `fast` or `package`, and eligible unbuilt graphs under `first build`.
Each claimed site prints its own claim line, so a receipt counts the sites:
`Logits gather. packed-speculative1x8-drafts7-tokens3: target record 1727 on
the fast gather for 3 row(s), shard 129280 B, 5 consumer node(s), 1 relocated
bind(s)` and `...: draft record 184 on the fast gather for 7 row(s), shard
64640 B, ...`. A site that refuses prints `[  warn  ] ...: <site> keeps the
package's AllGatherHeads: <reason>`.

`logits_gather.cu` is the kernel source. A single kernel that stores to three
distinct peer devices at once collapses to ~1.3 GB/s on this platform; one
destination per launch reaches ~22 GB/s, so the split is deliberate.
`build-ptx.sh` regenerates `crates/ember-cli/src/logits_gather.ptx` (nvcc 13.4,
`-arch=sm_120`).

`check.sh` is the standalone bit-exact check: it creates four CUDA contexts on
GPUs 0-3, allocates peer-visible buffers with VMM, fills each rank's shard with
a byte-covering pattern, runs the fast chain, and compares every byte of every
rank's gathered buffer against the plain concatenation for 1, 8 and 32 rows.
It also reports the median of 50 launches. Stop any Ember server first (one
runtime at a time).

```
tools/logits-gather/build-ptx.sh
tools/logits-gather/check.sh
```

Expected tail:

```
rows=1  mismatches=0 ... median_ms=0.0778 ... PASS
rows=8  mismatches=0 ... median_ms=0.2683 ... PASS
rows=32 mismatches=0 ... median_ms=0.9155 ... PASS
```

`EMBER_LOGITS_VERIFY=1` is a runtime bit-identity arm, not a serving mode: it
adds each claimed site's package gather after that site's fast chain and a
compare kernel, and the serve path logs the summed cumulative mismatch count
after each dense step. Both the target and draft sites are compared against
their own package gathers, each into its own region's mismatch word. A full
STABLE-64 run logged 7168 zero lines and no non-zero line. See
`docs/history/187-decode-step-remove-the-logits-all-gather.md`. Its coverage has one
bound: each compare runs at its gather's own chain position, so a record that
writes the region after the gather — a relocated bind (SPECGATHERWIDTH) — is
outside the compared range. A zero line is the receipt for the gathered
tensor itself; a bind relocation's exactness rests on the address translation
(same offset, same bytes, every reader moved), not on the compare.
