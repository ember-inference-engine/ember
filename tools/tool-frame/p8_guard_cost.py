"""Price speculative schema-mask uploads on the pinned c96044 public diagnostic.

This is a byte count, not a DMA measurement. Read the P8G2/G3 qualification stream
in measured-B request order. Never retain a mask bank across requests. Charge
all unique predicted rows (even on misses), all descriptors and the recorded
exact host upload on misses. Hits leave precisely the same physical plane as
baseline so the next frame's changed span is still comparable. No token output.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

from p8_certificate_replay import require, run6

WORD = struct.Struct('<I')
WORDS = 4040
MISS = 0xffffffff


def read(f, size):
    data = f.read(size)
    require(len(data) == size, 'short P8G2 stream')
    return data


def word(f):
    return WORD.unpack(read(f, 4))[0]


def compact_rows(mode, drafts, bound, valid, plain, stops):
    require(mode in (0, 1, 2), 'invalid compact mode')
    def bit(bits, token):
        return bits[token // 8] & (1 << (token % 8))
    if not mode or any(t >= bound or not bit(valid, t) for t in drafts):
        return MISS
    for i, token in enumerate(drafts):
        if token in stops:
            return i + 1 if mode == 2 else MISS
        if not bit(plain, token):
            return MISS
    return len(drafts) + 1 if mode == 2 else 0


def price(f, bundle):
    magic = read(f, 4)
    require(magic in (b'P8G2', b'P8G3'), 'expected P8 guard stream')
    bound, active, stops = (word(f) for _ in range(3))
    require(0 < bound <= active == WORDS * 32 and stops == len(bundle['eos_ids']), 'wrong layout')
    extent = (bound + 31) // 32 * 4
    valid, plain = read(f, extent), read(f, extent)
    class_bytes = extent if magic == b'P8G3' else 0
    read(f, class_bytes)
    require([word(f) for _ in range(stops)] == bundle['eos_ids'], 'wrong stops')
    total = Counter()
    frames = (r for r in bundle['rounds'] if not r['warmup'] and r['workload'] == 'named_bash')
    per_request = []
    for name, req in run6(bundle):
        if name != 'named_bash':
            continue
        bank = set()  # full row equality; clear at the request boundary
        stats = Counter()
        for frame in req['frames']:
            rec = next(frames)
            require(frame['drafts'] == rec['proposed_ids'], 'round order mismatch')
            mode, depth, compact = (word(f) for _ in range(3))
            require(depth == len(frame['drafts']) and [word(f) for _ in range(depth)] == frame['drafts'],
                    'different proposals in qualification stream')
            require(compact == compact_rows(mode, frame['drafts'], bound, valid, plain, bundle['eos_ids']),
                    'compact selector disagrees with proposals')
            k, selected = word(f), word(f)
            require(k <= depth and (selected == MISS or 1 <= selected <= k + 1), 'bad schema selector')
            read(f, k * 4)
            for _ in range(k + 1):
                bank.add(read(f, WORDS * 4))
            if magic == b'P8G3':
                modes = [word(f) for _ in range(k + 1)]
                j, n = word(f), word(f)
                require(all(mode <= 2 for mode in modes) and (
                    j == MISS and n == 0 or j <= k and (
                        modes[j] == 1 and n == 0 or modes[j] == 2 and 1 <= n <= depth - j + 1)),
                    'bad splice selector')
                stats['splice_mode_bytes'] += 4 * len(modes)
                if selected == MISS and compact == MISS:
                    if j != MISS:
                        stats['additional_splice_hits'] += 1
                        stats['avoided_fallback_upload_bytes'] += rec['verify_mask_bytes']
                    else:
                        stats['remaining_fallback_rounds'] += 1
                        stats['remaining_fallback_upload_bytes'] += rec['verify_mask_bytes']
            # Model a fixed per-request table address; per-window descriptor
            # contains u32 depth, hint length, k IDs and k+1 row indices.
            stats['descriptor_bytes'] += (2 + k + k + 1) * 4
            stats['baseline_upload_bytes'] += rec['verify_mask_bytes']
            if selected == MISS:
                stats['fallback_upload_bytes'] += rec['verify_mask_bytes']
            else:
                stats['hits'] += 1
            stats['rounds'] += 1
        stats['bank_upload_bytes'] = len(bank) * WORDS * 4
        stats['modeled_upload_bytes'] = sum(stats[k] for k in ('bank_upload_bytes', 'descriptor_bytes', 'fallback_upload_bytes'))
        total.update(stats)
        per_request.append(len(bank))
    require(next(frames, None) is None and not f.read(1), 'trailing frames')
    if magic == b'P8G3':
        total['resident_class_bytes'] = class_bytes
        total['splice_modeled_upload_bytes'] = class_bytes + sum(total[k] for k in (
            'bank_upload_bytes', 'descriptor_bytes', 'splice_mode_bytes', 'remaining_fallback_upload_bytes'))
    return dict(workload='named_bash', requests=len(per_request), unique_rows_per_request=per_request,
                **total, excludes='GPU writes, cache management, CPU preproposal work, and miss synchronization')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input', type=Path, help='pinned c96044 attachment')
    ap.add_argument('stream', type=Path, help='private run6 guard stream')
    args = ap.parse_args()
    data = args.input.read_bytes()
    require(hashlib.sha256(data).hexdigest() == '23e91d181284f88111a0e337be0707954087b39ca9c4a4dc4d1788157d215ecf',
            'wrong c96044 attachment')
    with args.stream.open('rb') as f:
        print(json.dumps(price(f, json.loads(data)), indent=2))


if __name__ == '__main__':
    main()
