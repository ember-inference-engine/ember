"""CPU regressions for the completion and mask transport ABIs used by the TP4 driver."""
from io import BytesIO
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from packed_grammar_p8 import Masks, WORDS, _proposal_confidence, launch


class NativeCompletion(unittest.TestCase):
    # Actual first-launch event intervals, Ember #998 c94044, in rank order.
    active = [34240, 10236736, 11235456, 9131424]

    def receipt(self, slots, *, index=2, fence=7):
        done = SimpleNamespace(graph_index=index, fence=fence, gpu_ns=slots, wall_ns=12000000)
        executor = Mock()
        executor.submit.return_value = 7
        executor.poll.return_value = done
        completed, receipt = launch(executor, 2, [], 7)
        self.assertIs(completed, done)
        return receipt

    def test_compact_and_fixed_capacity_receipts_preserve_each_rank(self):
        for slots in (self.active, self.active + [None] * 12):
            with self.subTest(slots=slots):
                self.assertEqual(self.receipt(slots), dict(fence=7, rank_gpu_ns=self.active,
                                                          native_wall_ns=12000000))

    def test_invalid_rank_sets_are_not_compacted_into_a_tp4_sample(self):
        for slots in (self.active[:3], self.active + [None],
                      [None, *self.active] + [None] * 11,
                      self.active + [None] * 11 + [1],
                      self.active[:3] + [0] + [None] * 12,
                      [-1, *self.active[1:]], self.active[:3] + [None] * 13):
            with self.subTest(slots=slots), self.assertRaises(RuntimeError):
                self.receipt(slots)

    def test_padded_timings_do_not_mask_completion_identity_errors(self):
        for index, fence in ((3, 7), (2, 8)):
            with self.subTest(index=index, fence=fence), self.assertRaisesRegex(RuntimeError, 'graph and fence'):
                self.receipt(self.active + [None] * 12, index=index, fence=fence)


class ProposalAcknowledgement(unittest.TestCase):
    # Wire values for an active, noncommitting C1 acknowledgement. The two
    # transport frames cycle independently of request generations.
    def setUp(self):
        self.request = SimpleNamespace(slot=0, generation=3, consumed=91, generated=[42])
        self.row = [3, 39, 91, 1, -1, 1, 0, 0, 0, 0, 0, 0, -1, -1, 0, 1, *([-1] * 8)]
        self.ack = SimpleNamespace(fence=39, records=[self.row],
                                   proposal_confidence=[[.5] * 7], speculative_survival=[[-1.] * 7])

    def check(self):
        return _proposal_confidence(self.ack, self.request, 8)

    def test_only_fresh_noncommitting_ack_releases_confidence(self):
        for survival in ([[-1.] * 7], None):  # optional ABI sidecar
            self.ack.speculative_survival = survival
            self.assertIs(self.check(), self.ack.proposal_confidence)
        for field in range(len(self.row)):
            with self.subTest(field=field):
                self.ack.records = [self.row.copy()]
                self.ack.records[0][field] += -2 if field == 1 else 1
                with self.assertRaisesRegex(RuntimeError, 'noncommitting acknowledgement'):
                    self.check()
        for records in ([], [self.row, self.row], [self.row[:-1]]):
            self.ack.records = records
            with self.assertRaisesRegex(RuntimeError, 'noncommitting acknowledgement'):
                self.check()

    def test_bad_midpoint_sidecars_fail_before_verify(self):
        valid = self.ack.proposal_confidence
        for confidence in (None, [], valid * 2, [[.5] * 6], [[.5] * 8],
                           [[.5] * 6 + [float('nan')]], [[-0.1] * 7], [[1.1] * 7]):
            with self.subTest(confidence=confidence):
                self.ack.proposal_confidence = confidence
                with self.assertRaisesRegex(RuntimeError, 'proposal confidence'):
                    self.check()
        self.ack.proposal_confidence = valid
        for survival in ([[-1.] * 6], [[.7] + [-1.] * 6]):
            self.ack.speculative_survival = survival
            with self.assertRaisesRegex(RuntimeError, 'verifier observations'):
                self.check()


class MaskTransport(unittest.TestCase):
    width = WORDS * 4
    ack = b'p8-span-v1\n'

    def helper(self, wire):
        return Masks(SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(wire)))

    def test_reconstructs_active_plane_independently_of_residency(self):
        neutral = b'\xff' * self.width
        word = b'\x01\x02\x03\x04'
        changed = neutral[:8] + word + neutral[12:]
        rounds = [(neutral, 0, neutral), (changed, 8, word), (changed, 0, b''),
                  (neutral, 8, neutral[8:12]), (changed + neutral, 0, changed + neutral),
                  (changed, 0, changed)]
        wire = b''.join(struct.pack('<III', len(image), offset, len(patch)) + patch
                        for image, offset, patch in rounds)
        masks = self.helper(self.ack + wire + self.ack
                            + struct.pack('<III', self.width, 0, self.width) + neutral)
        masks.reset(True, [1])
        for i, (image, _, patch) in enumerate(rounds):
            plane, timing = masks.rows([], [42] * (len(image) // self.width - 1))
            self.assertEqual(plane, image)
            self.assertEqual(timing['helper_payload_bytes'], len(patch))
            self.assertEqual(timing['helper_logical_bytes'], len(image))
            self.assertIsNone(masks.resident)
            if i == 0:
                admission = plane
        self.assertEqual(admission, neutral)
        resident_marker = object()
        masks.resident = resident_marker
        masks.reset(False, [1])
        self.assertEqual(masks.rows([], [])[0], neutral)
        self.assertIs(masks.resident, resident_marker)

    def test_invalid_headers_rejected_before_payload_read(self):
        n = self.width
        full = struct.pack('<III', n, 0, n) + bytes(n)
        for prefix, drafts, size, offset, length in (
                (b'', [], n, 0, 4), (full + self.ack, [], n, 0, 0),
                (full, [42], 2*n, 4, 4), (full, [], n*2, 0, n*2),
                (full, [], n, 4, 0), (full, [], n, 1, 4), (full, [], n, 0, 2),
                (full, [], n, n, 4), (full, [], n, 0, 0xfffffffc),
                (full, [42]*8, 9*n, 0, 9*n)):
            with self.subTest(drafts=drafts, size=size, offset=offset, length=length):
                masks = self.helper(self.ack + prefix + struct.pack('<III', size, offset, length) + b'tail')
                masks.reset(False, [])
                if prefix:
                    masks.rows([], [])
                if prefix.endswith(self.ack):
                    masks.reset(False, [])
                with self.assertRaises(ValueError):
                    masks.rows([], drafts)
                self.assertEqual(masks.child.stdout.read(), b'tail')

    def test_short_reads_and_incompatible_reset_fail_closed(self):
        for ack in (b'true\n', self.ack[:-1]):
            with self.subTest(ack=ack), self.assertRaises(RuntimeError):
                self.helper(ack).reset(False, [])
        header = struct.pack('<III', self.width, 0, self.width)
        for frame in (header[:-1], header + bytes(self.width - 1)):
            masks = self.helper(self.ack + frame)
            masks.reset(False, [])
            with self.assertRaisesRegex(RuntimeError, 'short native mask helper response'):
                masks.rows([], [])
            self.assertIsNone(masks.resident)


if __name__ == '__main__':
    unittest.main()
