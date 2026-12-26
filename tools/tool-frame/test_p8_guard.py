"""P8 guard consumer qualification; uses no recorded IDs, driver or GPU."""
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from p8_guard_cost import compact_rows, MISS, WORDS


def words(*items):
    return struct.pack(f'<{len(items)}I', *items)


class P8GuardTest(unittest.TestCase):
    def test_validates_even_the_suffix_after_a_stop(self):
        valid, plain = bytes([0b111]), bytes([0b101])
        self.assertEqual(compact_rows(2, [0, 1, 2], 4, valid, plain, [1]), 2)
        self.assertEqual(compact_rows(2, [0, 1, 3], 4, valid, plain, [1]), MISS)
        self.assertEqual(compact_rows(1, [0, 1, 2], 4, valid, plain, [1]), MISS)

    @unittest.skipUnless(shutil.which('nvcc'), 'SM120 qualifier needs nvcc')
    def test_sm120_qualifier_checks_the_producer_selector(self):
        # Small vocabulary; full signed row stride. The two identical sparse
        # rows pack once. Stop after the matched hint, but never allow a hole
        # in the suffix after a veto to masquerade as a hit.
        header = b'P8G2' + words(4, WORDS * 32, 1, 0b111, 0b101, 1)
        row = words(0xfffffffd) + words(MISS) * (WORDS - 1)
        def frame(ids, compact, hint):
            return words(2, len(ids), compact, *ids, 1, hint, 0) + row * 2
        bad_tail = frame([1, 3], MISS, MISS)
        with tempfile.TemporaryDirectory() as tmp:
            exe, data = Path(tmp) / 'guard', Path(tmp) / 'input'
            subprocess.run(['nvcc', '-std=c++17', '-O2', '-arch=sm_120',
                            Path(__file__).with_name('p8_guard.cu'), '-o', exe], check=True)
            data.write_bytes(header + frame([0, 1, 2], 2, 2) + bad_tail)
            cmd = [exe, '--cpu', data]
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertIn('windows=2 compact=1 hint=1 union=1 misses=1', result.stdout)
            data.write_bytes(header + frame([0, 1, 2], 1, 2))
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            # Unlike a veto, an allowed invisible EOS does not excuse a
            # visible marker later in a neutral suffix.
            g3 = b'P8G3' + words(3, WORDS * 32, 1, 0b111, 0b001, 0b011, 1)
            def neutral(last, expected):
                return words(1, 2, MISS, 1, last, 0, MISS) + words(MISS) * WORDS + words(1, expected, 0)
            data.write_bytes(g3 + neutral(0, 0) + neutral(2, MISS))
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertIn('union=1 incremental=1 misses=1', result.stdout)
