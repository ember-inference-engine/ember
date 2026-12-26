"""Unit tests for Export Bottleneck Forensics Profiler."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

_MOD_PATH = Path(__file__).resolve().parents[1] / "profile_export_bottlenecks.py"
_SPEC = importlib.util.spec_from_file_location("profile_export_bottlenecks", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
prof = importlib.util.module_from_spec(_SPEC)
sys.modules["profile_export_bottlenecks"] = prof
_SPEC.loader.exec_module(prof)


def _make_race_cache_db(path: Path, rows: list[tuple[str, float]], artifacts: list[tuple[str, str]]) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE ledger_v1 (id INTEGER PRIMARY KEY)")
        conn.execute(
            "CREATE TABLE restore_v1 (identity TEXT, config TEXT, programs TEXT, latency_us REAL, ledger_id INTEGER)"
        )
        conn.execute("CREATE TABLE artifacts_v1 (program TEXT, digest TEXT)")
        conn.executemany(
            "INSERT INTO restore_v1 (identity, config, programs, latency_us, ledger_id) VALUES (?, '{}', '[]', ?, 1)",
            rows,
        )
        conn.executemany("INSERT INTO artifacts_v1 (program, digest) VALUES (?, ?)", artifacts)
        conn.commit()
    finally:
        conn.close()


class ExportBottleneckProfilerTests(unittest.TestCase):
    def test_end_to_end_forensics_identifies_comm_pcie_p6_and_abi_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log_path = root / "export.log"
            log_path.write_text(
                "2026-12-25T06:05:00Z P1 load checkpoint\n"
                "2026-12-25T06:10:00Z P5 prepare 1,275/3,680 ready, 881 measured, 284 cached, 2,641 restored, 293 compilations\n"
                "2026-12-25T07:20:00Z P5 comm.pcie 3,535/3,680 ready, 15,124 measured, 284 cached, 3,736 restored, 1,251 compilations\n"
                "2026-12-25T08:30:00Z P6 capture and pack weights\n"
                "2026-12-25T09:35:00Z P9 sign complete\n",
                encoding="utf-8",
            )

            base_db = root / "kc_base.sqlite"
            cand_db = root / "kc_cand.sqlite"
            _make_race_cache_db(
                base_db,
                rows=[("moe.w4a8.m64", 120.0), ("comm.pcie.a2a.r0", 80.0)],
                artifacts=[("moe.w4a8.k0", "aaa"), ("gemm.bf16.k0", "bbb")],
            )
            cand_rows = [(f"comm.pcie.a2a.ob{i % 10}", 45.0) for i in range(100)] + [
                ("moe.w4a8.m64", 110.0),
                ("mla.decode.l0", 95.0),
            ]
            cand_arts = [("moe.w4a8.k0", "aaa"), ("gemm.bf16.k0", "ccc")] + [
                (f"gemm.bf16.new{i}", f"dig{i}") for i in range(60)
            ]
            _make_race_cache_db(cand_db, rows=cand_rows, artifacts=cand_arts)

            smi_csv = root / "nvidia_smi.csv"
            smi_csv.write_text(
                "timestamp, utilization.gpu [%], utilization.memory [%], power.draw [W], temperature.gpu\n"
                "06:10:00, 4 %, 2 %, 110.0 W, 38\n"
                "06:10:05, 5 %, 2 %, 115.0 W, 39\n"
                "06:10:10, 92 %, 40 %, 320.0 W, 52\n",
                encoding="utf-8",
            )

            base_contract = root / "base_contract.json"
            cand_contract = root / "cand_contract.json"
            base_contract.write_text(
                json.dumps(
                    {
                        "directory": {"graphs": ["narrow-decode1x1", "wide-decode64x1"]},
                        "execution": {"packed_tool_mask": True, "abi_version": 6},
                    }
                ),
                encoding="utf-8",
            )
            cand_contract.write_text(
                json.dumps(
                    {
                        "directory": {
                            "graphs": [
                                "narrow-decode1x1",
                                "wide-decode64x1",
                                "narrow-tree-verify1x16-drafts7",
                            ]
                        },
                        "execution": {"packed_tool_mask": True, "abi_version": 7},
                    }
                ),
                encoding="utf-8",
            )

            report = prof.run_profile(
                log_path=log_path,
                cache_db=cand_db,
                baseline_cache_db=base_db,
                nvidia_smi_csv=smi_csv,
                baseline_contract=base_contract,
                candidate_contract=cand_contract,
            )

            # Verify strictly read-only SQLite access created ZERO WAL/SHM sidecar files!
            self.assertFalse((root / "kc_cand.sqlite-wal").exists())
            self.assertFalse((root / "kc_cand.sqlite-shm").exists())

            # Log timing & P5 velocity
            self.assertEqual(report["log_analysis"]["phase_durations_s"]["P5"], 8400.0)
            self.assertEqual(report["log_analysis"]["phase_durations_s"]["P6"], 3900.0)
            self.assertGreater(report["log_analysis"]["p5_velocity"]["measured_cands_per_min"], 200.0)

            # Kernel cache attribution identifies comm.pcie dominance
            self.assertEqual(report["kernel_cache"]["families"][0]["family"], "comm.pcie")
            self.assertEqual(report["kernel_cache"]["families"][0]["candidates"], 100)
            self.assertEqual(report["kernel_cache_diff"]["unchanged_artifacts"], 1)
            self.assertEqual(report["kernel_cache_diff"]["changed_digest_artifacts_total"], 1)
            self.assertEqual(report["kernel_cache_diff"]["new_artifacts_total"], 60)

            # GPU idle bubble detected (>35% under 10% SM)
            self.assertAlmostEqual(report["gpu_telemetry"]["gpu_idle_under_10pct_fraction"], 2 / 3, places=3)

            # ABI diff catches new graph + abi_version bump
            abi = report["contract_diff"]
            self.assertEqual(abi["added_graphs"], ["narrow-tree-verify1x16-drafts7"])
            self.assertTrue(abi["abi_review_required"])

            # Amdahl recommendations include comm.pcie pruning, P6 reuse (#1278/#1421), and dual-NUMA CPU unlock
            targets = [r["target"] for r in report["recommendations"]]
            self.assertTrue(any("comm.pcie" in t for t in targets))
            self.assertTrue(any("P6 immutable weight/Engram" in t and "#1421" in t for t in targets))
            self.assertTrue(any("Dual-NUMA host CPU compile unlock" in t for t in targets))
            self.assertFalse(any("--compile-gpus" in t for t in targets))

            md = prof.render_markdown(report)
            self.assertIn("Export Bottleneck Forensics Report", md)
            self.assertIn("comm.pcie", md)

    def test_real_b12x_sha256_identity_joins_ledger_payload_and_reads_live_wal_safely(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Include '#' and '?' in path to verify URI percent-encoding.
            sub = Path(td) / "kc#live?test"
            sub.mkdir(parents=True)
            db_path = sub / "race_cache.sqlite"

            writer = sqlite3.connect(db_path)
            try:
                writer.execute("PRAGMA journal_mode=WAL")
                writer.execute("PRAGMA wal_autocheckpoint=0")
                writer.execute("CREATE TABLE ledger_v1 (id INTEGER PRIMARY KEY, payload TEXT)")
                writer.execute(
                    "CREATE TABLE restore_v1 (identity TEXT, config TEXT, programs TEXT, latency_us REAL, ledger_id INTEGER)"
                )
                writer.execute("CREATE TABLE artifacts_v1 (program TEXT, digest TEXT)")
                writer.execute(
                    "INSERT INTO ledger_v1 (id, payload) VALUES (?, ?)",
                    (
                        10,
                        json.dumps(
                            {
                                "component_id": "comm.pcie.remote_push_rsag",
                                "seconds": 62.5,
                                "phase_seconds": {"prepare": 14.0, "measure": 48.5},
                                "candidates": 212,
                            }
                        ),
                    ),
                )
                writer.execute(
                    "INSERT INTO ledger_v1 (id, payload) VALUES (?, ?)",
                    (
                        20,
                        json.dumps(
                            {
                                "component_id": "moe.w4a8.grouped_gemm",
                                "seconds": 18.0,
                                "phase_seconds": {"prepare": 11.0, "measure": 7.0},
                                "candidates": 12,
                            }
                        ),
                    ),
                )
                sha_pcie = "a" * 64
                sha_moe = "b" * 64
                sha_orphan = "c" * 64
                writer.executemany(
                    "INSERT INTO restore_v1 (identity, config, programs, latency_us, ledger_id) VALUES (?, '{}', '[]', ?, ?)",
                    [
                        (sha_pcie, 8.4, 10),
                        (sha_pcie, 9.1, 10),
                        (sha_moe, 42.0, 20),
                        (sha_orphan, 15.0, None),
                    ],
                )
                writer.commit()

                # Confirm WAL sidecar exists and is non-empty (uncheckpointed live DB).
                wal_path = Path(f"{db_path}-wal")
                self.assertTrue(wal_path.exists() and wal_path.stat().st_size > 0)

                res = prof.analyze_kernel_cache_db(db_path)
                self.assertTrue(res["used_wal_snapshot"])
                fams = {r["family"]: r for r in res["families"]}
                self.assertIn("comm.pcie", fams)
                self.assertEqual(fams["comm.pcie"]["candidates"], 2)
                self.assertAlmostEqual(fams["comm.pcie"]["ledger_seconds"], 62.5)
                self.assertAlmostEqual(fams["comm.pcie"]["prepare_seconds"], 14.0)
                self.assertAlmostEqual(fams["comm.pcie"]["measure_seconds"], 48.5)
                self.assertIn("moe", fams)
                self.assertIn("unclassified_digest", fams)
                # Must never emit truncated 24-char hex prefixes as family names.
                self.assertNotIn("a" * 24, fams)
            finally:
                writer.close()

    def test_phase_regex_ignores_gpu_pstates_and_contract_diff_catches_list_abi_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "pstate.log"
            log_path.write_text(
                "2026-12-25T06:00:00Z P5: 100/200 ready, 50 measured, 10 cached, 40 restored\n"
                "2026-12-25T06:05:00Z GPU 0 telemetry P2 / 17,001 MHz mem, idle P8 state\n"
                "2026-12-25T06:10:00Z P6: pack complete\n",
                encoding="utf-8",
            )
            parsed = prof.parse_export_log(log_path)
            self.assertEqual(set(parsed["phase_durations_s"].keys()), {"P5", "P6"})
            self.assertEqual(parsed["phase_durations_s"]["P5"], 600.0)

        diff = prof.diff_ember_contracts(
            {"directory": {"graphs": ["g0"]}, "eplb": {"shadow_slots": [0, 4, 4]}},
            {"directory": {"graphs": ["g0"]}, "eplb": {"shadow_slots": [0, 6, 6]}},
        )
        self.assertTrue(diff["abi_review_required"])
        self.assertEqual(len(diff["changed_fields"]), 1)
        self.assertEqual(diff["changed_fields"][0]["path"], "eplb.shadow_slots")


if __name__ == "__main__":
    unittest.main()
