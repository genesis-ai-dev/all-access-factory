#!/usr/bin/env python3
"""Unit tests for declarative playbooks, seed_pack_hash invalidation, OPUS fallback, and Locked-Judge verification."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import process_community_contributions as pcc
import rosetta_playbook as rp


class TestRosettaOpenAgentLoop(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name)
        (self.tmp_root / "data" / "languages" / "tst" / "splits").mkdir(parents=True)
        (self.tmp_root / "runs" / "tst_pilot").mkdir(parents=True)
        (self.tmp_root / "runs" / "community_contributions").mkdir(parents=True)

        self._p1 = mock.patch.object(rp, "ROOT", self.tmp_root)
        self._p2 = mock.patch.object(pcc, "ROOT", self.tmp_root)
        self._p3 = mock.patch.object(pcc, "OUT_DIR", self.tmp_root / "runs" / "community_contributions")
        self._p1.start()
        self._p2.start()
        self._p3.start()

    def tearDown(self) -> None:
        self._p1.stop()
        self._p2.stop()
        self._p3.stop()
        self._tmp.cleanup()

    def _seed_train(self, n: int = 8) -> None:
        lang_dir = self.tmp_root / "data" / "languages" / "tst"
        # Empty seed_scripture.jsonl simulates OPUS-seeded languages like mai/fuv/mui
        (lang_dir / "seed_scripture.jsonl").write_text("", encoding="utf-8")
        lines = [
            json.dumps({"vref": f"OPUS_{i}", "source_en": f"Peace be with you number {i}.", "target": f"Salamu {i} kwako."})
            for i in range(n)
        ]
        (lang_dir / "splits" / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (lang_dir / "splits" / "test.jsonl").write_text(
            json.dumps({"vref": "TST 1:1", "source_en": "Held out test verse.", "target": "Huu ni mstari wa siri kabisa usioigwa."}) + "\n",
            encoding="utf-8",
        )

    def test_opus_fallback_and_hash_invalidation(self) -> None:
        self._seed_train(10)
        rows, src = rp.load_open_support_pairs("tst", min_pairs=6)
        self.assertEqual(src, "splits/train.jsonl")
        self.assertEqual(len(rows), 10)

        h1 = rp.compute_seed_pack_hash("tst")["seed_pack_hash"]
        # Mutating splits/test.jsonl MUST NOT change seed_pack_hash (zero leakage)
        (self.tmp_root / "data" / "languages" / "tst" / "splits" / "test.jsonl").write_text(
            json.dumps({"vref": "TST 1:2", "source_en": "Different test.", "target": "Mstari mwingine wa siri."}) + "\n",
            encoding="utf-8",
        )
        self.assertEqual(h1, rp.compute_seed_pack_hash("tst")["seed_pack_hash"])

        # Changing base model or adding a train pair MUST change seed_pack_hash
        h_qwen4 = rp.compute_seed_pack_hash("tst", base_model="qwen4-35b-a3b")["seed_pack_hash"]
        self.assertNotEqual(h1, h_qwen4)

        run_dir = self.tmp_root / "runs" / "tst_pilot"
        rp.write_run_manifest_stage(run_dir, "mtob_draft", h1)
        self.assertTrue(rp.stage_matches_hash(run_dir, "mtob_draft", h1))
        self.assertFalse(rp.stage_matches_hash(run_dir, "mtob_draft", h_qwen4))

    def test_locked_judge_accepts_and_merges_frontier_brief(self) -> None:
        self._seed_train(8)
        h_before = rp.compute_seed_pack_hash("tst")["seed_pack_hash"]
        detail = {
            "contribution": {
                "contrib_id": "ctb_test_brief_001",
                "mission_id": "msn_tst_brief_mrk_1",
                "iso3": "tst",
                "kind": "orchestrate_chapter_brief",
                "donor_handle": "donor-test",
                "model_id": "anthropic/claude-opus-5.5",
                "summary": "Structured dialect lock, morphosyntax rules, and key terms for Mark 1.",
            },
            "envelope": {
                "schema": "project-rosetta-contribution/v1",
                "contrib_id": "ctb_test_brief_001",
                "iso3": "tst",
                "kind": "orchestrate_chapter_brief",
                "summary": "Structured dialect lock, morphosyntax rules, and key terms for Mark 1.",
                "data": {
                    "execution_brief": {
                        "base_dialect_lock": "Use Western dialect forms consistently across Mark 1.",
                        "register": "Plain spoken narrative register suitable for oral reading.",
                        "verse_notes": [{"vref": "MRK 1:1", "note": "Keep Christ as title."}],
                    }
                },
            },
        }
        verdict = pcc.verify_contribution(detail)
        self.assertTrue(verdict["passed"], verdict)
        merge_res = pcc.merge_verified_contribution(detail, verdict)
        self.assertNotEqual(h_before, merge_res["new_seed_pack_hash"])

        # Idempotent second merge does not duplicate dossier entry
        dossier = (self.tmp_root / "data" / "languages" / "tst" / "grammar_dossier.md").read_text(encoding="utf-8")
        self.assertEqual(dossier.count("community_contrib:ctb_test_brief_001"), 1)
        pcc.merge_verified_contribution(detail, verdict)
        dossier2 = (self.tmp_root / "data" / "languages" / "tst" / "grammar_dossier.md").read_text(encoding="utf-8")
        self.assertEqual(dossier2.count("community_contrib:ctb_test_brief_001"), 1)

    def test_locked_judge_rejects_loops_cloning_and_test_leaks(self) -> None:
        self._seed_train(8)
        ref_dir = self.tmp_root / "data" / "languages" / "tst" / "reference_only"
        ref_dir.mkdir(parents=True, exist_ok=True)
        (ref_dir / "cloning_guard_sentences.txt").write_text(
            "Hii ni sentensi ya kitabu chenye hakimiliki kabisa.\n",
            encoding="utf-8",
        )

        bad_cases = [
            ("loop", "Mungu alisema toko toko toko toko toko"),
            ("english_copy", "In the beginning God created the heavens."),
            ("clone", "Hii ni sentensi ya kitabu chenye hakimiliki kabisa."),
            ("test_leak", "Huu ni mstari wa siri kabisa usioigwa."),
        ]
        for label, draft_txt in bad_cases:
            detail = {
                "contribution": {
                    "contrib_id": f"ctb_bad_{label}",
                    "iso3": "tst",
                    "kind": "orchestrated_predict",
                    "summary": f"Bad draft test case ({label}) for Locked Judge.",
                },
                "payload": {
                    "data": {
                        "verses": [
                            {
                                "vref": "GEN 1:1",
                                "source_en": "In the beginning God created the heavens.",
                                "draft": draft_txt,
                            }
                        ]
                    }
                },
            }
            verdict = pcc.verify_contribution(detail)
            self.assertFalse(verdict["passed"], f"Expected reject for {label}, got {verdict}")


if __name__ == "__main__":
    unittest.main()
