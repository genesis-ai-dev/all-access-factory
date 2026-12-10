"""Unit tests for Project Rosetta's Macro Shunting Controller."""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from rosetta_prompt_engine import (
    Char4GramNonCloningGuard,
    ResearchGlossaryIndex,
    load_shunt_context,
)
from rosetta_shunt_controller import (
    EpistemicGapAuditor,
    FastShuntBridge,
    discover_clause_skip_frames,
    load_spine_pairs,
    run_audit_shunt,
    should_accept_repair,
    write_shunt_brief,
)


class TestRosettaShuntController(unittest.TestCase):
    def test_epistemic_gap_lane1_vs_lane2_classification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            res_tsv = tdir / "research_glossary.tsv"
            with res_tsv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, delimiter="\t")
                w.writerow(["english_concept", "roman", "nastaliq"])
                w.writerow(["tabernacle", "khema", ""])

            rg = ResearchGlossaryIndex(open_lex_path=None, research_glossary_path=res_tsv)
            auditor = EpistemicGapAuditor(
                lane1_sources=[
                    "In the beginning God created the heavens and the earth.",
                    "God saw that the light was good and created light.",
                ],
                open_lex_path=None,
                research_glossary=rg,
            )

            gaps = auditor.inspect_verse("Moses built the tabernacle with acacia wood.")
            by_term = {g["term"]: g for g in gaps}
            self.assertIn("tabernacle", by_term)
            self.assertEqual(by_term["tabernacle"]["status"], "resolved_via_lane2")
            self.assertEqual(by_term["tabernacle"]["hint"], "khema")

            self.assertIn("acacia", by_term)
            self.assertEqual(by_term["acacia"]["status"], "ungrounded_needs_dmm_review")
            self.assertEqual(by_term["acacia"]["blank_tag"], "[___:acacia]")
            # Proper name "Moses" should not be flagged as a lexical concept gap
            self.assertNotIn("moses", by_term)

    def test_monotonic_acceptance_gate_and_non_cloning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            guard_path = Path(td) / "guard.txt"
            guard_path.write_text(
                "This exact reference sentence must never be cloned verbatim in output.\n",
                encoding="utf-8",
            )
            guard = Char4GramNonCloningGuard(guard_path=guard_path, threshold=0.35)

            cur = {"combined": -1.5, "isoTotal": -1.2, "natTotal": -2.0}
            better = {"combined": 0.4, "isoTotal": 0.5, "natTotal": 0.25}
            worse = {"combined": -2.0, "isoTotal": -1.8, "natTotal": -2.3}

            ok_good, _ = should_accept_repair(
                cur, better, "Nluku ohoopela ntthenkero nawe.", guard, required_locks=["Nluku"]
            )
            self.assertTrue(ok_good)

            # Reject regression
            ok_worse, reason_worse = should_accept_repair(
                cur, worse, "Nluku ohoopela ntthenkero.", guard
            )
            self.assertFalse(ok_worse)
            self.assertIn("non_monotonic_gain", reason_worse)

            # Reject missing chapter lock
            ok_lock, reason_lock = should_accept_repair(
                cur, better, "Ohoopela ntthenkero nawe.", guard, required_locks=["Nluku"]
            )
            self.assertFalse(ok_lock)
            self.assertIn("missing_chapter_lock", reason_lock)

            # Reject cloning violation
            ok_clone, reason_clone = should_accept_repair(
                cur,
                better,
                "This exact reference sentence must never be cloned verbatim in output.",
                guard,
            )
            self.assertFalse(ok_clone)
            self.assertIn("cloning_guard_failed", reason_clone)

    def test_fast_shunt_bridge_and_audit_ruth_on_mgh(self) -> None:
        spine_path = ROOT / "data" / "languages" / "mgh" / "seed_scripture.jsonl"
        draft_path = ROOT / "runs" / "mgh_pilot" / "whole_bible_v2_bt.jsonl"
        if not (spine_path.exists() and draft_path.exists()):
            self.skipTest("mgh pilot data not present locally")

        _, s_sup, t_sup = load_spine_pairs("mgh")
        frames = discover_clause_skip_frames(t_sup[:500])
        self.assertIsInstance(frames, list)

        with FastShuntBridge(s_sup[:300], t_sup[:300]) as bridge:
            res = bridge.audit_book(
                ["And Ruth said to Naomi, Do not urge me to leave you."],
                ["Na Ruth aamwiirela Naomi, Muhiyeleke okihiya."],
            )
            self.assertTrue(res["ok"])
            scores = bridge.score_candidates(
                "In the beginning God created the heavens.",
                ["Wuupaceroni Nluku hopattusa irimu.", "asdf qwer zzzz"],
            )
            self.assertEqual(len(scores), 2)
            self.assertGreater(scores[0]["combined"], scores[1]["combined"])

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            plan = run_audit_shunt(
                iso="mgh",
                draft_path=draft_path,
                run_dir=out_dir,
                books_filter={"RUT"},
                sync_hub=False,
            )
            self.assertEqual(plan["aggregate"]["books_audited"], 1)
            self.assertGreater(plan["aggregate"]["total_ai_verses"], 50)
            self.assertTrue((out_dir / "shunt_plan.json").exists())
            self.assertTrue((out_dir / "shunt_report.md").exists())
            self.assertTrue((out_dir / "shunt_brief.md").exists())
            brief_txt = (out_dir / "shunt_brief.md").read_text(encoding="utf-8").strip()
            self.assertGreater(len(brief_txt), 20)
            self.assertLessEqual(len(brief_txt), 1500)

    def test_shunt_context_load_guidance_and_noop(self) -> None:
        empty_ctx = load_shunt_context(None)
        self.assertFalse(empty_ctx.has_plan)
        self.assertEqual(empty_ctx.flagged_vrefs(), [])
        self.assertEqual(empty_ctx.verse_guidance("GEN 1:1", book="GEN", source_en="In the beginning"), ([], None))

        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            self.assertFalse(load_shunt_context(rdir).has_plan)

            plan = {
                "iso": "xyz",
                "aggregate": {
                    "books_audited": 1,
                    "total_ai_verses": 10,
                    "total_remask_targets": 2,
                    "remask_pct": 20.0,
                    "total_epistemic_gap_verses": 1,
                    "total_cloning_violations": 0,
                    "mean_win3_iso": -1.2,
                    "mean_term_consistency": 0.65,
                    "mean_fastnat": -0.3,
                },
                "books": [
                    {
                        "book": "GEN",
                        "metrics": {
                            "mean_win3_iso": -1.2,
                            "term_consistency_rate": 0.65,
                            "fastnat_mean": -0.3,
                            "remask_target_count": 2,
                        },
                        "passage_locks": {"covenant": "niivano", "altar": "muthuko"},
                        "remask_targets": [
                            {
                                "book": "GEN",
                                "vref": "GEN 1:1",
                                "priority": 2.1,
                                "reasons": ["CHAPTER_TERM_SPLIT", "FASTNAT_PHRASE"],
                                "term_lock_fixes": [{"source": "covenant", "expected_lock": "niivano"}],
                                "nat_flags": [{"kind": "ngram_outlier", "span": "xyzzy bad span"}],
                                "safe_masked_template": "Nluku ohoopela [...] nawe",
                                "epistemic_gaps": [
                                    {"term": "tabernacle", "status": "resolved_via_lane2", "hint": "khema"},
                                    {"term": "acacia", "status": "ungrounded_needs_dmm_review"},
                                ],
                            },
                            {
                                "book": "GEN",
                                "vref": "GEN 1:3",
                                "priority": 3.8,
                                "reasons": ["FASTISO_VERSE_ANOMALY"],
                                "term_lock_fixes": [],
                                "nat_flags": [],
                                "epistemic_gaps": [],
                            },
                        ],
                    }
                ],
            }
            (rdir / "shunt_plan.json").write_text(json.dumps(plan), encoding="utf-8")
            brief_path = rdir / "shunt_brief.md"
            written = write_shunt_brief(plan, brief_path, max_chars=1500)
            self.assertLessEqual(len(written), 1500)
            self.assertIn("GEN", written)

            ctx = load_shunt_context(rdir)
            self.assertTrue(ctx.has_plan)
            self.assertEqual(ctx.flagged_vrefs(), ["GEN 1:3", "GEN 1:1"])
            self.assertEqual(ctx.book_locks("GEN")[0], ("covenant", "niivano"))

            g_pairs, note = ctx.verse_guidance(
                "GEN 1:1",
                book="GEN",
                source_en="Build the altar of the covenant with acacia for the tabernacle.",
            )
            pair_map = dict(g_pairs)
            self.assertEqual(pair_map.get("covenant"), "niivano")
            self.assertEqual(pair_map.get("tabernacle"), "khema")
            self.assertEqual(pair_map.get("altar"), "muthuko")
            self.assertIsNotNone(note)
            self.assertIn("CHAPTER_TERM_SPLIT", note or "")
            self.assertIn("niivano", note or "")
            self.assertIn("acacia", note or "")

            # Non-flagged verse still reinforces matching chapter lock from source_en
            g2, n2 = ctx.verse_guidance("GEN 1:2", book="GEN", source_en="God remembered the covenant.")
            self.assertEqual(dict(g2).get("covenant"), "niivano")
            self.assertIn("covenant", n2 or "")

    def test_write_shunt_brief_respects_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            big_plan = {
                "iso": "xyz",
                "aggregate": {
                    "books_audited": 20,
                    "total_ai_verses": 10000,
                    "total_remask_targets": 2500,
                    "remask_pct": 25.0,
                    "total_epistemic_gap_verses": 400,
                    "total_cloning_violations": 1,
                    "mean_win3_iso": -2.5,
                    "mean_term_consistency": 0.3,
                    "mean_fastnat": -0.8,
                },
                "books": [
                    {
                        "book": f"BK{i}",
                        "metrics": {
                            "mean_win3_iso": -3.0 + i * 0.1,
                            "term_consistency_rate": 0.25,
                            "fastnat_mean": -0.9,
                            "remask_target_count": 100 + i,
                        },
                        "passage_locks": {"lord": "apwiya", "god": "nluku"},
                        "remask_targets": [
                            {
                                "vref": f"BK{i} 1:{j}",
                                "priority": 10.0 - j,
                                "reasons": ["FASTISO_VERSE_ANOMALY", "CHAPTER_TERM_SPLIT", "FASTNAT_NATURALNESS_ANOMALY"],
                                "term_lock_fixes": [{"source": "lord", "expected_lock": "apwiya"}],
                                "epistemic_gaps": [{"term": f"concept_{i}_{j}", "status": "ungrounded_needs_dmm_review"}],
                            }
                            for j in range(1, 5)
                        ],
                    }
                    for i in range(15)
                ],
            }
            out = write_shunt_brief(big_plan, Path(td) / "shunt_brief.md", max_chars=900)
            self.assertLessEqual(len(out), 900)

    def test_daemon_and_mtob_skip_shunt_audit_flags_default_enabled(self) -> None:
        import subprocess

        for script_name in ("rosetta_factory_daemon.py", "mtob_draft_starter.py"):
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / script_name), "--help"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("--skip-shunt-audit", proc.stdout, f"{script_name} missing --skip-shunt-audit")


if __name__ == "__main__":
    unittest.main()
