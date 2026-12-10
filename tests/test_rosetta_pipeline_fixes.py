"""Unit tests for Project Rosetta pipeline fixes (eval-test, shunt locks, OPUS purity, LoRA mixing, daemon flags)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from filter_opus_with_fastnat import filter_opus_corpus
from pilot_translate_and_bt import _row_book, _row_vref
from rosetta_shunt_controller import _build_passage_locks
from train_pilot_loras import build_monolingual_examples


class TestRosettaPipelineFixes(unittest.TestCase):
    def test_row_vref_and_book_handle_non_scripture_opus_rows(self) -> None:
        opus_row = {"domain": "general_parallel", "source_en": "Good morning", "target": "Selamat pagi"}
        vr = _row_vref(opus_row, 4)
        bk = _row_book(opus_row, vr)
        self.assertEqual(vr, "GEN_PAR:5")
        self.assertEqual(bk, "general_parallel")

        scrip_row = {"vref": "GEN 1:1", "domain": "scripture", "source_en": "In the beginning", "target": "..."}
        self.assertEqual(_row_vref(scrip_row, 0), "GEN 1:1")
        self.assertEqual(_row_book(scrip_row, "GEN 1:1"), "GEN")

    def test_shunt_passage_locks_reject_stopwords_and_proper_noun_cross_contamination(self) -> None:
        term_splits = [
            {"sourceWord": "naphtali", "dominantTarget": "uzabuloni", "formCounts": {"uzabuloni": 4, "nafatali": 2}},
            {"sourceWord": "before", "dominantTarget": "wa", "formCounts": {"wa": 15}},
            {"sourceWord": "down", "dominantTarget": "ni", "formCounts": {"ni": 12}},
            {"sourceWord": "temple", "dominantTarget": "inupa", "formCounts": {"inupa": 9, "nyumba": 2}},
            {"sourceWord": "yahweh", "dominantTarget": "nluku", "formCounts": {"nluku": 14, "nuku": 2}},
        ]
        rejected: list[dict] = []
        locks = _build_passage_locks(
            term_splits,
            target_stopwords={"ni", "wa", "ya"},
            book_proper_nouns={"naphtali", "zebulun", "judah"},
            rejected_out=rejected,
        )
        self.assertNotIn("naphtali", locks)
        self.assertNotIn("before", locks)
        self.assertNotIn("down", locks)
        self.assertEqual(locks.get("temple"), "inupa")
        self.assertEqual(locks.get("yahweh"), "nluku")
        self.assertTrue(any(r["source"] == "naphtali" and "cross_contamination" in r["reason"] for r in rejected))

    def test_filter_opus_keeps_clean_target_and_quarantines_wrong_script_and_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ldir = Path(td)
            varied_targets = [
                "Vano mwaana Nluku ahumba wiirimu ni ilapo ni aari attu onkhaye.",
                "Mwaneene Nluku phi nshunga aka kihinawelhiya ittu iriyoothe.",
                "Nluku aari attu onkhaye mwiilapo ni wiirimu.",
                "Attu onkhaye yaahotthapela chinene nlhatu wo ukumi wawe.",
                "Paahi etu Nluku aheera wiira mwene khawoohiya.",
            ]
            spine = [
                {
                    "vref": f"MAT 1:{i+1}",
                    "domain": "scripture",
                    "source_en": "In the beginning God created the heavens and the earth and blessed the people.",
                    "source_sister": "Katika mwanzo Mungu aliumba mbingu na nchi akabariki watu.",
                    "target": varied_targets[i % len(varied_targets)],
                }
                for i in range(15)
            ]
            (ldir / "seed_scripture.jsonl").write_text(
                "\n".join(json.dumps(r) for r in spine) + "\n", encoding="utf-8"
            )
            mixed = spine + [
                {
                    "domain": "general_parallel",
                    "origin": "opus:clean",
                    "source_en": "God blessed the people in the land.",
                    "target": "Nluku aari attu onkhaye mwiilapo.",
                },
                {
                    "domain": "general_parallel",
                    "origin": "opus:wrong_script",
                    "source_en": "God blessed the people in the land.",
                    "target": "भगवान ने पृथ्वी के लोगों को आशीष दी।",
                },
                {
                    "domain": "general_parallel",
                    "origin": "opus:swahili_leak",
                    "source_en": "In the beginning God created heavens.",
                    "target": "Katika mwanzo Mungu aliumba mbingu",
                },
            ]
            (ldir / "seed_parallel.jsonl").write_text(
                "\n".join(json.dumps(r) for r in mixed) + "\n", encoding="utf-8"
            )
            rep = filter_opus_corpus("mgh", apply=True, lang_dir=ldir)
            self.assertEqual(rep["kept_non_scripture"], 1)
            self.assertEqual(rep["quarantined_non_scripture"], 2)
            kept_rows = [json.loads(l) for l in (ldir / "seed_parallel.jsonl").read_text().splitlines() if l.strip()]
            self.assertEqual(len(kept_rows), 16)

    def test_monolingual_mixing_enforces_zero_leakage_against_heldout_splits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ldir = Path(td)
            heldout_line = "Mwaneene Nluku phi nshunga aka kihinawelhiya ittu iriyoothe nlhoko."
            clean_line = "Attu onkhaye yaahotthapela chinene nlhatu wo ukumi wawe wo nluku mwaana."
            (ldir / "seed_monolingual.txt").write_text(
                f"{heldout_line}\n{clean_line}\n", encoding="utf-8"
            )
            ex = build_monolingual_examples(
                ldir,
                {"name": "Makhuwa-Meetto", "iso3": "mgh"},
                max_examples=5,
                heldout_targets=[heldout_line],
            )
            self.assertEqual(len(ex), 1)
            joined = ex[0][0] + " " + ex[0][1]
            self.assertNotIn("nshunga", joined)
            self.assertIn("yaahotthapela", joined)

    def test_daemon_cli_exposes_qa_captcha_and_blind_auditor_flags(self) -> None:
        res = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "rosetta_factory_daemon.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        for flag in ("--skip-shunt-audit", "--skip-qa", "--skip-captcha", "--blind-auditor-url"):
            self.assertIn(flag, res.stdout)


if __name__ == "__main__":
    unittest.main()
