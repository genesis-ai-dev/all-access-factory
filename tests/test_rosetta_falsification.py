"""Unit tests for Project Rosetta Objective Falsification v2 & Blind Auditor."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from rosetta_blind_auditor import build_blind_auditor_prompt, run_blind_audit
from rosetta_falsification import (
    DualSideRelationalProfiler,
    OTInNTCrossWitness,
    check_english_role_parity,
    run_surgical_falsification_gauntlet,
)


def _synthetic_parallel_rows(*, sov_reverse: bool = False, suffix_scale: str = "") -> list[dict]:
    """Generate 30 synthetic parallel rows with controllable word order & morphological scale."""
    base = [
        ("David struck Goliath in the valley", "davida", "goliatho", "straka", "valeya"),
        ("Moses led Israel out of Egypt", "mosesa", "israela", "leda", "egypta"),
        ("Abraham blessed Isaac before the altar", "abrahama", "isaaca", "blessa", "altara"),
        ("Jacob loved Joseph more than his brothers", "jacoba", "josepha", "lova", "brotha"),
        ("Solomon built the temple in Jerusalem", "solomona", "templa", "builta", "jerusalema"),
        ("Elijah called fire from heaven on Carmel", "elijaha", "fira", "calla", "carmela"),
        ("Joshua crossed the Jordan into Jericho", "joshuaa", "jordana", "crossa", "jerichoa"),
        ("Samuel anointed David as king in Bethlehem", "samuela", "davida", "anointa", "bethlehema"),
        ("Daniel did not worship the golden statue", "daniela", "statua", "kha-worshipa", "golda"),
        ("Peter did not deny Paul in Antioch", "petera", "paula", "kha-denya", "antiocha"),
        ("Mary did not forget John near the river", "marya", "johna", "kha-forgeta", "rivera"),
        ("Noah did not build the ark in Babylon", "noaha", "arka", "kha-builda", "babylona"),
        ("Isaiah saw the glory of Yahweh in the temple", "isaiaha", "glora", "sawa", "templa"),
        ("Jeremiah warned Judah about Babylon", "jeremiaha", "judaha", "warna", "babylona"),
        ("Paul wrote a letter to Timothy in Rome", "paula", "timotha", "wrota", "roma"),
        ("John baptized Jesus in the Jordan river", "johna", "jesua", "baptiza", "jordana"),
        ("Aaron did not make the sacrifice on the mountain", "aarona", "sacrifa", "kha-maka", "mounta"),
        ("Jonah did not flee to Nineveh by sea", "jonaha", "nineva", "kha-flea", "seaa"),
        ("Isaac dug a well near Beersheba", "isaaca", "wella", "duga", "beersheba"),
        ("Joseph forgave his brothers in Egypt", "josepha", "brotha", "forgava", "egypta"),
        ("Pharaoh did not release Israel from slavery", "pharaoha", "israela", "kha-releasa", "slava"),
        ("Elijah did not fear Jezebel in Samaria", "elijaha", "jezebela", "kha-feara", "samaria"),
        ("David sang a psalm to Yahweh in Zion", "davida", "psalma", "sanga", "ziona"),
        ("Moses did not enter the promised land", "mosesa", "landa", "kha-entera", "proma"),
        ("Abraham left Ur and traveled to Canaan", "abrahama", "ura", "lefta", "canaana"),
        ("Solomon did not forget the covenant of David", "solomona", "covena", "kha-forgeta", "davida"),
        ("Peter healed a lame man at the gate", "petera", "mana", "heala", "gata"),
        ("Paul did not fear the storm at sea", "paula", "storma", "kha-feara", "seaa"),
        ("Jacob wrestled the angel until dawn", "jacoba", "angela", "wrestla", "dawna"),
        ("Samuel heard the voice of God in Shiloh", "samuela", "voica", "hearda", "shiloa"),
    ]
    rows = []
    for i, (en, w1, w2, v, loc) in enumerate(base):
        w1s = w1 + suffix_scale
        w2s = w2 + suffix_scale
        vs = v + suffix_scale
        locs = loc + suffix_scale
        if sov_reverse:
            # Target systematically puts object/location before subject (SOV/OSV inversion!)
            tgt = f"{locs} {w2s} {w1s} {vs}"
        else:
            tgt = f"{w1s} {vs} {w2s} {locs}"
        rows.append({
            "vref": f"TST 1:{i+1}",
            "book": "TST",
            "provenance": "human_open_ebible",
            "source_en": en,
            "target": tgt,
        })
    return rows


class TestRosettaFalsification(unittest.TestCase):
    def test_sov_inversion_is_not_penalized_and_role_swap_is_caught(self) -> None:
        svo_rows = _synthetic_parallel_rows(sov_reverse=False)
        sov_rows = _synthetic_parallel_rows(sov_reverse=True)

        prof_svo = DualSideRelationalProfiler(svo_rows, iso="svo")
        prof_sov = DualSideRelationalProfiler(sov_rows, iso="sov")

        # SOV language naturally has negative tau_mu, while SVO has positive tau_mu
        self.assertLess(prof_sov.tau_mu, prof_svo.tau_mu)

        # Scoring a normal SOV verse on the SOV profiler must NOT falsely flag z_order!
        sov_sample = sov_rows[0]
        sc_sov = prof_sov.score_verse(
            sov_sample["source_en"],
            sov_sample["target"],
            bt_en="David struck Goliath in the valley",
        )
        self.assertGreater(sc_sov["z_order"], -1.0)
        self.assertFalse(sc_sov["role_parity"]["role_swapped"])

        # True in-English semantic role swap (Goliath struck David) IS caught even on SOV!
        sc_swapped = prof_sov.score_verse(
            sov_sample["source_en"],
            sov_sample["target"],
            bt_en="Goliath struck David in the valley",
        )
        self.assertTrue(sc_swapped["role_parity"]["role_swapped"])

    def test_magnitude_insensitivity_with_long_suffixes(self) -> None:
        base_rows = _synthetic_parallel_rows(sov_reverse=False, suffix_scale="")
        long_rows = _synthetic_parallel_rows(sov_reverse=False, suffix_scale="makhuwa")

        prof_base = DualSideRelationalProfiler(base_rows, iso="t1")
        prof_long = DualSideRelationalProfiler(long_rows, iso="t2")

        sc_base = prof_base.score_verse(base_rows[0]["source_en"], base_rows[0]["target"])
        sc_long = prof_long.score_verse(long_rows[0]["source_en"], long_rows[0]["target"])

        self.assertGreater(sc_long["profile_iso"], 0.3)
        self.assertAlmostEqual(sc_base["z_salience_ratio"], sc_long["z_salience_ratio"], delta=1.0)

    def test_learned_morphological_negation_reduces_false_positives(self) -> None:
        rows = _synthetic_parallel_rows(sov_reverse=False)
        prof = DualSideRelationalProfiler(rows, iso="tst")

        # Should learn "pre:kha" from "kha-worshipa", "kha-denya", etc.
        self.assertTrue(
            any("kha" in c for c in prof.neg_affix_cues) or any("kha" in w for w in prof.neg_word_cues)
        )

        # Clean negative verse with a noisy BT omission of 'not' should NOT flag when target still has kha-!
        neg_row = rows[8]  # "Daniel did not worship..." -> "... kha-worshipa ..."
        pol_clean = prof.check_polarity(neg_row["source_en"], neg_row["target"], bt_en="Daniel worship the golden statue")
        self.assertFalse(pol_clean["polarity_mismatch"])

        # Actual polarity mismatch (both target lacks kha- AND BT lacks not) DOES flag!
        pol_bad = prof.check_polarity(neg_row["source_en"], "daniela worshipa statua golda", bt_en="Daniel worship the golden statue")
        self.assertTrue(pol_bad["polarity_mismatch"])

    def test_ot_in_nt_cross_witness_and_surgical_gauntlet(self) -> None:
        rows_by_vref = {
            # Human NT Synoptic calibration pair
            "MAT 4:4": {
                "vref": "MAT 4:4", "provenance": "human_open_ebible",
                "source_en": "Man shall not live by bread alone, but by every word of God.",
                "target": "Ntu khaniikhalha wo nkhatte vekha, nto wo nlhove na Nluku.",
            },
            "LUK 4:4": {
                "vref": "LUK 4:4", "provenance": "human_open_ebible",
                "source_en": "Man shall not live by bread alone.",
                "target": "Ntu khaniikhalha wo nkhatte vekha.",
            },
            # Human NT verse quoting OT
            "MAT 22:37": {
                "vref": "MAT 22:37", "provenance": "human_open_ebible",
                "source_en": "Love the Lord your God with all your heart and all your soul.",
                "target": "Untthuneke Mwaneene Nluku inyu wo nrima inyu onkhaye ni rooho inyu.",
            },
            # AI-drafted OT verse matching human NT quote
            "DEU 6:5": {
                "vref": "DEU 6:5", "provenance": "ai_draft_v1",
                "source_en": "You shall love Yahweh your God with all your heart and with all your soul.",
                "target": "Untthuneke Mwaneene Nluku inyu wo nrima inyu onkhaye ni rooho inyu.",
            },
        }
        wit = OTInNTCrossWitness(rows_by_vref, iso="mgh").evaluate()
        self.assertEqual(wit["human_synoptic_pairs"], 1)
        self.assertEqual(wit["ot_in_nt_pairs_checked"], 1)
        self.assertGreater(wit["mean_ot_in_nt_tgt_chrf"], 80.0)

        rows = _synthetic_parallel_rows(sov_reverse=False)
        prof = DualSideRelationalProfiler(rows, iso="tst")
        gauntlet = run_surgical_falsification_gauntlet(prof, rows, iso="tst", sample_n=30)
        self.assertEqual(gauntlet["status"], "ok")
        for pname in ("omission_50pct", "polarity_flip", "semantic_role_swap", "entity_swap", "sister_calque_15pct", "markov2_null"):
            self.assertIn(pname, gauntlet["probes"])
            self.assertGreater(gauntlet["probes"][pname]["n_tested"], 0)
            self.assertGreaterEqual(gauntlet["probes"][pname]["auroc"], 0.70)

    def test_blind_auditor_prompt_is_strictly_blind_and_calls_mock_endpoint(self) -> None:
        captured_prompts: list[str] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"data": [{"id": "mock-qwen4"}]}).encode("utf-8"))

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured_prompts.append(body["messages"][1]["content"])
                resp_obj = {
                    "literal_en": "David struck Goliath in the valley",
                    "entities": ["David", "Goliath"],
                    "polarity": "affirmative",
                    "propositions": [{"agent": "David", "action": "struck", "patient": "Goliath"}],
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps({"choices": [{"message": {"content": json.dumps(resp_obj)}}]}).encode("utf-8")
                )

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                qa_path = Path(td) / "qa.jsonl"
                qa_path.write_text(
                    json.dumps({
                        "vref": "1SA 17:49",
                        "book": "1SA",
                        "provenance": "ai_draft_v1",
                        "source_en": "SECRET_SOURCE_EN_DO_NOT_LEAK David struck Goliath",
                        "source_sister": "SECRET_SISTER_DO_NOT_LEAK",
                        "target": "davida straka goliatho valeya",
                        "bt_en": "David struck Goliath in the valley",
                    }) + "\n",
                    encoding="utf-8",
                )
                res = run_blind_audit(
                    "tst",
                    qa_path,
                    endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
                    sample_n=1,
                )
                self.assertEqual(res["status"], "ok")
                self.assertEqual(len(captured_prompts), 1)
                prompt = captured_prompts[0]
                self.assertNotIn("1SA 17:49", prompt)
                self.assertNotIn("SECRET_SOURCE_EN_DO_NOT_LEAK", prompt)
                self.assertNotIn("SECRET_SISTER_DO_NOT_LEAK", prompt)
                self.assertIn("davida straka goliatho valeya", prompt)
        finally:
            server.shutdown()
            server.server_close()

        # Also check role parity directly
        rp_ok = check_english_role_parity("David struck Goliath", "David struck Goliath")
        rp_bad = check_english_role_parity("David struck Goliath", "Goliath struck David")
        self.assertFalse(rp_ok["role_swapped"])
        self.assertTrue(rp_bad["role_swapped"])


if __name__ == "__main__":
    unittest.main()
