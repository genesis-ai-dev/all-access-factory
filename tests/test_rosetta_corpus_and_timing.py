import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_hub_client import get_timing_totals, record_stage_duration
from sync_corpus_to_r2 import plan_language_sync


class TestRosettaCorpusAndTiming(unittest.TestCase):
    def test_cumulative_stage_durations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "xyz_pilot"
            w1, g1 = record_stage_duration("xyz", "harvest", 36.0, gpu_seconds=0.0, run_dir=run_dir)
            self.assertEqual((w1, g1), (0.01, 0.0))

            w2, g2 = record_stage_duration("xyz", "train_fwd_qlora", 1980.0, gpu_seconds=1980.0, run_dir=run_dir)
            self.assertEqual((w2, g2), (0.56, 0.55))

            w3, g3 = record_stage_duration("xyz", "train_rev_qlora", 1980.0, gpu_seconds=1980.0, run_dir=run_dir)
            self.assertEqual((w3, g3), (1.11, 1.1))

            w4, g4 = record_stage_duration("xyz", "draft_ot", 3600.0, gpu_seconds=3600.0, run_dir=run_dir)
            self.assertEqual((w4, g4), (2.11, 2.1))
            self.assertEqual(get_timing_totals("xyz", run_dir=run_dir), (2.11, 2.1))

    def test_plan_language_sync_two_lane_and_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lang_dir = Path(tmp) / "gju"
            (lang_dir / "splits").mkdir(parents=True)
            (lang_dir / "raw" / "commons").mkdir(parents=True)
            (lang_dir / "reference_only" / "raw").mkdir(parents=True)

            (lang_dir / "seed_parallel.jsonl").write_text('{"en":"hi","target":"salaam"}\n', encoding="utf-8")
            (lang_dir / "grammar_dossier.md").write_text("# Grammar\n", encoding="utf-8")
            (lang_dir / "splits" / "train.jsonl").write_text('{"en":"a","target":"b"}\n', encoding="utf-8")
            (lang_dir / "splits" / "dev.jsonl").write_text('{"en":"dev","target":"secret_dev"}\n', encoding="utf-8")
            (lang_dir / "splits" / "test.jsonl").write_text('{"en":"test","target":"secret_test"}\n', encoding="utf-8")

            (lang_dir / "raw" / "commons" / "clip.webm").write_bytes(b"\x1a\x45\xdf\xa3binary_webm_data")
            (lang_dir / "raw" / "commons" / "clip.webm.en.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")

            secret_book_line = "SECRET_COPYRIGHTED_BOOK_ENTRY_DO_NOT_EXPOSE_PUBLICLY\n"
            (lang_dir / "reference_only" / "raw" / "book.tsv").write_text(secret_book_line, encoding="utf-8")
            (lang_dir / "reference_only" / "research_grammar_notes.md").write_text("# Quantitative Notes\n- 42 entries\n", encoding="utf-8")

            (lang_dir / "sources_inventory.json").write_text(
                json.dumps(
                    {
                        "iso3": "gju",
                        "sources": [
                            {
                                "id": "commons_openspeaks",
                                "title": "Commons Oral",
                                "channel": "Wikimedia Commons",
                                "license": "CC BY-SA 4.0",
                                "status": "verified_open",
                                "url": "https://commons.wikimedia.org/wiki/File:Clip.webm",
                                "records": 1,
                            },
                            {
                                "id": "hf_arr_lexicon",
                                "title": "ARR Lexicon",
                                "channel": "Hugging Face",
                                "license": "Copyrighted Source (ISBN 978-0-00-000000-0)",
                                "status": "reference_synthesized",
                                "url": "https://huggingface.co/datasets/example/arr-lexicon",
                                "records": 100,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            plan = plan_language_sync("gju", lang_dir=lang_dir)
            upload_keys = {u["r2_key"]: u["lane"] for u in plan["uploads"]}

            # Zero-leakage check
            self.assertIn("splits/test.jsonl", plan["skipped_blocked"])
            self.assertIn("splits/dev.jsonl", plan["skipped_blocked"])
            self.assertFalse(any("test.jsonl" in k or "dev.jsonl" in k for k in upload_keys))

            # Reference isolation check
            self.assertEqual(upload_keys.get("rosetta/reference/gju/raw/book.tsv"), "reference_vault")
            self.assertFalse(any(k.startswith("rosetta/corpora/") and "book.tsv" in k for k in upload_keys))

            # Transformative mirror check
            self.assertEqual(
                upload_keys.get("rosetta/corpora/gju/transformative/research_grammar_notes.md"),
                "open_corpus",
            )

            # Binary/media linked-only check with derived structured keys
            linked = plan["corpus_index"]["linked_original_only"]
            self.assertEqual(len(linked), 1)
            self.assertEqual(linked[0]["local_rel_path"], "raw/commons/clip.webm")
            self.assertEqual(linked[0]["original_url"], "https://commons.wikimedia.org/wiki/File:Clip.webm")
            self.assertIn("rosetta/corpora/gju/raw/commons/clip.webm.en.srt", linked[0]["derived_structured_keys"])

            # Ensure corpus_index.json leaks zero raw reference text
            idx_json = json.dumps(plan["corpus_index"])
            self.assertNotIn("SECRET_COPYRIGHTED_BOOK_ENTRY_DO_NOT_EXPOSE_PUBLICLY", idx_json)


if __name__ == "__main__":
    unittest.main()
