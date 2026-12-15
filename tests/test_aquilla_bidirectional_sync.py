#!/usr/bin/env python3
"""Unit tests for R2-first Rosetta <-> Aquilla bidirectional sync & guardrails."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import aquilla_pull_feedback as pull_mod
import rosetta_r2_sync as r2_mod


class FakeAquillaRest:
    def __init__(self, *, files, cells_by_file, activity_events):
        self._files = files
        self._cells_by_file = cells_by_file
        self._activity_events = activity_events
        self.cells_read_calls = 0

    def get_project(self, project_id: str):
        return {
            "id": project_id,
            "name": "Makhuwa-Meetto (mgh)",
            "lanes": [
                {"id": "src-1", "language": "eng", "role": "source"},
                {"id": "tgt-1", "language": "mgh", "role": "target"},
            ],
        }

    def list_files(self, project_id: str):
        return list(self._files)

    def read_file_cells(self, project_id: str, file_id: str, lane_id: str):
        self.cells_read_calls += 1
        return list(self._cells_by_file.get(file_id, []))

    def list_activity_since(self, project_id: str, *, since_seq: int, kinds: str = "", max_pages: int = 50):
        new_items = [e for e in self._activity_events if int(e["serverSeq"]) > since_seq]
        max_seq = max([since_seq] + [int(e["serverSeq"]) for e in self._activity_events])
        return (new_items, max_seq)


class TestRosettaR2Sync(unittest.TestCase):
    def test_blocks_leakage_keys(self) -> None:
        for bad in (
            "rosetta/corpora/mgh/splits/test.jsonl",
            "rosetta/corpora/mgh/splits/dev.jsonl",
            "rosetta/drafts/mgh/golden_path_100.jsonl",
            "rosetta/drafts/mgh/honeypot.jsonl",
        ):
            with self.assertRaises(ValueError):
                r2_mod.assert_safe_r2_key(bad)

    def test_opsec_routes_sensitive_to_reference_vault(self) -> None:
        draft_k, manifest_k, lane = r2_mod.draft_r2_keys("xyz", {"opsec_tier": "RESTRICTED"})
        self.assertTrue(draft_k.startswith("rosetta/reference/xyz/"))
        self.assertTrue(manifest_k.startswith("rosetta/reference/xyz/"))
        self.assertEqual(lane, "reference_vault")

        rev_k, train_k, st_k, lane2 = r2_mod.human_revisions_r2_keys("xyz", {"opsec_tier": "SENSITIVE"})
        self.assertTrue(rev_k.startswith("rosetta/reference/xyz/"))
        self.assertTrue(train_k.startswith("rosetta/reference/xyz/"))
        self.assertTrue(st_k.startswith("rosetta/reference/xyz/"))
        self.assertEqual(lane2, "reference_vault")

    def test_sync_draft_pulls_r2_when_local_missing_and_uploads_when_local_fuller(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp) / "runs"
            r2_store: dict[str, bytes] = {}

            def fake_get_bytes(key: str, **_kwargs):
                return r2_store.get(key)

            def fake_put_bytes(key: str, data: bytes, **_kwargs):
                r2_store[key] = data
                return {"ok": True, "key": key}

            with mock.patch.object(r2_mod, "r2_get_bytes", side_effect=fake_get_bytes), mock.patch.object(
                r2_mod, "r2_put_bytes", side_effect=fake_put_bytes
            ):
                # 1) Local exists, R2 empty -> uploads local to R2
                run_dir = runs_root / "mgh_pilot"
                run_dir.mkdir(parents=True)
                local_draft = run_dir / "qa_audit_v2.jsonl"
                local_draft.write_text(
                    json.dumps({"vref": "GEN 1:1", "target": "Uchokholhoni", "provenance": "ai_ot"}) + "\n",
                    encoding="utf-8",
                )
                res1 = r2_mod.sync_draft_with_r2("mgh", runs_root=runs_root, r2_enabled=True)
                self.assertEqual(res1.source, "local_uploaded_to_r2")
                self.assertIn("rosetta/drafts/mgh/latest.jsonl", r2_store)
                self.assertIn("rosetta/drafts/mgh/manifest.json", r2_store)

                # 2) On a second host (Mac) with empty runs_root -> pulls from R2
                mac_runs = Path(tmp) / "mac_runs"
                res2 = r2_mod.sync_draft_with_r2("mgh", runs_root=mac_runs, r2_enabled=True)
                self.assertEqual(res2.source, "r2")
                self.assertEqual(res2.verses["GEN 1:1"], ("Uchokholhoni", True))


class TestAquillaFeedbackPull(unittest.TestCase):
    def test_classification_guardrails_and_incremental_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp) / "data" / "languages"
            runs_root = Path(tmp) / "runs"
            splits_dir = data_root / "mgh" / "splits"
            splits_dir.mkdir(parents=True)
            # GEN 1:2 is a held-out test verse -> MUST NOT enter aquilla_human_train.jsonl (Guardrail #2)
            (splits_dir / "test.jsonl").write_text(
                json.dumps({"vref": "GEN 1:2", "source_en": "And the earth", "target": "Gold ref"}) + "\n",
                encoding="utf-8",
            )
            # Local draft has AI text for GEN 1:1, GEN 1:2, GEN 1:3, GEN 1:4
            run_dir = runs_root / "mgh_pilot"
            run_dir.mkdir(parents=True)
            (run_dir / "qa_audit_v2.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"vref": "GEN 1:1", "target": "AI draft 1", "provenance": "ai_ot"}),
                        json.dumps({"vref": "GEN 1:2", "target": "AI draft 2", "provenance": "ai_ot"}),
                        json.dumps({"vref": "GEN 1:3", "target": "AI draft 3 untouched", "provenance": "ai_ot"}),
                        json.dumps({"vref": "GEN 1:4", "target": "AI draft 4 badged", "provenance": "ai_ot"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            cells = [
                # GEN 1:1 -> human edited & validated (should enter BOTH revisions + train!)
                {"side": "source", "cellId": "c1", "canonicalRef": "GEN 1:1", "type": "verse", "value": "In the beginning"},
                {
                    "side": "target",
                    "cellId": "c1",
                    "value": "Human revised 1",
                    "aiDrafted": False,
                    "validated": True,
                    "endorsementCount": 1,
                    "lastEditor": "u_a1b2c3d4",
                },
                # GEN 1:2 -> human edited on HELD-OUT test vref (enters revisions, BLOCKED from train!)
                {"side": "source", "cellId": "c2", "canonicalRef": "GEN 1:2", "type": "verse", "value": "And the earth"},
                {
                    "side": "target",
                    "cellId": "c2",
                    "value": "Human revised 2",
                    "aiDrafted": False,
                    "validated": False,
                    "endorsementCount": 0,
                    "lastEditor": "Real Name Should Never Persist",
                },
                # GEN 1:3 -> pre-badge AI draft (aiDrafted=False, identical text to known AI) -> MUST BE IGNORED
                {"side": "source", "cellId": "c3", "canonicalRef": "GEN 1:3", "type": "verse", "value": "Let there be light"},
                {
                    "side": "target",
                    "cellId": "c3",
                    "value": "AI draft 3 untouched",
                    "aiDrafted": False,
                    "validated": False,
                    "endorsementCount": 0,
                    "lastEditor": "u_bot",
                },
                # GEN 1:4 -> badged unvalidated AI draft -> MUST BE IGNORED
                {"side": "source", "cellId": "c4", "canonicalRef": "GEN 1:4", "type": "verse", "value": "God saw light"},
                {
                    "side": "target",
                    "cellId": "c4",
                    "value": "AI draft 4 badged modified",
                    "aiDrafted": True,
                    "validated": False,
                    "endorsementCount": 0,
                    "lastEditor": "u_bot",
                },
            ]

            fake_rest = FakeAquillaRest(
                files=[{"fileId": "f-gen", "name": "GEN"}],
                cells_by_file={"f-gen": cells},
                activity_events=[
                    {"id": "ev1", "kind": "cell.validate", "fileId": "f-gen", "cellId": "c1", "serverSeq": 42},
                ],
            )

            res1 = pull_mod.pull_project_feedback(
                "mgh",
                "proj-mgh",
                client=fake_rest,
                r2_enabled=False,
                log_hub_trace=False,
                data_root=data_root,
                runs_root=runs_root,
            )
            self.assertEqual(res1["mode"], "full_scan")
            self.assertEqual(res1["total_human_revisions"], 2)
            self.assertEqual(res1["total_validated"], 1)
            self.assertEqual(res1["total_edited"], 1)
            self.assertEqual(res1["training_eligible"], 1)
            self.assertEqual(res1["eval_holdout_excluded_from_train"], 1)
            self.assertEqual(res1["last_server_seq"], 42)
            self.assertEqual(fake_rest.cells_read_calls, 1)

            # Verify OPSEC (real name dropped, u_ pseudonym preserved) + zero-leakage train file
            revs = [
                json.loads(ln)
                for ln in (data_root / "mgh" / "aquilla_human_revisions.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            by_vr = {r["vref"]: r for r in revs}
            self.assertEqual(by_vr["GEN 1:1"]["editor_pseudonym"], "u_a1b2c3d4")
            self.assertIsNone(by_vr["GEN 1:2"]["editor_pseudonym"])
            self.assertTrue(by_vr["GEN 1:2"]["eval_holdout"])
            self.assertFalse(by_vr["GEN 1:2"]["training_eligible"])

            train_rows = [
                json.loads(ln)
                for ln in (data_root / "mgh" / "aquilla_human_train.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual([r["vref"] for r in train_rows], ["GEN 1:1"])

            # Second tick with no new activity -> 0 file reads (incremental_noop!)
            res2 = pull_mod.pull_project_feedback(
                "mgh",
                "proj-mgh",
                client=fake_rest,
                r2_enabled=False,
                log_hub_trace=False,
                data_root=data_root,
                runs_root=runs_root,
            )
            self.assertEqual(res2["mode"], "incremental_noop")
            self.assertEqual(fake_rest.cells_read_calls, 1)


if __name__ == "__main__":
    unittest.main()
