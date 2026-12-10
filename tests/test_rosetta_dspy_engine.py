"""Offline unit tests for Project Rosetta DSPy engine and benchmark runner."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import dspy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_dspy_rosetta import (
    evaluate_language_arms,
    render_ebible_panel_report,
    render_rosetta_report,
    summarize_records,
)
from rosetta_dspy_engine import (
    GrammarProfile,
    GrammarRule,
    RuleRetriever,
    assert_zero_leakage,
    make_rosetta_metric,
)
from rosetta_prompt_engine import Char4GramNonCloningGuard, StatisticalSubwordIBM1


class _DummyRosettaLM(dspy.BaseLM):
    """Deterministic offline LM supporting JSONAdapter, BaselineAdapter, and BootstrapFewShot."""

    def __init__(self, fail_source_substr: str = "BAD_VERSE") -> None:
        super().__init__(model="dummy-local")
        self.fail_source_substr = fail_source_substr
        self.calls = 0

    def __call__(self, prompt: str | object | None = None, messages: list[dict] | None = None, **kwargs):
        self.calls += 1
        is_lm15_request = hasattr(prompt, "messages")
        if is_lm15_request:
            raw_blob = json.dumps(
                [{"role": getattr(m, "role", ""), "parts": [getattr(p, "text", str(p)) for p in getattr(m, "parts", ())]} for m in prompt.messages],
                default=str,
            )
        else:
            raw_blob = json.dumps(messages or prompt or "", default=str)

        out_text = self._respond(raw_blob)
        if is_lm15_request:
            from dspy.lm15 import Message, Response, TextPart, Usage

            return Response(
                id="dummy",
                model="dummy-local",
                message=Message(role="assistant", parts=(TextPart(text=out_text),)),
                finish_reason="stop",
                usage=Usage(),
            )
        return [out_text]

    def _respond(self, raw_blob: str) -> str:
        # 1. Grammar induction signature
        if "orthography_notes" in raw_blob and "parallel_sample" in raw_blob:
            return json.dumps(
                {
                    "rules": [
                        {
                            "rule_id": "r_neg",
                            "category": "negation",
                            "english_triggers": ["not", "never"],
                            "rule_text": "Place 'na' before the finite verb for negation.",
                            "examples": ["do not fear -> na wiiwe"],
                        },
                        {
                            "rule_id": "r_syn",
                            "category": "syntax",
                            "english_triggers": [],
                            "rule_text": "Use SVO word order with prepositional 'wa'.",
                            "examples": ["son of man -> mwana wa mtu"],
                        },
                    ],
                    "loanwords": ["Kristo"],
                    "orthography_notes": "Use NFC Latin orthography.",
                }
            )

        # 2. Baseline raw prompt (<translation> tag)
        if "<translation>" in raw_blob:
            if self.fail_source_substr in raw_blob:
                return ""
            return "Mwana wa mtu ahonela.</translation>"

        # 3. Decomposed Plan step (only when PlanTranslationSignature asks to produce key_terms/morph_plan)
        if "Respond with a JSON object" in raw_blob and "key_terms" in raw_blob.split("Respond with a JSON object", 1)[1]:
            return json.dumps(
                {
                    "key_terms": ["son -> mwana", "man -> mtu"],
                    "morph_plan": "Use SVO order with 'wa' genitive connector.",
                }
            )

        # 4. Translation / Repair JSONAdapter step
        if self.fail_source_substr in raw_blob:
            return json.dumps({"translation": ""})
        return json.dumps({"translation": "Mwana wa mtu ahonela."})


class TestRosettaDspyEngine(unittest.TestCase):
    def test_zero_leakage_guard_rejects_vref_and_source_overlap(self) -> None:
        train = [{"vref": "GEN 1:1", "target_index": 0, "source_en": "In the beginning God created."}]
        dev = [{"vref": "GEN 1:2", "target_index": 1, "source_en": "Now the earth was formless."}]
        clean_test = [{"vref": "LUK 15:1", "target_index": 25000, "source_en": "Now all the tax collectors."}]
        assert_zero_leakage(train, dev, clean_test)

        with self.assertRaises(ValueError):
            assert_zero_leakage(train, dev, [{"vref": "GEN 1:1", "source_en": "Different text"}])

        with self.assertRaises(ValueError):
            assert_zero_leakage(train, dev, [{"vref": "EXO 1:1", "target_index": 1, "source_en": "Unique"}])

        with self.assertRaises(ValueError):
            assert_zero_leakage(train, dev, [{"vref": "EXO 1:2", "source_en": "  in the beginning god created. "}])

    def test_rule_retriever_matches_triggers_and_falls_back(self) -> None:
        profile = GrammarProfile(
            iso="tst",
            language_name="TestLang",
            rules=[
                GrammarRule(
                    rule_id="r_neg",
                    category="negation",
                    english_triggers=["not", "never"],
                    rule_text="Negate with pre-verbal 'na'.",
                ),
                GrammarRule(
                    rule_id="r_past",
                    category="tense_aspect",
                    english_triggers=["went", "said"],
                    rule_text="Mark past tense with prefix 'a-'.",
                ),
                GrammarRule(
                    rule_id="r_syn",
                    category="syntax",
                    english_triggers=[],
                    rule_text="Default SVO clause order.",
                ),
                GrammarRule(
                    rule_id="r_prop",
                    category="proper_noun",
                    english_triggers=["jerusalem"],
                    rule_text="Keep biblical names phonetically adapted.",
                ),
            ],
            orthography_notes="NFC Latin.",
        )
        ret = RuleRetriever(profile)
        picked_neg = ret.retrieve("Do not be afraid.", k=2)
        self.assertEqual(picked_neg[0].rule_id, "r_neg")
        self.assertTrue(any(r.category == "syntax" for r in picked_neg))

        formatted = ret.format_rules("He went to Jerusalem.", k=2)
        self.assertIn("[tense_aspect]", formatted)
        self.assertIn("[orthography]", formatted)

        empty_ret = RuleRetriever(None)
        self.assertIn("Follow target exemplar orthography", empty_ret.format_rules("Hello"))

    def test_translation_metric_penalizes_empty_and_cloned_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "guard.txt"
            gp.write_text("This exact forbidden reference sentence must never appear verbatim.\n", encoding="utf-8")
            guard = Char4GramNonCloningGuard(guard_path=gp, threshold=0.35)
            metric = make_rosetta_metric(cloning_guard=guard, with_feedback=False)
            metric_fb = make_rosetta_metric(cloning_guard=guard, with_feedback=True)

            ex = dspy.Example(
                source_en="Do not clone the dictionary.",
                translation="Mwana wa mtu ahonela.",
            )
            self.assertEqual(metric(ex, dspy.Prediction(translation="")), 0.0)
            self.assertEqual(
                metric(ex, dspy.Prediction(translation="This exact forbidden reference sentence must never appear verbatim.")),
                0.0,
            )
            good_sc = metric(ex, dspy.Prediction(translation="Mwana wa mtu ahonela."))
            self.assertGreater(good_sc, 0.75)

            fb_res = metric_fb(ex, dspy.Prediction(translation=""))
            self.assertEqual(fb_res.score, 0.0)
            self.assertIn("Empty", fb_res.feedback)

    def test_four_arms_end_to_end_with_dummy_lm_and_intent_to_treat_scoring(self) -> None:
        train_rows = [
            {"vref": f"MAT 1:{i}", "source_en": f"The son of man spoke word {i}.", "target": f"Mwana wa mtu ahonela {i}."}
            for i in range(1, 9)
        ]
        dev_rows = [
            {"vref": f"MRK 1:{i}", "source_en": f"Do not fear word {i}.", "target": f"Mwana wa mtu ahonela {i}."}
            for i in range(1, 4)
        ]
        test_rows = [
            {"unit_id": "u1", "vref": "LUK 2:1", "source_en": "The son of man came.", "target": "Mwana wa mtu ahonela."},
            {"unit_id": "u2", "vref": "LUK 2:2", "source_en": "BAD_VERSE should fail cleanly.", "target": "Mwana wa mtu ahonela."},
        ]
        exemplars_by_unit = {
            "u1": train_rows[:3],
            "u2": train_rows[:3],
        }
        glossary_by_unit = {
            "u1": [("son", "mwana")],
            "u2": [("son", "mwana")],
        }
        ibm1 = StatisticalSubwordIBM1(n_iter=2).fit(
            [r["source_en"] for r in train_rows],
            [r["target"] for r in train_rows],
        )

        dummy_lm = _DummyRosettaLM(fail_source_substr="BAD_VERSE")
        arms = ["baseline", "dspy_rules", "dspy_decomposed", "dspy_compiled"]

        with tempfile.TemporaryDirectory() as td:
            with dspy.context(lm=dummy_lm, adapter=dspy.JSONAdapter()):
                records, meta = evaluate_language_arms(
                    iso="tst",
                    language_name="TestLang",
                    target_script="Latin",
                    sister_name="",
                    sister_tag="SIS",
                    train_rows=train_rows,
                    dev_rows=dev_rows,
                    test_rows=test_rows,
                    exemplars_by_unit=exemplars_by_unit,
                    glossary_by_unit=glossary_by_unit,
                    arms=arms,
                    optimizer="bootstrap",
                    gepa_budget=10,
                    ibm1=ibm1,
                    cloning_guard=None,
                    existing_notes="",
                    cache_dir=Path(td),
                    reflection_lm=dummy_lm,
                    seed=42,
                )

        self.assertEqual(len(records), 8)
        self.assertEqual(meta["n_rules_induced"], 2)
        self.assertEqual(meta["compiler_used"], "bootstrap")

        # Intent-to-treat: u2 failed across arms and scored 0.0
        u2_rows = [r for r in records if r["unit_id"] == "u2"]
        self.assertTrue(all(r["failed"] and r["chrf_pp"] == 0.0 for r in u2_rows))

        u1_rows = [r for r in records if r["unit_id"] == "u1"]
        self.assertTrue(all((not r["failed"]) and r["chrf_pp"] > 80.0 for r in u1_rows))

        summary = summarize_records(records, arms=arms, seed=42)
        summary["languages"] = {"tst": meta}
        summary["metric_parity_max_diff"] = 0.0
        summary["paired_vs_raw_luna"] = {a: (0.0, 0.0, 0.0) for a in arms}

        rosetta_md = render_rosetta_report(summary, arms=arms)
        ebible_md = render_ebible_panel_report(summary, arms=arms)
        self.assertIn("`dspy_compiled`", rosetta_md)
        self.assertIn("Raw Luna (10-ex, frontier)", ebible_md)


if __name__ == "__main__":
    unittest.main()
