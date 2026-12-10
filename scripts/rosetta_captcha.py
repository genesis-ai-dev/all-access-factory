#!/usr/bin/env python3
"""Project Rosetta — Uncheatable Adversarial Translation CAPTCHA Library (`rosetta_captcha`).

A standalone, native corpus verification library designed to be called directly by
adversarial red-team agents against ANY translation corpus (`JSONL`, `vref.txt`, or Aquilla export).

Combines:
  - CAPTCHA-1 (Blind Structured Fact Extraction Parity)
  - CAPTCHA-2 (Blind 4-Way Adversarial Distractor Discrimination)
  - CAPTCHA-3 (Human-Anchored Naturalness & Anti-Leak)
  - CAPTCHA-4 (Cross-Book Proper-Noun Spelling Fission Prosecutor)
  - Objective Falsification v2 (`rosetta_falsification`):
      * Magnitude-insensitive, order-inversion-tolerant `DualSideRelationalProfiler`
      * `OTInNTCrossWitness` (AI OT vs. Human NT quote fidelity calibrated on human Synoptics)
      * 6-Class Typology-Safe Surgical Adversarial Gauntlet (incl. role-swap, entity-swap,
        15% sister-calque, and Markov-2 null calibration)
      * Optional Orthogonal Independent-Model Blind Audit (`--blind-auditor-url`)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from rosetta_blind_auditor import run_blind_audit
from rosetta_falsification import (
    DualSideRelationalProfiler,
    OTInNTCrossWitness,
    run_surgical_falsification_gauntlet,
)
from rosetta_hub_client import log_trace, push_language_progress
from rosetta_onomasticon import audit_corpus_name_fission
from rosetta_prompt_engine import EN_STOPWORDS, NUM_RE, norm_nfc, tokenize

CORE_NEG_RE = re.compile(
    r"\b(not|never|cannot|can't|don't|doesn't|didn't|won't|wouldn't|shouldn't|isn't|aren't|wasn't|weren't)\b",
    re.IGNORECASE,
)


def _get_target(r: dict[str, Any], iso: str) -> str:
    return norm_nfc(r.get("target") or r.get(iso) or r.get("mgh") or "")


def _content_set(text: str) -> set[str]:
    return {w for w in tokenize(text) if w not in EN_STOPWORDS and len(w) >= 3}


def _jaccard_f1(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    ov = len(a & b)
    if ov == 0:
        return 0.0
    p = ov / len(a)
    r = ov / len(b)
    return 2.0 * p * r / (p + r)


def _char4_sim(a: str, b: str) -> float:
    a, b = norm_nfc(a).lower(), norm_nfc(b).lower()
    if len(a) < 4 or len(b) < 4:
        return 0.0
    sa = Counter(a[i : i + 4] for i in range(len(a) - 3))
    sb = Counter(b[i : i + 4] for i in range(len(b) - 3))
    ov = sum((sa & sb).values())
    return 2.0 * ov / (sum(sa.values()) + sum(sb.values()))


def make_adversarial_distractors(
    verse: dict[str, Any],
    same_book_pool: list[dict[str, Any]],
    rng: random.Random,
) -> list[tuple[str, str]]:
    """Build 3 hard adversarial distractors for CAPTCHA-2 (returns list of (label, english_text))."""
    src = norm_nfc(verse["source_en"])
    words = src.split()

    if CORE_NEG_RE.search(src):
        d_pol = CORE_NEG_RE.sub("", src)
        d_pol = re.sub(r"\s+", " ", d_pol).strip()
    else:
        m = re.search(r"\b(will|shall|is|are|was|were|have|has|had|can|must|may|did|do)\b", src, re.IGNORECASE)
        if m:
            d_pol = src[: m.end()] + " not" + src[m.end() :]
        else:
            d_pol = "Do not " + src[0].lower() + src[1:] if src else "Not."

    if len(words) >= 8:
        cut = max(4, int(len(words) * 0.55))
        d_omit = " ".join(words[:cut])
    else:
        d_omit = " ".join(words[: max(1, len(words) // 2)])

    src_set = _content_set(src)
    best_nb = ""
    best_sim = -1.0
    sample_pool = same_book_pool if len(same_book_pool) <= 60 else rng.sample(same_book_pool, 60)
    for cand in sample_pool:
        if cand.get("vref") == verse.get("vref"):
            continue
        sim = _jaccard_f1(src_set, _content_set(cand["source_en"]))
        if sim > best_sim and cand["source_en"].strip().lower() != src.lower():
            best_sim = sim
            best_nb = norm_nfc(cand["source_en"])
    if not best_nb:
        best_nb = "And the people gathered together in the city and spoke to the elders."

    return [
        ("TRUE", src),
        ("DISTRACTOR_POLARITY", d_pol),
        ("DISTRACTOR_OMISSION", d_omit),
        ("DISTRACTOR_NEIGHBOR", best_nb),
    ]


def blind_solve_captcha2(
    bt_en: str,
    stat_bt_en: str,
    tgt_len: int,
    options: list[tuple[str, str]],
) -> dict[str, Any]:
    """BLIND solver: scores each English option ONLY against (bt_en, stat_bt_en, tgt_len)."""
    bt_set = _content_set(bt_en)
    stat_set = _content_set(stat_bt_en)
    bt_neg = bool(CORE_NEG_RE.search(bt_en))
    bt_nums = set(NUM_RE.findall(bt_en))
    est_en_len = max(10.0, tgt_len / 1.05)

    scored = []
    for label, opt_en in options:
        opt_set = _content_set(opt_en)
        opt_neg = bool(CORE_NEG_RE.search(opt_en))
        opt_nums = set(NUM_RE.findall(opt_en))

        s_bt = 0.50 * _jaccard_f1(bt_set, opt_set) + 0.50 * _char4_sim(bt_en, opt_en)
        s_stat = _jaccard_f1(stat_set, opt_set)
        s_pol = 0.22 if (bt_neg == opt_neg) else -0.22
        if opt_nums:
            num_hit = len(opt_nums & bt_nums) / len(opt_nums)
            s_num = 0.15 * (2.0 * num_hit - 1.0)
        else:
            s_num = 0.0
        len_ratio = len(opt_en) / est_en_len
        s_len = -0.18 * abs(len_ratio - 1.0)

        total = 0.45 * s_bt + 0.35 * s_stat + s_pol + s_num + s_len
        scored.append((total, label))

    scored.sort(reverse=True)
    _winner_score, winner_label = scored[0]
    true_score = next(sc for sc, lb in scored if lb == "TRUE")
    runner_up = next(sc for sc, lb in scored if lb != "TRUE")
    margin = true_score - runner_up
    return {
        "passed": winner_label == "TRUE",
        "winner": winner_label,
        "margin": round(margin, 4),
    }


def run_captcha_suite(
    qa_jsonl: Path,
    iso: str = "mgh",
    sample_n: int = 2000,
    blind_auditor_url: str | None = None,
    blind_sample_n: int = 100,
) -> dict[str, Any]:
    """Run all 4 Adversarial Translation CAPTCHAs + Objective Falsification v2."""
    iso = iso.strip().lower()
    rows = [json.loads(l) for l in qa_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        tgt = _get_target(r, iso)
        if tgt and not r.get("target"):
            r["target"] = tgt

    by_book: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_vref: dict[str, dict[str, Any]] = {}
    for r in rows:
        bk = r.get("book") or (r.get("vref", "").split()[0] if r.get("vref") else "GEN")
        r["book"] = bk
        by_book[bk].append(r)
        if r.get("vref"):
            by_vref[r["vref"]] = r

    rng = random.Random(42)
    human_rows = [r for r in rows if r.get("provenance") == "human_open_ebible"]
    ai_rows = [r for r in rows if r.get("provenance") != "human_open_ebible"]

    def eval_slice(slice_rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        if not slice_rows:
            return {
                "slice": label,
                "n_tested": 0,
                "captcha1_fact_parity_pct": 0.0,
                "captcha2_blind_4way_id_pct": 0.0,
                "captcha2_mean_margin": 0.0,
                "captcha2_confusions": {},
                "captcha3_naturalness_pct": 0.0,
                "all_3_captchas_pass_pct": 0.0,
            }
        sub = slice_rows if len(slice_rows) <= sample_n else rng.sample(slice_rows, sample_n)
        c1_pass = 0
        c2_pass = 0
        c3_pass = 0
        all_pass = 0
        fail_winners: Counter[str] = Counter()
        margins: list[float] = []

        for r in sub:
            defects = r.get("defects", [])
            tgt = _get_target(r, iso)
            c1_ok = not any(
                d.startswith(("POLARITY_MISMATCH", "NUMBER_DROP", "SEVERE_TRUNCATION", "LOW_STAT_BT_RECALL", "EMPTY_VERSE", "ROLE_SWAP", "ENTITY_SWAP"))
                for d in defects
            )
            opts = make_adversarial_distractors(r, by_book[r["book"]], rng)
            rng.shuffle(opts)
            c2 = blind_solve_captcha2(r.get("bt_en", ""), r.get("stat_bt_en", ""), len(tgt), opts)
            c2_ok = c2["passed"]
            margins.append(c2["margin"])
            if not c2_ok:
                fail_winners[c2["winner"]] += 1
            c3_ok = not any(
                d.startswith(("REPETITION_LOOP", "FOREIGN_LEAK", "UNNATURAL_SYNTAX", "INVALID_SCRIPT_CHARS"))
                for d in defects
            )

            c1_pass += int(c1_ok)
            c2_pass += int(c2_ok)
            c3_pass += int(c3_ok)
            all_pass += int(c1_ok and c2_ok and c3_ok)

        n = max(len(sub), 1)
        return {
            "slice": label,
            "n_tested": len(sub),
            "captcha1_fact_parity_pct": round(100.0 * c1_pass / n, 2),
            "captcha2_blind_4way_id_pct": round(100.0 * c2_pass / n, 2),
            "captcha2_mean_margin": round(statistics.mean(margins), 4),
            "captcha2_confusions": dict(fail_winners),
            "captcha3_naturalness_pct": round(100.0 * c3_pass / n, 2),
            "all_3_captchas_pass_pct": round(100.0 * all_pass / n, 2),
        }

    sabotaged_pass = 0
    sab_pool = human_rows or rows
    sab_sample = rng.sample(sab_pool, min(400, len(sab_pool)))
    for r in sab_sample:
        opts = make_adversarial_distractors(r, by_book[r["book"]], rng)
        bad_bt = next(txt for lb, txt in opts if lb == "DISTRACTOR_OMISSION")
        tgt = _get_target(r, iso)
        c2_bad = blind_solve_captcha2(
            bad_bt,
            r.get("stat_bt_en", "")[: len(r.get("stat_bt_en", "")) // 2],
            len(tgt) // 2,
            opts,
        )
        sabotaged_pass += int(c2_bad["passed"])
    sabotage_catch_pct = round(100.0 * (1.0 - sabotaged_pass / max(len(sab_sample), 1)), 2)

    fissions = audit_corpus_name_fission(rows, {})

    # Objective Falsification v2: DualSideRelationalProfiler + OT-in-NT Cross-Witness + 6-Class Gauntlet
    dual_side_profile: dict[str, Any] = {"status": "skipped_insufficient_human_spine"}
    surgical_gauntlet: dict[str, Any] = {"status": "skipped_insufficient_human_spine"}
    if len(human_rows) >= 6:
        profiler = DualSideRelationalProfiler(human_rows, iso=iso)
        ai_eval_sub = ai_rows if len(ai_rows) <= 300 else rng.sample(ai_rows, 300)
        ai_prof_scores = [
            profiler.score_verse(r.get("source_en", ""), _get_target(r, iso), r.get("bt_en", ""))
            for r in ai_eval_sub
        ]
        dual_side_profile = {
            **profiler.summary_stats(),
            "ai_sample_n": len(ai_prof_scores),
            "ai_mean_z_profile_iso": round(statistics.mean(x["z_profile_iso"] for x in ai_prof_scores), 3) if ai_prof_scores else None,
            "ai_mean_z_order": round(statistics.mean(x["z_order"] for x in ai_prof_scores), 3) if ai_prof_scores else None,
            "ai_mean_z_salience_ratio": round(statistics.mean(x["z_salience_ratio"] for x in ai_prof_scores), 3) if ai_prof_scores else None,
            "ai_role_swap_flags": sum(1 for x in ai_prof_scores if x["role_parity"].get("role_swapped")),
            "ai_entity_swap_flags": sum(1 for x in ai_prof_scores if x["entity_bijection"].get("swapped_entities")),
            "ai_corroborated_polarity_flags": sum(1 for x in ai_prof_scores if x["polarity"].get("polarity_mismatch")),
        }
        surgical_gauntlet = run_surgical_falsification_gauntlet(
            profiler,
            rows,
            iso=iso,
            sample_n=min(250, sample_n),
        )

    ot_in_nt = OTInNTCrossWitness(by_vref, iso=iso).evaluate()

    ai_slice_res = eval_slice(ai_rows, "ai_draft")
    ai_green_res = eval_slice([r for r in ai_rows if r.get("badge") == "GREEN"], "ai_draft_GREEN")

    report: dict[str, Any] = {
        "iso3": iso,
        "corpus": str(qa_jsonl),
        "human_spine": eval_slice(human_rows, "human_open_ebible"),
        "ai_draft": ai_slice_res,
        "ai_draft_green_only": ai_green_res,
        # Backward-compatible aliases
        "ai_ot_v2": ai_slice_res,
        "ai_ot_v2_green_only": ai_green_res,
        "anti_cheat_proof": {
            "sabotage_type": "50% clause omission",
            "n_tested": len(sab_sample),
            "captcha2_rejection_rate_pct": sabotage_catch_pct,
        },
        "captcha4_prosecutor": {
            "spelling_fission_clusters": len(fissions),
            "top_10_indictments": fissions[:10],
        },
        "dual_side_profile": dual_side_profile,
        "ot_in_nt_cross_witness": ot_in_nt,
        "surgical_falsification_gauntlet": surgical_gauntlet,
    }

    if blind_auditor_url:
        report["independent_blind_audit"] = run_blind_audit(
            iso,
            qa_jsonl,
            endpoint=blind_auditor_url,
            sample_n=blind_sample_n,
        )

    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-jsonl", type=Path, default=ROOT / "runs" / "mgh_pilot" / "qa_audit_v2.jsonl")
    ap.add_argument("--iso", default="mgh")
    ap.add_argument("--sample-n", type=int, default=2000)
    ap.add_argument("--blind-auditor-url", default=None, help="Optional OpenAI-compatible endpoint for independent blind audit")
    ap.add_argument("--blind-sample-n", type=int, default=80)
    ap.add_argument("--sync-hub", action="store_true")
    args = ap.parse_args()

    iso = args.iso.strip().lower()
    rep = run_captcha_suite(
        args.qa_jsonl,
        iso=iso,
        sample_n=args.sample_n,
        blind_auditor_url=args.blind_auditor_url,
        blind_sample_n=args.blind_sample_n,
    )
    out = args.qa_jsonl.parent / "rosetta_captcha_report.json"
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== PROJECT ROSETTA — ADVERSARIAL TRANSLATION CAPTCHA REPORT ===")
    for k in ("human_spine", "ai_draft", "ai_draft_green_only"):
        s = rep[k]
        print(
            f"  {s['slice']:18s} (n={s['n_tested']:4d}) | "
            f"C1(Fact)={s['captcha1_fact_parity_pct']:5.1f}% | "
            f"C2(4-Way Blind ID)={s['captcha2_blind_4way_id_pct']:5.1f}% (margin={s['captcha2_mean_margin']:+.3f}) | "
            f"C3(FastNat)={s['captcha3_naturalness_pct']:5.1f}% | "
            f"ALL-3={s['all_3_captchas_pass_pct']:5.1f}%"
        )
        print(f"    C2 confusions: {s['captcha2_confusions']}")
    print(f"  Anti-Cheat Proof (50% Omission Sabotage Rejected): {rep['anti_cheat_proof']['captcha2_rejection_rate_pct']}%")
    print(f"  CAPTCHA-4 Cross-Book Spelling Fission Indictments: {rep['captcha4_prosecutor']['spelling_fission_clusters']} clusters")
    ds = rep.get("dual_side_profile") or {}
    if "human_order_tau_mu" in ds:
        print(
            f"  Dual-Side Profile: tau_mu={ds['human_order_tau_mu']:+.3f} (flip={ds['human_order_flip_rate']:.3f}) | "
            f"AI z_iso={ds.get('ai_mean_z_profile_iso')} | z_order={ds.get('ai_mean_z_order')} | "
            f"role_swaps={ds.get('ai_role_swap_flags')} | entity_swaps={ds.get('ai_entity_swap_flags')}"
        )
    otw = rep.get("ot_in_nt_cross_witness") or {}
    if otw.get("ot_in_nt_pairs_checked"):
        print(
            f"  OT-in-Human-NT Witness: {otw['ot_in_nt_pairs_checked']} quotes | "
            f"mean_ratio={otw['mean_ot_in_nt_ratio']} (human_synoptic_mu={otw['human_synoptic_ratio_mu']}, z={otw['mean_z_vs_human_synoptic']})"
        )
    sg = rep.get("surgical_falsification_gauntlet") or {}
    if sg.get("status") == "ok":
        print(f"  Surgical Gauntlet: human_FP={sg['human_false_positive_pct']}% | z_vs_markov2={sg['z_human_above_markov2_null']}")
        for pname, pval in (sg.get("probes") or {}).items():
            print(f"    {pname:20s}: AUROC={pval.get('auroc')} | rej={pval.get('rejection_rate_pct')}% (n={pval.get('n_tested')})")

    if args.sync_hub:
        c_pass = rep.get("ai_draft_green_only", {}).get("captcha2_blind_4way_id_pct") or rep.get("ai_draft", {}).get("captcha2_blind_4way_id_pct")
        c_rej = rep.get("anti_cheat_proof", {}).get("captcha2_rejection_rate_pct")
        push_language_progress(
            iso,
            captcha_pass_pct=c_pass,
            captcha_reject_pct=c_rej,
            summary=(
                f"Adversarial CAPTCHA + Falsification v2 for {iso}: "
                f"C2_GREEN={c_pass}%, anti-cheat_reject={c_rej}%, "
                f"z_vs_M2={sg.get('z_human_above_markov2_null')}"
            ),
        )
        log_trace(
            stage="qa",
            action="adversarial_captcha_v2",
            iso3=iso,
            status="ok",
            summary=f"CAPTCHA + Objective Falsification v2 completed for {iso}",
            payload={
                "human_spine": rep["human_spine"],
                "ai_draft": rep["ai_draft"],
                "ai_draft_green_only": rep["ai_draft_green_only"],
                "dual_side_profile": ds,
                "ot_in_nt_cross_witness": {
                    k: v for k, v in otw.items() if k not in ("worst_discrepancies", "best_matches")
                },
                "surgical_falsification_gauntlet": sg,
                "independent_blind_audit": rep.get("independent_blind_audit"),
            },
        )
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
