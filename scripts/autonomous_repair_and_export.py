#!/usr/bin/env python3
"""Layer 6 & 7: Closed-Loop Monotonic Autonomous Repair + Full Whole-Bible Export.

Takes ALL RED (and worst AMBER) AI OT verses from `qa_audit_v1.jsonl`:
  1. Converts each verse's 7-layer defect diagnosis into a targeted repair prompt + expanded AQU-2727 (k=7).
  2. Generates K=4 diverse repair candidates via `mgh_fwd.gguf` on GPU 1.
  3. Runs BLIND reverse back-translation (`mgh_rev.gguf`) on every repair candidate.
  4. Re-scores every candidate across ALL 7 QA layers and accepts strictly monotonically!
  5. Exports:
     - `mgh_whole_bible_v2.txt` (standard 41,899-line vref.txt format)
     - `usfm/` (66 USFM 3.0 book files ready for direct Aquilla import)
     - `aquilla_qa_heatmap.jsonl` (full 30,952-verse dual-axis + back-translation QA heatmap)
     - `dmm_dbs_kit_mgh.md` (30-story Creation-to-Christ DMM Discovery Bible Study starter kit)
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from autonomous_qa_engine import BeyondConsultantQAEngine, run_audit_bible, strict_loop_penalty
from pilot_translate_and_bt import LlamaServerContext
from rosetta_hub_client import record_stage_duration, resolve_lang_meta
from rosetta_playbook import load_open_support_pairs, resolve_model_gguf
from rosetta_prompt_engine import (
    AQU2727Retriever,
    StatisticalSubwordIBM1,
    build_forward_prompt,
    build_reverse_prompt,
    norm_nfc,
)

BOOK_ORDER = [
    ("GEN", "01", "Genesis"), ("EXO", "02", "Exodus"), ("LEV", "03", "Leviticus"),
    ("NUM", "04", "Numbers"), ("DEU", "05", "Deuteronomy"), ("JOS", "06", "Joshua"),
    ("JDG", "07", "Judges"), ("RUT", "08", "Ruth"), ("1SA", "09", "1 Samuel"),
    ("2SA", "10", "2 Samuel"), ("1KI", "11", "1 Kings"), ("2KI", "12", "2 Kings"),
    ("1CH", "13", "1 Chronicles"), ("2CH", "14", "2 Chronicles"), ("EZR", "15", "Ezra"),
    ("NEH", "16", "Nehemiah"), ("EST", "17", "Esther"), ("JOB", "18", "Job"),
    ("PSA", "19", "Psalms"), ("PRO", "20", "Proverbs"), ("ECC", "21", "Ecclesiastes"),
    ("SNG", "22", "Song of Solomon"), ("ISA", "23", "Isaiah"), ("JER", "24", "Jeremiah"),
    ("LAM", "25", "Lamentations"), ("EZK", "26", "Ezekiel"), ("DAN", "27", "Daniel"),
    ("HOS", "28", "Hosea"), ("JOL", "29", "Joel"), ("AMO", "30", "Amos"),
    ("OBA", "31", "Obadiah"), ("JON", "32", "Jonah"), ("MIC", "33", "Micah"),
    ("NAM", "34", "Nahum"), ("HAB", "35", "Habakkuk"), ("ZEP", "36", "Zephaniah"),
    ("HAG", "37", "Haggai"), ("ZEC", "38", "Zechariah"), ("MAL", "39", "Malachi"),
    ("MAT", "41", "Matthew"), ("MRK", "42", "Mark"), ("LUK", "43", "Luke"),
    ("JHN", "44", "John"), ("ACT", "45", "Acts"), ("ROM", "46", "Romans"),
    ("1CO", "47", "1 Corinthians"), ("2CO", "48", "2 Corinthians"), ("GAL", "49", "Galatians"),
    ("EPH", "50", "Ephesians"), ("PHP", "51", "Philippians"), ("COL", "52", "Colossians"),
    ("1TH", "53", "1 Thessalonians"), ("2TH", "54", "2 Thessalonians"), ("1TI", "55", "1 Timothy"),
    ("2TI", "56", "2 Timothy"), ("TIT", "57", "Titus"), ("PHM", "58", "Philemon"),
    ("HEB", "59", "Hebrews"), ("JAS", "60", "James"), ("1PE", "61", "1 Peter"),
    ("2PE", "62", "2 Peter"), ("1JN", "63", "1 John"), ("2JN", "64", "2 John"),
    ("3JN", "65", "3 John"), ("JUD", "66", "Jude"), ("REV", "67", "Revelation"),
]


DETERMINISTIC_HARD_DEFECTS = (
    "REPETITION_LOOP",
    "EMPTY_VERSE",
    "FOREIGN_LEAK",
    "INVALID_SCRIPT_CHARS",
    "NUMBER_DROP",
)


def _get_target(r: dict[str, Any], iso: str) -> str:
    return norm_nfc(r.get("target") or r.get(iso) or r.get("mgh") or "")


def defects_to_guidance(defects: list[str], target_name: str = "Target", sister_name: str = "Sister") -> str:
    notes: list[str] = []
    for d in defects:
        if d.startswith(("EMPTY_VERSE", "SEVERE_TRUNCATION", "LOW_STAT_BT_RECALL")):
            notes.append("Translate every clause completely; do not omit any part of the verse.")
        elif d.startswith("SEVERE_EXPANSION"):
            notes.append("Be concise and faithful; do not add extra clauses not in the source.")
        elif d.startswith("FOREIGN_LEAK"):
            notes.append(f"Use ONLY pure {target_name} words; do not copy English or {sister_name} words.")
        elif d.startswith("POLARITY_MISMATCH"):
            notes.append("Preserve exact negation/affirmation polarity from the source verse.")
        elif d.startswith("NUMBER_DROP"):
            nums = d.split(":", 1)[1] if ":" in d else ""
            notes.append(f"Include the exact numbers from the source ({nums}).")
        elif d.startswith("KEY_TERM_DRIFT"):
            terms = d.split(":", 1)[1] if ":" in d else ""
            notes.append(f"Use the standard {target_name} biblical key terms from GLOSSARY for: {terms}.")
        elif d.startswith("REPETITION_LOOP"):
            notes.append("Avoid repeating words or phrases.")
        elif d.startswith("ROLE_SWAP"):
            notes.append("Preserve who did what to whom (exact participant roles).")
        elif d.startswith("ENTITY_SWAP"):
            notes.append("Preserve the exact proper names from the source verse without substituting other names.")
        elif d.startswith("UNNATURAL_SYNTAX"):
            notes.append(f"Use natural idiomatic {target_name} word order and phrasing.")
        elif d.startswith(("LOW_BLIND_BT_SEMANTIC", "LOW_FASTISO")):
            notes.append(f"Translate the exact meaning faithfully so a back-translation matches the English and {sister_name} source.")
    if not notes:
        return f"Translate faithfully and naturally into pure {target_name}."
    # Deduplicate preserving order
    return " ".join(dict.fromkeys(notes))


def export_deliverables(iso: str, run_dir: Path, qa_jsonl: Path) -> None:
    lang_meta = resolve_lang_meta(iso)
    lang_name = lang_meta["name"]
    rows = [json.loads(l) for l in qa_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_vref = {r["vref"]: r for r in rows}

    # 1. Standard 41,899-line vref.txt-aligned Whole Bible
    vrefs = (ROOT / "data/catalogs/vref.txt").read_text(encoding="utf-8").splitlines()
    out_txt = run_dir / f"{iso}_whole_bible_v2.txt"
    with out_txt.open("w", encoding="utf-8") as f:
        for vr in vrefs:
            r = by_vref.get(vr.strip())
            f.write((_get_target(r, iso) if r else "") + "\n")

    # 2. 66 USFM 3.0 files ready for Aquilla import
    usfm_dir = run_dir / "usfm"
    usfm_dir.mkdir(parents=True, exist_ok=True)
    by_book: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_book[r["book"]].append(r)

    books_written = 0
    for code, num, name in BOOK_ORDER:
        items = by_book.get(code, [])
        if not items:
            continue
        lines = [
            f"\\id {code} {lang_name} ({iso}) All-Access Pilot Whole Bible (Open AI First-Draft + Open Human Spine, CC0 1.0)",
            f"\\h {name}",
            f"\\toc1 {name}",
            f"\\toc2 {name}",
            f"\\toc3 {code}",
            f"\\mt1 {name}",
        ]
        cur_chap = ""
        for r in items:
            # vref e.g. "EXO 1:1"
            _, cv = r["vref"].split()
            ch, vs = cv.split(":")
            if ch != cur_chap:
                cur_chap = ch
                lines.append(f"\\c {ch}")
                lines.append("\\p")
            lines.append(f"\\v {vs} {_get_target(r, iso)}")
        (usfm_dir / f"{num}_{code}.usfm").write_text("\n".join(lines) + "\n", encoding="utf-8")
        books_written += 1

    # 3. Aquilla QA Heatmap JSONL
    heatmap_path = run_dir / "aquilla_qa_heatmap.jsonl"
    with heatmap_path.open("w", encoding="utf-8") as f:
        for r in rows:
            tgt_val = _get_target(r, iso)
            f.write(json.dumps({
                "vref": r["vref"],
                "provenance": r["provenance"],
                "badge": r["badge"],
                "composite_qa": r["composite_qa"],
                "defects": r["defects"],
                "target": tgt_val,
                iso: tgt_val,
                "bt_en": r["bt_en"],
                "stat_bt_en": r["stat_bt_en"],
                "scores": r["scores"],
            }, ensure_ascii=False) + "\n")

    # 4. 30-Story Creation-to-Christ DMM Discovery Bible Study Starter Kit
    dbs = json.loads((ROOT / "panels/dmm_dbs_core.json").read_text(encoding="utf-8"))
    kit_lines = [
        f"# {lang_name} (`{iso}`) — Creation-to-Christ DMM Discovery Bible Study (DBS) Starter Kit",
        "",
        "> **Transparent Community Ownership Notice:** AI-drafted books are Open AI First-Drafts (`CC0 1.0`) produced for local DMM testing, editing, and full community ownership in Aquilla & LangQuest. Every verse carries an automated 7-layer QA badge (`[G]` Green / `[A]` Amber / `[R]` Red) so facilitators know where to listen closely.",
        "",
        "## Standard DBS Group Questions",
    ]
    for q in dbs["dbs_questions"]:
        kit_lines.append(f"- {q}")
    kit_lines.append("")

    for st in dbs["stories"]:
        ref = st["ref"]  # e.g. "EXO 12:1-28"
        m = re.match(r"([0-9A-Z]+)\s+(\d+):(\d+)-(\d+)", ref)
        if not m:
            continue
        bk, ch, v1, v2 = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        kit_lines.append("---")
        kit_lines.append(f"## {st['id']} — {st['title']} (`{ref}`)")
        kit_lines.append("")
        for vn in range(v1, v2 + 1):
            vr = f"{bk} {ch}:{vn}"
            r = by_vref.get(vr)
            if not r:
                continue
            b_tag = r["badge"][0]
            prov_tag = "H" if r["provenance"] == "human_open_ebible" else "AI"
            kit_lines.append(f"**{ch}:{vn}** `[{b_tag}|{prov_tag}]` {_get_target(r, iso)}")
        kit_lines.append("")

    dbs_path = run_dir / f"dmm_dbs_kit_{iso}.md"
    dbs_path.write_text("\n".join(kit_lines), encoding="utf-8")
    print(f"Exported deliverables: {out_txt.name}, {books_written} USFM books, {heatmap_path.name}, {dbs_path.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", default="mgh")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--max-repair", type=int, default=3500, help="Max flagged AI verses to repair (all deterministic hard-defects + RED + worst AMBER)")
    ap.add_argument("--k-cands", type=int, default=3, help="Repair candidates per flagged verse")
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--base-model", default=None, help="Optional GGUF model alias or path (e.g. qwen3-4b, qwen4-35b-a3b)")
    ap.add_argument("--sync-hub", action="store_true", help="Sync final v2 QA audit to ai.frontierrnd.com")
    args = ap.parse_args()

    iso = args.iso.strip().lower()
    t_repair_start = time.time()
    lang_meta = resolve_lang_meta(iso)
    run_dir = args.run_dir or (ROOT / "runs" / f"{iso}_pilot")
    from rosetta_prompt_engine import load_shunt_context

    shunt_ctx = load_shunt_context(run_dir)
    qa_v1_path = run_dir / "qa_audit_v1.jsonl"
    qa_rows = [json.loads(l) for l in qa_v1_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Guarantee ALL deterministic hard-defect verses are repaired first, then remaining RED, shunt-flagged, and AMBER
    ai_rows = [r for r in qa_rows if r.get("provenance") != "human_open_ebible" and r.get("vref")]
    qa_by_vref = {r["vref"]: r for r in ai_rows}
    hard_defects = [
        r for r in ai_rows
        if any(d.startswith(DETERMINISTIC_HARD_DEFECTS) for d in (r.get("defects") or []))
    ]
    hard_defects.sort(key=lambda r: r["composite_qa"])
    selected_vrefs = {r["vref"] for r in hard_defects}

    ai_red = [r for r in ai_rows if r["badge"] == "RED" and r["vref"] not in selected_vrefs]
    ai_red.sort(key=lambda r: r["composite_qa"])
    for r in ai_red:
        selected_vrefs.add(r["vref"])

    shunt_extra = []
    for vr in shunt_ctx.flagged_vrefs():
        if vr not in selected_vrefs and vr in qa_by_vref:
            shunt_extra.append(qa_by_vref[vr])
            selected_vrefs.add(vr)

    remaining_amber = [r for r in ai_rows if r["badge"] == "AMBER" and r["vref"] not in selected_vrefs]
    remaining_amber.sort(key=lambda r: r["composite_qa"])

    extra_budget = max(0, args.max_repair - len(hard_defects))
    targets = hard_defects + (ai_red + shunt_extra + remaining_amber)[:extra_budget]
    print(
        f"\n=== Layer 6 Closed-Loop Monotonic Repair ({iso}): {len(targets):,} targets "
        f"({len(hard_defects):,} deterministic-hard + {max(0, len(targets)-len(hard_defects)):,} RED/shunt/AMBER) ===",
        flush=True,
    )

    human_rows, support_src = load_open_support_pairs(iso, min_pairs=6)
    print(f"  Repair retriever/IBM1 fitted on {len(human_rows):,} support pairs ({support_src})", flush=True)
    fwd_ret = AQU2727Retriever(human_rows, key_field="source_en")
    rev_ret = AQU2727Retriever(human_rows, key_field="target")
    ibm1 = StatisticalSubwordIBM1(n_iter=4).fit([r["source_en"] for r in human_rows], [r["target"] for r in human_rows])

    fwd_gguf = run_dir / "checkpoints" / f"{iso}_fwd.gguf"
    rev_gguf = run_dir / "checkpoints" / f"{iso}_rev.gguf"

    # 1. Generate K diverse diagnostic repair candidates per target verse (checkpointed!)
    temps = [0.0, 0.40, 0.65, 0.80][:args.k_cands]
    cands_by_vref: dict[str, list[str]] = defaultdict(list)
    gen_ckpt = run_dir / "repair_gen_ckpt.jsonl"
    if gen_ckpt.exists():
        for ln in gen_ckpt.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                for c_txt in rec.get("cands", []):
                    if c_txt and c_txt not in cands_by_vref[rec["vref"]]:
                        cands_by_vref[rec["vref"]].append(c_txt)
        print(f"  Resumed repair_gen_ckpt: {len(cands_by_vref):,} verses already have candidates.", flush=True)

    todo_targets = [r for r in targets if r["vref"] not in cands_by_vref]
    base_gguf = resolve_model_gguf(args.base_model) if args.base_model else None
    if todo_targets:
        t0 = time.time()
        with LlamaServerContext(fwd_gguf, port=args.port, parallel=args.parallel, gpu=args.gpu, base_gguf=base_gguf) as srv:
            batch_sz = 250
            with gen_ckpt.open("a", encoding="utf-8") as ck_f:
                for start in range(0, len(todo_targets), batch_sz):
                    chunk = todo_targets[start:start + batch_sz]
                    jobs: list[tuple[str, str, float, int]] = []
                    for r in chunk:
                        en = r["source_en"]
                        sis = r.get("source_sister") or r.get("source_swh") or ""
                        ex = fwd_ret.retrieve(en, k=6)
                        gloss = ibm1.glossary_hints(en, max_terms=10)
                        bk = (r.get("book") or r["vref"].split(" ", 1)[0]).strip()
                        shunt_gloss, shunt_note = shunt_ctx.verse_guidance(
                            r["vref"], book=bk, source_en=en
                        )
                        if shunt_gloss:
                            seen_src = {s.lower() for s, _ in shunt_gloss}
                            gloss = shunt_gloss + [(s, t) for s, t in gloss if s.lower() not in seen_src]
                        note = defects_to_guidance(
                            r.get("defects") or [],
                            target_name=lang_meta["name"],
                            sister_name=lang_meta["sister_name"],
                        )
                        if shunt_note:
                            note = f"{note}; {shunt_note}" if note else shunt_note
                        prompt = build_forward_prompt(
                            en,
                            sis,
                            ex,
                            gloss[:12],
                            target_name=lang_meta["name"],
                            target_iso=iso,
                            sister_name=lang_meta["sister_name"],
                            sister_tag=lang_meta["sister_tag"],
                            repair_note=note,
                        )
                        for ci, temp in enumerate(temps):
                            jobs.append((r["vref"], prompt, temp, 100 + ci))
                    chunk_cands: dict[str, list[str]] = defaultdict(list)
                    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
                        futs = {
                            pool.submit(
                                srv.complete, p, stop=["</translation>", "\n"], max_tokens=190,
                                temperature=tp, repeat_penalty=1.18, seed=sd
                            ): vr
                            for vr, p, tp, sd in jobs
                        }
                        for f in as_completed(futs):
                            vr = futs[f]
                            txt = f.result()
                            if txt and txt not in chunk_cands[vr]:
                                chunk_cands[vr].append(txt)
                    for r in chunk:
                        vr = r["vref"]
                        cands_by_vref[vr] = chunk_cands[vr]
                        ck_f.write(json.dumps({"vref": vr, "cands": chunk_cands[vr]}, ensure_ascii=False) + "\n")
                    ck_f.flush()
                    done_v = start + len(chunk)
                    print(
                        f"  [repair-gen] {done_v:,}/{len(todo_targets):,} verses ({done_v*args.k_cands/max(time.time()-t0,0.1):.1f} c/s)",
                        flush=True,
                    )

    if targets:
        # 2. Blind Reverse Back-Translate EVERY unique repair candidate (checkpointed!)
        cand_items: list[tuple[str, str, dict[str, Any]]] = []
        target_by_vref = {r["vref"]: r for r in targets}
        for vr, c_list in cands_by_vref.items():
            if vr not in target_by_vref:
                continue
            base_r = target_by_vref[vr]
            base_tgt = _get_target(base_r, iso)
            for c_txt in c_list:
                if c_txt != base_tgt and strict_loop_penalty(c_txt) > -0.5:
                    cand_items.append((vr, c_txt, base_r))

        bt_ckpt = run_dir / "repair_bt_ckpt.jsonl"
        bt_cache: dict[tuple[str, str], str] = {}
        if bt_ckpt.exists():
            for ln in bt_ckpt.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    bt_cache[(rec["vref"], rec.get("target") or rec.get("mgh") or "")] = rec["bt_en"]

        todo_bt = [(vr, c_txt) for vr, c_txt, _ in cand_items if (vr, c_txt) not in bt_cache]
        if todo_bt:
            t1 = time.time()
            with LlamaServerContext(rev_gguf, port=args.port, parallel=args.parallel, gpu=args.gpu, base_gguf=base_gguf) as srv:
                batch_sz = 500
                with bt_ckpt.open("a", encoding="utf-8") as ck_f:
                    for start in range(0, len(todo_bt), batch_sz):
                        chunk = todo_bt[start:start + batch_sz]
                        prompts_rev = []
                        for vr, c_txt in chunk:
                            ex = rev_ret.retrieve(c_txt, k=5, exclude_vref=vr, exclude_chapter=vr.split(":")[0])
                            prompts_rev.append((vr, c_txt, build_reverse_prompt(c_txt, ex, target_name=lang_meta["name"], target_iso=iso)))
                        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
                            futs = {
                                pool.submit(srv.complete, p, stop=["</english>", "\n"], max_tokens=180, temperature=0.0): (vr, c_txt)
                                for vr, c_txt, p in prompts_rev
                            }
                            for f in as_completed(futs):
                                vr, c_txt = futs[f]
                                bt_txt = f.result()
                                bt_cache[(vr, c_txt)] = bt_txt
                                ck_f.write(json.dumps({"vref": vr, "target": c_txt, iso: c_txt, "bt_en": bt_txt}, ensure_ascii=False) + "\n")
                        ck_f.flush()
                        done_c = start + len(chunk)
                        print(f"  [repair-bt]  {done_c:,}/{len(todo_bt):,} cands ({done_c/max(time.time()-t1,0.1):.1f} c/s)", flush=True)
        bt_cands = [bt_cache.get((vr, c_txt), "") for vr, c_txt, _ in cand_items]

        # 3. Re-score ALL repair candidates across ALL 7 QA layers & accept STRICTLY MONOTONICALLY!
        qa = BeyondConsultantQAEngine(human_rows, iso=iso)
        human_bt_cos = [r["scores"]["bt_cos"] for r in qa_rows if r["provenance"] == "human_open_ebible"]
        bt_mu = statistics.mean(human_bt_cos) if human_bt_cos else 0.72
        bt_sd = max(0.05, statistics.pstdev(human_bt_cos)) if len(human_bt_cos) > 1 else 0.14

        eval_recs = []
        for (vr, c_txt, base_r), bt_txt in zip(cand_items, bt_cands):
            eval_recs.append({
                "vref": vr,
                "book": base_r["book"],
                "provenance": "ai_repaired_v2",
                "source_en": base_r["source_en"],
                "source_sister": base_r.get("source_sister") or base_r.get("source_swh") or "",
                "target": c_txt,
                iso: c_txt,
                "bt_en": bt_txt,
            })
        scored_cands = qa.score_batch(eval_recs, bt_sem_mu=bt_mu, bt_sem_sd=bt_sd)

        best_per_vref: dict[str, dict[str, Any]] = {}
        for sc in scored_cands:
            vr = sc["vref"]
            if sc["scores"]["strict_loop"] <= -0.5:
                continue
            prev = best_per_vref.get(vr)
            if prev is None or sc["composite_qa"] > prev["composite_qa"]:
                best_per_vref[vr] = sc

        accepted = 0
        red_fixed = 0
        delta_comp: list[float] = []
        repaired_map: dict[str, tuple[str, str]] = {}

        for r in targets:
            vr = r["vref"]
            cand = best_per_vref.get(vr)
            if not cand:
                continue
            # Strictly monotonic gate: composite improves, defects don't increase, BT semantic doesn't regress
            if (
                cand["composite_qa"] > r["composite_qa"] + 0.05
                and len(cand["defects"]) <= len(r["defects"])
                and cand["scores"]["bt_cos"] >= r["scores"]["bt_cos"] - 0.03
            ):
                repaired_map[vr] = (_get_target(cand, iso), cand["bt_en"])
                accepted += 1
                delta_comp.append(cand["composite_qa"] - r["composite_qa"])
                if r["badge"] == "RED" and cand["badge"] != "RED":
                    red_fixed += 1

        print(
            f"\n  [REPAIR RESULT] Monotonically improved {accepted:,} / {len(targets):,} flagged verses "
            f"({100.0*accepted/max(len(targets),1):.1f}%) | RED resolved -> GREEN/AMBER: {red_fixed:,} | "
            f"mean composite lift: +{statistics.mean(delta_comp) if delta_comp else 0.0:.3f}",
            flush=True,
        )
    else:
        repaired_map = {}

    # Write updated whole_bible_v2_bt.jsonl
    v2_bt_path = run_dir / "whole_bible_v2_bt.jsonl"
    with v2_bt_path.open("w", encoding="utf-8") as f:
        for r in qa_rows:
            vr = r["vref"]
            if vr in repaired_map:
                tgt_txt, bt_txt = repaired_map[vr]
                prov = "ai_repaired_v2"
            else:
                tgt_txt, bt_txt = _get_target(r, iso), r["bt_en"]
                prov = r["provenance"]
            f.write(json.dumps({
                "vref": vr,
                "book": r["book"],
                "source_en": r["source_en"],
                "source_sister": r.get("source_sister") or r.get("source_swh") or "",
                "target": tgt_txt,
                iso: tgt_txt,
                "bt_en": bt_txt,
                "provenance": prov,
            }, ensure_ascii=False) + "\n")

    repair_elapsed_s = time.time() - t_repair_start
    record_stage_duration(iso, "repair_v2", repair_elapsed_s, gpu_seconds=repair_elapsed_s, run_dir=run_dir)

    # Re-run final clean 7-Layer Audit on v2!
    run_audit_bible(iso, run_dir, "whole_bible_v2_bt.jsonl", "qa_audit_v2", sync_hub=getattr(args, "sync_hub", False))

    # Export all final deliverables (41,899-line text, 66 USFM 3.0 books, Aquilla Heatmap, DMM DBS Kit)!
    export_deliverables(iso, run_dir, run_dir / "qa_audit_v2.jsonl")


if __name__ == "__main__":
    main()
