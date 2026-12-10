#!/usr/bin/env python3
"""
Zero-LoRA MTOB Bootstrap Starter Bible Drafter (for < 500 parallel-pair languages).

Example: Gojri (`gju`) has 42 train / 4 dev / 9 test zero-leakage parallel pairs,
plus 36 mined lexicon entries and Hindi (`hin-hin2017`) / English (`eng-engULB`) pivots.
Using `qwen3_4b_q4_k_m.gguf` via `llama-server` on the best available GPU:
- Fits AQU-2727 retriever & StatisticalSubwordIBM1 strictly on `splits/train.jsonl`
  (Guardrail #2: zero leakage from `dev.jsonl` or `test.jsonl`)
- Augments IBM1 glossary hints with `data/languages/<iso>/lexicon.tsv` if present
- Drafts priority starter passages (`LUK 15:1..10`, `MRK 1-2`, `GEN 1`, `JHN 1`, etc.)
  up to `--max-verses` (default 100) as an Open AI First-Draft Starter Kit (CC0 1.0)
- Checkpoints every 25 verses to `runs/<iso>_pilot/mtob_draft_ckpt.jsonl`,
  assembles `runs/<iso>_pilot/whole_bible_v1.jsonl`, appends ledger events to
  `data/languages/<iso>/harvest_ledger.jsonl`, and streams live progress + sample
  verses to `https://ai.frontierrnd.com`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from pilot_translate_and_bt import LlamaServerContext, load_canonical_pivots
from rosetta_hub_client import (
    get_timing_totals,
    heartbeat_agent,
    log_trace,
    push_language_progress,
    record_stage_duration,
    resolve_lang_meta,
)
from rosetta_playbook import (
    compute_seed_pack_hash,
    load_or_init_playbook,
    resolve_model_gguf,
    stage_matches_hash,
    write_run_manifest_stage,
)
from rosetta_prompt_engine import (
    AQU2727Retriever,
    Char4GramNonCloningGuard,
    ResearchGlossaryIndex,
    StatisticalSubwordIBM1,
    build_forward_prompt,
    load_compact_grammar_notes,
    norm_nfc,
)

BATCH_SIZE = 25


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _priority_vrefs(canon_vrefs: list[str], human_by_vref: dict[str, str], max_verses: int) -> list[str]:
    """Order priority starter passages (Luke 15, Mark 1-2, Gen 1, John 1, then canon)."""
    canon_set = set(canon_vrefs)
    ordered: list[str] = []
    seen: set[str] = set()

    def add_if_needed(vr: str) -> None:
        if vr in canon_set and vr not in human_by_vref and vr not in seen:
            seen.add(vr)
            ordered.append(vr)

    for v in range(1, 33):
        add_if_needed(f"LUK 15:{v}")
    for c, vmax in ((1, 45), (2, 28)):
        for v in range(1, vmax + 1):
            add_if_needed(f"MRK {c}:{v}")
    for v in range(1, 32):
        add_if_needed(f"GEN 1:{v}")
    for v in range(1, 52):
        add_if_needed(f"JHN 1:{v}")
    for vr in canon_vrefs:
        if len(ordered) >= max_verses:
            break
        add_if_needed(vr)
    return ordered[:max_verses]


def _lexicon_hints_for_verse(
    en_text: str,
    lex_rows: list[tuple[str, str, int, float]],
    limit: int = 5,
) -> list[tuple[str, str]]:
    """Extract matching dictionary (source_en, target) pairs from lexicon.tsv."""
    if not lex_rows:
        return []
    words = {w.strip(".,;:!?\"'()").lower() for w in en_text.split() if len(w.strip(".,;:!?\"'()")) >= 3}
    hints: list[tuple[str, str]] = []
    for src_en, tgt, _cnt, _pmi in lex_rows:
        gloss = src_en.strip().lower()
        head = tgt.strip()
        if not gloss or not head:
            continue
        gloss_tokens = {g.strip(".,;:!?\"'()/").lower() for g in gloss.replace("/", " ").split()}
        if words & gloss_tokens:
            hints.append((src_en.strip(), head))
            if len(hints) >= limit:
                break
    return hints


def _append_ledger_event(ledger_path: Path, step: str, status: str, message: str) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "at": utc_now(),
        "step": step,
        "status": status,
        "message": message,
        "agent": "hermes-rosetta-factory",
    }
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_starter_output(
    out_path: Path,
    iso: str,
    target_vrefs: list[str],
    human_by_vref: dict[str, str],
    done_map: dict[str, str],
    eng_map: dict[str, str],
    sister_map: dict[str, str],
) -> None:
    """Write human spine + MTOB drafted starter verses in deterministic canonical + starter order."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    rows: list[dict[str, Any]] = []

    for vr, tgt in human_by_vref.items():
        written.add(vr)
        rows.append({
            "vref": vr,
            "book": vr.split()[0],
            "source_en": eng_map.get(vr, ""),
            "source_sister": sister_map.get(vr, ""),
            "target": tgt,
            iso: tgt,
            "provenance": "human_open_ebible_or_seed",
        })

    for vr in target_vrefs:
        if vr in written or vr not in done_map:
            continue
        written.add(vr)
        txt = done_map[vr]
        rows.append({
            "vref": vr,
            "book": vr.split()[0],
            "source_en": eng_map.get(vr, ""),
            "source_sister": sister_map.get(vr, ""),
            "target": txt,
            iso: txt,
            "provenance": "ai_mtob_starter_v1",
            "license": "CC0 1.0",
            "framing": "Open AI First-Draft Starter Kit",
        })

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_mtob_starter(
    iso: str,
    *,
    max_verses: int = 100,
    port: int = 18082,
    parallel: int = 6,
    gpu: str = "0",
    sync_hub: bool = False,
    run_dir: Path | None = None,
    base_model: str | None = None,
    reset_if_stale: bool = True,
) -> Path:
    iso = iso.strip().lower()
    lang_dir = ROOT / "data" / "languages" / iso
    run_dir = run_dir or (ROOT / "runs" / f"{iso}_pilot")
    run_dir.mkdir(parents=True, exist_ok=True)

    pb = load_or_init_playbook(iso, save=True)
    model_spec = base_model or (pb.get("models") or {}).get("draft_gguf") or "qwen3-4b"
    base_gguf = resolve_model_gguf(model_spec)
    pack_info = compute_seed_pack_hash(iso, base_model=model_spec)
    seed_hash = pack_info["seed_pack_hash"]

    lang_meta = resolve_lang_meta(iso)
    train_path = lang_dir / "splits" / "train.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(f"Zero-leakage train split missing: {train_path}")

    train_rows = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not train_rows:
        raise RuntimeError(f"No training pairs in {train_path} for MTOB starter.")

    # Guardrail #2: retriever & IBM1 fit strictly on splits/train.jsonl (never dev/test)
    fwd_ret = AQU2727Retriever(train_rows, key_field="source_en")
    ibm1 = StatisticalSubwordIBM1(n_iter=4).fit(
        [r["source_en"] for r in train_rows],
        [r["target"] for r in train_rows],
    )
    lex_path = lang_dir / "lexicon.tsv"
    ref_glossary_path = lang_dir / "reference_only" / "research_glossary.tsv"
    glossary_idx = ResearchGlossaryIndex(lex_path, ref_glossary_path)
    cloning_guard = Char4GramNonCloningGuard(lang_dir / "reference_only" / "cloning_guard_sentences.txt", threshold=0.35)
    dossier_notes = load_compact_grammar_notes(lang_dir, max_chars=950)
    from rosetta_prompt_engine import load_shunt_context

    shunt_ctx = load_shunt_context(run_dir)
    grammar_notes = (
        f"Regime: MTOB low-resource bootstrap ({len(train_rows)} parallel pairs, {glossary_idx.total_entries:,} glossary entries). "
        "Keep biblical proper nouns consistent and preserve literal faithfulness.\n" + dossier_notes
    ).strip()

    scripture_path = lang_dir / "seed_scripture.jsonl"
    human_by_vref: dict[str, str] = {}
    if scripture_path.exists():
        for ln in scripture_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                vr = str(rec.get("vref") or "").strip()
                tgt = str(rec.get("target") or "").strip()
                if vr and tgt:
                    human_by_vref[vr] = norm_nfc(tgt)

    canon_vrefs, eng_map, sister_map = load_canonical_pivots(lang_meta["sister_pivot"])
    target_vrefs = _priority_vrefs(canon_vrefs, human_by_vref, max_verses=max_verses)

    ckpt_path = run_dir / "mtob_draft_ckpt.jsonl"
    if reset_if_stale and ckpt_path.exists() and not stage_matches_hash(run_dir, "mtob_draft", seed_hash):
        archive_path = run_dir / f"mtob_draft_ckpt_prev_{seed_hash}.jsonl"
        if not archive_path.exists():
            ckpt_path.rename(archive_path)
            print(
                f"[mtob-stale] {iso}: seed_pack_hash changed ({seed_hash}); archived stale checkpoint -> {archive_path.name}",
                flush=True,
            )
        else:
            ckpt_path.unlink()
    done_map: dict[str, str] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                vr = str(r.get("vref") or "").strip()
                txt = norm_nfc(str(r.get("target") or r.get(iso) or ""))
                if vr and txt:
                    done_map[vr] = txt

    todo = [vr for vr in target_vrefs if vr not in done_map]
    print(
        f"\n=== MTOB Starter Bootstrap for {lang_meta['name']} ({iso}) | "
        f"train={len(train_rows)}, human_spine={len(human_by_vref)}, "
        f"done={len(done_map)}, todo={len(todo)}/{len(target_vrefs)} ===",
        flush=True,
    )

    ledger_path = lang_dir / "harvest_ledger.jsonl"
    wb_path = run_dir / "whole_bible_v1.jsonl"

    if sync_hub:
        heartbeat_agent(
            current_iso3=iso,
            current_task=f"MTOB drafting {lang_meta['name']} ({len(done_map)}/{len(target_vrefs)}v)",
            status="active",
        )
        push_language_progress(
            iso,
            stage="mtob_starter_drafting",
            status="active",
            progress_pct=40.0,
            verses_human_spine=len(human_by_vref),
            verses_ai_drafted=len(done_map),
            summary=(
                f"MTOB zero-LoRA starter active for {lang_meta['name']} ({iso}): "
                f"{len(human_by_vref)} human spine + {len(done_map)}/{len(target_vrefs)} AI starter verses drafted."
            ),
        )

    t0 = time.time()
    max_observed_jaccard = 0.0
    if todo:
        _append_ledger_event(
            ledger_path,
            "mtob_draft",
            "running",
            (
                f"Starting MTOB zero-LoRA drafting on {lang_meta['name']} ({iso}) via Qwen3-4B "
                f"({len(todo)} starter verses, glossary={glossary_idx.total_entries:,}, guard_docs={len(cloning_guard.doc_ngrams):,})."
            ),
        )
        with LlamaServerContext(None, port=port, parallel=parallel, gpu=gpu, base_gguf=base_gguf) as srv:
            with ckpt_path.open("a", encoding="utf-8") as ckpt_f:
                for start in range(0, len(todo), BATCH_SIZE):
                    chunk = todo[start : start + BATCH_SIZE]
                    prompts: list[tuple[str, str, float]] = []
                    prompt_meta: dict[str, tuple[str, str, Any, Any]] = {}
                    for vr in chunk:
                        en = eng_map[vr]
                        sis = sister_map.get(vr, "")
                        ex = fwd_ret.retrieve(en, k=5)
                        gloss = list(ibm1.glossary_hints(en, max_terms=6))
                        seen_src = {g[0].lower() for g in gloss}
                        bk = vr.split(" ", 1)[0].strip() if vr else ""
                        shunt_gloss, shunt_note = shunt_ctx.verse_guidance(
                            vr, book=bk, source_en=en
                        )
                        for src_h, tgt_h in shunt_gloss:
                            if src_h.lower() not in seen_src:
                                gloss.insert(0, (src_h, tgt_h))
                                seen_src.add(src_h.lower())
                        for src_h, tgt_h in glossary_idx.lookup(en, limit=6):
                            if src_h.lower() not in seen_src:
                                gloss.append((src_h, tgt_h))
                                seen_src.add(src_h.lower())
                        prompt = build_forward_prompt(
                            en,
                            sis,
                            ex,
                            gloss[:12],
                            target_name=lang_meta["name"],
                            target_iso=iso,
                            sister_name=lang_meta["sister_name"],
                            sister_tag=lang_meta["sister_tag"],
                            grammar_notes=grammar_notes,
                            repair_note=shunt_note,
                        )
                        prompts.append((vr, prompt, 0.0))
                        prompt_meta[vr] = (en, sis, ex, gloss[:12])

                    batch_results: dict[str, str] = {}
                    with ThreadPoolExecutor(max_workers=parallel) as pool:
                        futs = {
                            pool.submit(
                                srv.complete,
                                p,
                                stop=["</translation>", "\n"],
                                max_tokens=190,
                                temperature=temp,
                            ): vr
                            for vr, p, temp in prompts
                        }
                        for f in as_completed(futs):
                            vr = futs[f]
                            txt = f.result().strip()
                            if txt:
                                ok_clean, j_score = cloning_guard.check(txt)
                                if not ok_clean:
                                    en, sis, ex, g_list = prompt_meta[vr]
                                    re_prompt = build_forward_prompt(
                                        en,
                                        sis,
                                        ex,
                                        g_list,
                                        target_name=lang_meta["name"],
                                        target_iso=iso,
                                        sister_name=lang_meta["sister_name"],
                                        sister_tag=lang_meta["sister_tag"],
                                        grammar_notes=grammar_notes,
                                        repair_note="Translate the verse naturally in fresh words matching the Scripture meaning.",
                                    )
                                    txt = srv.complete(re_prompt, stop=["</translation>", "\n"], max_tokens=190, temperature=0.2).strip() or txt
                                    _, j_score = cloning_guard.check(txt)
                                max_observed_jaccard = max(max_observed_jaccard, j_score)
                                done_map[vr] = txt
                                batch_results[vr] = txt
                                ckpt_f.write(
                                    json.dumps(
                                        {
                                            "vref": vr,
                                            "target": txt,
                                            iso: txt,
                                            "source_en": eng_map.get(vr, ""),
                                            "provenance": "ai_mtob_starter_v1",
                                            "char4_jaccard": j_score,
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                    ckpt_f.flush()
                    _write_starter_output(wb_path, iso, target_vrefs, human_by_vref, done_map, eng_map, sister_map)

                    completed = start + len(chunk)
                    elapsed_s = max(time.time() - t0, 0.1)
                    rate = completed / elapsed_s
                    print(
                        f"  [mtob-{iso}] {len(done_map)}/{len(target_vrefs)} drafted "
                        f"({rate:.2f} v/s, last={chunk[-1]})",
                        flush=True,
                    )
                    _append_ledger_event(
                        ledger_path,
                        "mtob_draft",
                        "running",
                        f"Drafted MTOB batch {len(done_map)}/{len(target_vrefs)} ({chunk[0]}..{chunk[-1]})",
                    )

                    if sync_hub:
                        pct = 40.0 + 15.0 * (len(done_map) / max(len(target_vrefs), 1))
                        base_wall_h, base_gpu_h = get_timing_totals(iso, run_dir)
                        cur_h = (time.time() - t0) / 3600.0
                        heartbeat_agent(
                            current_iso3=iso,
                            current_task=f"MTOB drafting {lang_meta['name']} ({len(done_map)}/{len(target_vrefs)}v)",
                            status="active",
                        )
                        push_language_progress(
                            iso,
                            stage="mtob_starter_drafting",
                            status="active",
                            progress_pct=round(min(54.5, pct), 1),
                            verses_human_spine=len(human_by_vref),
                            verses_ai_drafted=len(done_map),
                            elapsed_wall_hours=round(base_wall_h + cur_h, 2),
                            elapsed_gpu_hours=round(base_gpu_h + cur_h, 2),
                            verses_per_hour=round(rate * 3600.0, 1),
                            summary=(
                                f"Open AI First-Draft Starter Kit (CC0 1.0) drafting {lang_meta['name']} ({iso}): "
                                f"{len(done_map)}/{len(target_vrefs)} verses complete (last={chunk[-1]})."
                            ),
                        )
                        samples = [
                            {
                                "vref": svr,
                                "en": eng_map.get(svr, ""),
                                "target": done_map.get(svr, ""),
                                "badge": "MTOB Starter",
                            }
                            for svr in chunk[:3]
                            if svr in done_map
                        ]
                        log_trace(
                            stage="draft",
                            action="mtob_starter_batch",
                            iso3=iso,
                            status="running",
                            verses_delta=len(batch_results),
                            summary=f"MTOB starter batch for {lang_meta['name']} ({iso}): {len(done_map)}/{len(target_vrefs)} verses",
                            payload={
                                "regime": "MTOB_BOOTSTRAP",
                                "license": "CC0 1.0",
                                "sample_verses": samples,
                            },
                        )
    else:
        _write_starter_output(wb_path, iso, target_vrefs, human_by_vref, done_map, eng_map, sister_map)

    total_s = time.time() - t0
    total_ms = int(total_s * 1000)
    wall_h, gpu_h = record_stage_duration(iso, "mtob_draft", total_s, gpu_seconds=total_s, run_dir=run_dir)
    _append_ledger_event(
        ledger_path,
        "mtob_draft",
        "ok",
        f"MTOB Starter Kit ready for {lang_meta['name']} ({iso}): {len(done_map)} AI verses + {len(human_by_vref)} human spine -> {wb_path.name}",
    )

    if sync_hub:
        final_samples = [
            {
                "vref": vr,
                "en": eng_map.get(vr, ""),
                "target": done_map.get(vr, ""),
                "badge": "MTOB Starter (CC0 1.0)",
            }
            for vr in target_vrefs[:3]
            if vr in done_map
        ]
        push_language_progress(
            iso,
            stage="mtob_starter_ready",
            status="active",
            progress_pct=55.0,
            verses_human_spine=len(human_by_vref),
            verses_ai_drafted=len(done_map),
            elapsed_wall_hours=wall_h,
            elapsed_gpu_hours=gpu_h,
            summary=(
                f"Open AI First-Draft Starter Kit (CC0 1.0) ready for {lang_meta['name']} ({iso}): "
                f"{len(human_by_vref)} human spine + {len(done_map)} MTOB AI verses drafted."
            ),
        )
        log_trace(
            stage="draft",
            action="mtob_starter_complete",
            iso3=iso,
            status="ok",
            duration_ms=total_ms,
            verses_delta=len(todo),
            summary=f"MTOB starter kit ready for {lang_meta['name']} ({iso}): {len(done_map)} AI verses drafted",
            payload={
                "regime": "MTOB_BOOTSTRAP",
                "output_file": str(wb_path.relative_to(ROOT)),
                "research_glossary_entries": glossary_idx.total_entries,
                "max_non_cloning_jaccard": max_observed_jaccard,
                "sample_verses": final_samples,
            },
        )
    write_run_manifest_stage(
        run_dir,
        "mtob_draft",
        seed_hash,
        {
            "base_model": model_spec,
            "base_gguf": base_gguf.name,
            "ai_verses": len(done_map),
            "human_spine": len(human_by_vref),
            "train_pairs": len(train_rows),
        },
    )
    return wb_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-LoRA MTOB bootstrap starter Bible drafter")
    ap.add_argument("--iso", default="gju")
    ap.add_argument("--max-verses", type=int, default=100)
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--base-model", default=None, help="Optional GGUF model alias or path (default: playbook.json)")
    ap.add_argument("--no-reset-if-stale", action="store_true", help="Do not archive checkpoint when seed_pack_hash changes")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--sync-hub", action="store_true")
    ap.add_argument(
        "--skip-shunt-audit",
        action="store_true",
        help="Skip running rosetta_shunt_controller.py --mode audit-shunt after drafting",
    )
    args = ap.parse_args()

    wb_path = run_mtob_starter(
        args.iso,
        max_verses=args.max_verses,
        port=args.port,
        parallel=args.parallel,
        gpu=args.gpu,
        sync_hub=args.sync_hub,
        run_dir=args.run_dir,
        base_model=args.base_model,
        reset_if_stale=not args.no_reset_if_stale,
    )
    if not args.skip_shunt_audit:
        import subprocess
        import sys

        shunt_cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "rosetta_shunt_controller.py"),
            "--iso",
            args.iso.strip().lower(),
            "--mode",
            "audit-shunt",
            "--draft-path",
            str(wb_path),
        ]
        if args.run_dir is not None:
            shunt_cmd.extend(["--run-dir", str(args.run_dir)])
        if args.sync_hub:
            shunt_cmd.append("--sync-hub")
        try:
            subprocess.run(shunt_cmd, check=True)
        except Exception as exc:
            print(f"[shunt-audit-warn] {args.iso}: non-fatal shunt audit error ({exc})", flush=True)


if __name__ == "__main__":
    main()
