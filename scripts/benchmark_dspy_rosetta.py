#!/usr/bin/env python3
"""Benchmark Runner for Project Rosetta DSPy Grammar Induction & Local Translation.

Supports two evaluation tracks (zero benchmark leakage across both):
  - Track A (`rosetta`): Local Rosetta zero-leakage splits (`gju`, `mgh`, etc.)
  - Track B (`ebible-panel`): Frozen 24-unit / 8-language `ebible-benchmark-factory` panel
    with identical `example_indices` held constant across all 4 experimental arms.

All 4 arms share identical retrieval/exemplars & glossary hints per verse:
  1. `baseline`: existing `rosetta_prompt_engine.build_forward_prompt`
  2. `dspy_rules`: `TranslateWithRulesModule` with induced `RuleRetriever`
  3. `dspy_decomposed`: `Plan -> Draft -> Conditional Deterministic Repair`
  4. `dspy_compiled`: DSPy-compiled translator (`GEPA` / `MIPROv2` / `BootstrapFewShot`)
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import dspy

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_dspy_engine import (
    BaselineAdapter,
    DecomposedTranslatorModule,
    GrammarProfile,
    RuleRetriever,
    TranslateWithRulesModule,
    assert_zero_leakage,
    build_dspy_examples,
    clean_translation_output,
    compile_dspy_translator,
    configure_local_lm,
    corpus_chrf_pp,
    format_exemplars_block,
    format_glossary_block,
    induce_or_load_grammar,
    make_rosetta_metric,
    sentence_chrf_pp,
)
from rosetta_prompt_engine import (
    AQU2727Retriever,
    Char4GramNonCloningGuard,
    ResearchGlossaryIndex,
    StatisticalSubwordIBM1,
    load_compact_grammar_notes,
    load_lexicon_tsv,
    norm_nfc,
    tokenize,
)

EBIBLE_TARGET_FILES = {
    "aii": "aii-aii.txt",
    "lif": "lif-lifNT2.txt",
    "gaq": "gaq-gaq.txt",
    "usa": "usa-usa.txt",
    "mpj": "mpj-mpj.txt",
    "kgk": "kgk-kgkNT.txt",
    "tzo": "tzo-tzoZNT.txt",
    "wbi": "wbi-wbi.txt",
}

FROZEN_COMPARATORS = [
    ("Raw Fable (10-ex, frontier)", 38.10, "2/24"),
    ("Raw Luna (10-ex, frontier)", 35.75, "0/24"),
    ("Raw Sonnet (10-ex, frontier)", 29.55, "3/24"),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def paired_bootstrap_ci(
    a_scores: Sequence[float],
    b_scores: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean_diff, ci_low, ci_high) for paired difference (a - b)."""
    if not a_scores or len(a_scores) != len(b_scores):
        return (0.0, 0.0, 0.0)
    diffs = [float(a) - float(b) for a, b in zip(a_scores, b_scores)]
    n = len(diffs)
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    lo = boots[int(0.025 * (n_boot - 1))]
    hi = boots[int(0.975 * (n_boot - 1))]
    return (round(mean_diff, 2), round(lo, 2), round(hi, 2))


def stratified_sample_rows(rows: Sequence[dict[str, Any]], max_n: int, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically sample up to max_n rows spread across books/chapters."""
    if max_n <= 0 or len(rows) <= max_n:
        return list(rows)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        vr = str(r.get("vref") or r.get("verse_reference") or "")
        bucket = vr.split(":")[0] if ":" in vr else (vr.split()[0] if vr else "misc")
        by_bucket[bucket].append(r)
    rng = random.Random(seed)
    buckets = sorted(by_bucket.keys())
    for b in buckets:
        rng.shuffle(by_bucket[b])
    picked: list[dict[str, Any]] = []
    while len(picked) < max_n:
        progressed = False
        for b in buckets:
            if by_bucket[b]:
                picked.append(by_bucket[b].pop(0))
                progressed = True
                if len(picked) >= max_n:
                    break
        if not progressed:
            break
    return picked


def glossary_hints_for_verse(
    source_en: str,
    *,
    ibm1: StatisticalSubwordIBM1 | None,
    lex_rows: Sequence[tuple[str, str, int, float]] = (),
    research_glossary: ResearchGlossaryIndex | None = None,
    max_terms: int = 8,
) -> list[tuple[str, str]]:
    hints: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(s: str, t: str) -> None:
        s_c = norm_nfc(s)
        t_c = norm_nfc(t)
        if not s_c or not t_c or s_c.lower() in seen:
            return
        seen.add(s_c.lower())
        hints.append((s_c, t_c))

    if ibm1 is not None and ibm1.n_docs > 0:
        for s, t in ibm1.glossary_hints(source_en, max_terms=max_terms):
            _add(s, t)
    en_toks = set(tokenize(source_en))
    for s, t, _cnt, _pmi in lex_rows:
        if len(hints) >= max_terms:
            break
        if s.lower() in en_toks:
            _add(s, t)
    if research_glossary is not None and len(hints) < max_terms:
        for s, t in research_glossary.lookup(source_en, limit=max_terms - len(hints)):
            _add(s, t)
    return hints[:max_terms]


def evaluate_language_arms(
    *,
    iso: str,
    language_name: str,
    target_script: str,
    sister_name: str,
    sister_tag: str,
    train_rows: Sequence[dict[str, Any]],
    dev_rows: Sequence[dict[str, Any]],
    test_rows: Sequence[dict[str, Any]],
    exemplars_by_unit: dict[str, list[dict[str, Any]]],
    glossary_by_unit: dict[str, list[tuple[str, str]]],
    arms: Sequence[str],
    optimizer: str,
    gepa_budget: int,
    ibm1: StatisticalSubwordIBM1 | None,
    cloning_guard: Char4GramNonCloningGuard | None,
    existing_notes: str,
    cache_dir: Path,
    reflection_lm: dspy.LM | None = None,
    refresh_cache: bool = False,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run requested arms on one language with frozen exemplars and strict zero leakage."""
    assert_zero_leakage(train_rows, dev_rows, test_rows)

    need_rules = any(a in arms for a in ("dspy_rules", "dspy_decomposed", "dspy_compiled"))
    profile: GrammarProfile | None = None
    if need_rules:
        cache_path = cache_dir / f"grammar_{iso}.json"
        with dspy.context(lm=reflection_lm or dspy.settings.lm):
            profile = induce_or_load_grammar(
                cache_path,
                iso=iso,
                language_name=language_name,
                target_script=target_script,
                sister_language=sister_name or "none",
                train_rows=train_rows,
                existing_notes=existing_notes,
                refresh=refresh_cache,
            )
    rule_retriever = RuleRetriever(profile)

    # Build shared arm executors
    baseline_adapter = BaselineAdapter()
    rules_mod = TranslateWithRulesModule()
    decomposed_mod = DecomposedTranslatorModule(ibm1=ibm1, cloning_guard=cloning_guard)

    compiled_mod: dspy.Module | None = None
    compiler_used = "none"
    compile_seconds = 0.0
    if "dspy_compiled" in arms:
        train_ret = AQU2727Retriever(train_rows, key_field="source_en")

        def _train_ex_fn(r: dict[str, Any]) -> Sequence[dict[str, Any]]:
            vr = str(r.get("vref") or r.get("verse_reference") or "")
            return train_ret.retrieve(
                str(r.get("source_en") or ""),
                k=6,
                exclude_vref=vr or None,
            )

        def _train_gl_fn(r: dict[str, Any]) -> Sequence[tuple[str, str]]:
            return glossary_hints_for_verse(str(r.get("source_en") or ""), ibm1=ibm1, max_terms=8)

        tr_ex = build_dspy_examples(
            train_rows[:24],
            language_name=f"{language_name} ({iso})",
            target_script=target_script,
            exemplar_fn=_train_ex_fn,
            glossary_fn=_train_gl_fn,
            rule_retriever=rule_retriever,
            sister_tag=sister_tag,
            target_tag=iso.upper(),
        )
        va_ex = build_dspy_examples(
            dev_rows[:12],
            language_name=f"{language_name} ({iso})",
            target_script=target_script,
            exemplar_fn=_train_ex_fn,
            glossary_fn=_train_gl_fn,
            rule_retriever=rule_retriever,
            sister_tag=sister_tag,
            target_tag=iso.upper(),
        )
        metric_std = make_rosetta_metric(ibm1=ibm1, cloning_guard=cloning_guard, with_feedback=False)
        metric_gepa = make_rosetta_metric(ibm1=ibm1, cloning_guard=cloning_guard, with_feedback=True)
        t_c0 = time.time()
        compiled_mod, compiler_used = compile_dspy_translator(
            TranslateWithRulesModule(),
            trainset=tr_ex,
            valset=va_ex,
            metric=metric_std,
            gepa_metric=metric_gepa,
            optimizer=optimizer,
            reflection_lm=reflection_lm,
            save_path=cache_dir / f"compiled_{iso}.json",
            gepa_budget=gepa_budget,
        )
        compile_seconds = round(time.time() - t_c0, 2)

    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    compact_notes = existing_notes[:1100] if existing_notes else None

    for idx, row in enumerate(test_rows):
        unit_id = str(row.get("unit_id") or f"{iso}:{row.get('vref') or idx}")
        vref = str(row.get("vref") or row.get("verse_reference") or "")
        src_en = norm_nfc(str(row.get("source_en") or row.get("source_text") or ""))
        ref_tgt = norm_nfc(str(row.get("target") or row.get("reference_text") or ""))
        sis_txt = norm_nfc(str(row.get("source_sister") or ""))

        exemplars = exemplars_by_unit[unit_id]
        glossary = glossary_by_unit[unit_id]
        ex_str = format_exemplars_block(exemplars, sister_tag=sister_tag, target_tag=iso.upper())
        gl_str = format_glossary_block(glossary)
        rules_str = rule_retriever.format_rules(src_en, k=4) if need_rules else ""

        arm_order = list(arms)
        rng.shuffle(arm_order)

        for arm in arm_order:
            t0 = time.time()
            raw_out = ""
            pred_txt = ""
            err_msg = ""
            extra: dict[str, Any] = {}
            try:
                if arm == "baseline":
                    raw_out, pred_txt = baseline_adapter(
                        source_en=src_en,
                        sister_text=sis_txt,
                        exemplars=exemplars,
                        glossary=glossary,
                        target_name=language_name,
                        target_iso=iso,
                        sister_name=sister_name,
                        sister_tag=sister_tag,
                        grammar_notes=compact_notes,
                    )
                elif arm == "dspy_rules":
                    out = rules_mod(
                        language_name=f"{language_name} ({iso})",
                        target_script=target_script,
                        source_en=src_en,
                        sister_pivot=sis_txt or "none",
                        exemplars=ex_str,
                        glossary=gl_str,
                        grammar_rules=rules_str,
                    )
                    pred_txt = clean_translation_output(getattr(out, "translation", ""))
                    raw_out = str(getattr(out, "raw_translation", pred_txt))
                elif arm == "dspy_decomposed":
                    out = decomposed_mod(
                        language_name=f"{language_name} ({iso})",
                        target_script=target_script,
                        source_en=src_en,
                        sister_pivot=sis_txt or "none",
                        exemplars=ex_str,
                        glossary=gl_str,
                        grammar_rules=rules_str,
                    )
                    pred_txt = clean_translation_output(getattr(out, "translation", ""))
                    raw_out = pred_txt
                    extra = {
                        "repair_triggered": bool(getattr(out, "repair_triggered", False)),
                        "repair_issues": list(getattr(out, "repair_issues", [])),
                    }
                elif arm == "dspy_compiled":
                    assert compiled_mod is not None
                    out = compiled_mod(
                        language_name=f"{language_name} ({iso})",
                        target_script=target_script,
                        source_en=src_en,
                        sister_pivot=sis_txt or "none",
                        exemplars=ex_str,
                        glossary=gl_str,
                        grammar_rules=rules_str,
                    )
                    pred_txt = clean_translation_output(getattr(out, "translation", ""))
                    raw_out = pred_txt
                else:
                    raise ValueError(f"Unknown arm: {arm}")
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                pred_txt = ""

            elapsed = round(time.time() - t0, 3)
            failed = bool(err_msg) or (not pred_txt.strip())

            if failed:
                chrf = 0.0
                clone_ok, clone_j = True, 0.0
                ibm1_sc = {"stat_src_recall": 0.0, "stat_tgt_precision": 0.0}
            else:
                chrf = round(sentence_chrf_pp(pred_txt, ref_tgt), 4)
                if cloning_guard is not None:
                    clone_ok, clone_j = cloning_guard.check(pred_txt)
                else:
                    clone_ok, clone_j = True, 0.0
                if ibm1 is not None and ibm1.n_docs > 0:
                    ibm1_sc = ibm1.score_pair(src_en, pred_txt)
                else:
                    ibm1_sc = {"stat_src_recall": 0.0, "stat_tgt_precision": 0.0}

            records.append({
                "iso": iso,
                "language_name": language_name,
                "target_script": target_script,
                "unit_id": unit_id,
                "vref": vref,
                "arm": arm,
                "source_en": src_en,
                "reference_text": ref_tgt,
                "translated_text": pred_txt,
                "raw_output": raw_out[:500],
                "failed": failed,
                "error": err_msg,
                "latency_s": elapsed,
                "chrf_pp": chrf,
                "ibm1_recall": ibm1_sc["stat_src_recall"],
                "ibm1_precision": ibm1_sc["stat_tgt_precision"],
                "non_cloning_ok": clone_ok,
                "non_cloning_jaccard": clone_j,
                "n_exemplars": len(exemplars),
                "n_rules_induced": len(profile.rules) if profile else 0,
                **extra,
            })

    meta = {
        "iso": iso,
        "language_name": language_name,
        "target_script": target_script,
        "n_train": len(train_rows),
        "n_dev": len(dev_rows),
        "n_test": len(test_rows),
        "n_rules_induced": len(profile.rules) if profile else 0,
        "compiler_used": compiler_used,
        "compile_seconds": compile_seconds,
    }
    return records, meta


# ---------------------------------------------------------------------------
# Track A: Local Rosetta Splits (`gju`, `mgh`, etc.)
# ---------------------------------------------------------------------------

def _load_sister_maps(manifest: dict[str, Any]) -> tuple[str, str, dict[str, str]]:
    pivots = list((manifest.get("sister_pivots_loaded") or {}).keys())
    sister_id = next((p for p in pivots if p != "eng-engULB"), "")
    sister_name = (
        "Hindi" if sister_id.startswith("hin")
        else ("Indonesian" if sister_id.startswith("ind")
        else ("Swahili" if sister_id.startswith("swh") else sister_id))
    )
    sister_tag = sister_id.split("-")[0].upper() if sister_id else "SIS"
    return sister_name, sister_tag, {}


def run_rosetta_suite(
    *,
    isos: Sequence[str],
    max_test_per_lang: int,
    arms: Sequence[str],
    optimizer: str,
    gepa_budget: int,
    out_dir: Path,
    reflection_lm: dspy.LM | None,
    refresh_cache: bool,
    seed: int,
) -> dict[str, Any]:
    all_records: list[dict[str, Any]] = []
    lang_metas: dict[str, Any] = {}
    cache_dir = out_dir / "cache_rosetta"

    for iso in isos:
        lang_dir = ROOT / "data" / "languages" / iso
        splits_dir = lang_dir / "splits"
        train_rows = load_jsonl(splits_dir / "train.jsonl")
        dev_rows = load_jsonl(splits_dir / "dev.jsonl")
        test_rows_full = load_jsonl(splits_dir / "test.jsonl")
        assert_zero_leakage(train_rows, dev_rows, test_rows_full)
        test_rows = stratified_sample_rows(test_rows_full, max_test_per_lang, seed=seed)

        manifest = json.loads((lang_dir / "seed_manifest.json").read_text(encoding="utf-8")) if (lang_dir / "seed_manifest.json").exists() else {}
        lang_name = str(manifest.get("name") or iso.upper())
        target_script = "Nastaliq/Devanagari/Roman" if iso == "gju" else "Latin"
        sister_name, sister_tag, _ = _load_sister_maps(manifest)

        # Fit retrievers strictly on train_rows
        ret = AQU2727Retriever(train_rows, key_field="source_en")
        ibm1 = StatisticalSubwordIBM1(n_iter=4).fit(
            [r.get("source_en", "") for r in train_rows],
            [r.get("target", "") for r in train_rows],
        )
        lex_rows = load_lexicon_tsv(lang_dir / "lexicon.tsv")
        res_gloss_path = lang_dir / "reference_only" / "research_glossary.tsv"
        res_gloss = ResearchGlossaryIndex(
            open_lex_path=lang_dir / "lexicon.tsv",
            research_glossary_path=res_gloss_path if res_gloss_path.exists() else None,
        )
        guard_path = lang_dir / "reference_only" / "cloning_guard_sentences.txt"
        cloning_guard = Char4GramNonCloningGuard(guard_path=guard_path if guard_path.exists() else None, threshold=0.35)
        existing_notes = load_compact_grammar_notes(lang_dir, max_chars=1400)

        exemplars_by_unit: dict[str, list[dict[str, Any]]] = {}
        glossary_by_unit: dict[str, list[tuple[str, str]]] = {}
        for idx, r in enumerate(test_rows):
            uid = f"{iso}:{idx}:{r.get('vref') or 'noref'}"
            r["unit_id"] = uid
            src_en = norm_nfc(r.get("source_en", ""))
            vr = str(r.get("vref") or "")
            ex_ch = vr.split(":")[0] if ":" in vr else None
            exemplars_by_unit[uid] = ret.retrieve(src_en, k=6, exclude_vref=vr or None, exclude_chapter=ex_ch)
            glossary_by_unit[uid] = glossary_hints_for_verse(
                src_en, ibm1=ibm1, lex_rows=lex_rows, research_glossary=res_gloss, max_terms=8
            )

        recs, meta = evaluate_language_arms(
            iso=iso,
            language_name=lang_name,
            target_script=target_script,
            sister_name=sister_name,
            sister_tag=sister_tag,
            train_rows=train_rows,
            dev_rows=dev_rows,
            test_rows=test_rows,
            exemplars_by_unit=exemplars_by_unit,
            glossary_by_unit=glossary_by_unit,
            arms=arms,
            optimizer=optimizer,
            gepa_budget=gepa_budget,
            ibm1=ibm1,
            cloning_guard=cloning_guard,
            existing_notes=existing_notes,
            cache_dir=cache_dir,
            reflection_lm=reflection_lm,
            refresh_cache=refresh_cache,
            seed=seed,
        )
        all_records.extend(recs)
        lang_metas[iso] = meta

    trials_path = out_dir / "trials_rosetta.jsonl"
    trials_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_records) + "\n", encoding="utf-8")
    summary = summarize_records(all_records, arms=arms, seed=seed)
    summary["languages"] = lang_metas
    report = render_rosetta_report(summary, arms=arms)
    (out_dir / "report_rosetta.md").write_text(report, encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Track B: Frozen 24-Unit / 8-Language eBible Benchmark Factory Panel
# ---------------------------------------------------------------------------

def _chapter_of_vref(vref: str) -> str:
    return vref.split(":")[0].strip().upper() if ":" in vref else vref.strip().upper()


def run_ebible_panel_suite(
    *,
    trials_file: Path,
    corpus_dir: Path,
    arms: Sequence[str],
    optimizer: str,
    gepa_budget: int,
    out_dir: Path,
    reflection_lm: dspy.LM | None,
    refresh_cache: bool,
    seed: int,
) -> dict[str, Any]:
    raw_trials = load_jsonl(trials_file)
    k10 = [r for r in raw_trials if (r.get("metadata") or {}).get("retrieved_example_count") == 10]
    if len(k10) != 24:
        raise RuntimeError(f"Expected 24 k=10 units in {trials_file}, found {len(k10)}")

    # Metric parity verification against stored Luna chrF++
    parity_diffs = [
        abs(sentence_chrf_pp(r["translated_text"], r["reference_text"]) - float(r["metrics"]["chrf"]))
        for r in k10
    ]
    max_parity_diff = round(max(parity_diffs), 4)
    if max_parity_diff > 0.05:
        raise RuntimeError(f"chrF++ metric parity check failed: max diff {max_parity_diff} > 0.05")

    eng_lines = (corpus_dir / "eng-engULB.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    vref_lines = (corpus_dir / "vref.txt").read_text(encoding="utf-8", errors="replace").splitlines()

    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in k10:
        by_lang[r["metadata"]["language_code"]].append(r)

    all_records: list[dict[str, Any]] = []
    lang_metas: dict[str, Any] = {}
    cache_dir = out_dir / "cache_ebible"

    for iso in sorted(by_lang.keys()):
        unit_rows = by_lang[iso]
        tgt_fname = EBIBLE_TARGET_FILES[iso]
        tgt_lines = (corpus_dir / tgt_fname).read_text(encoding="utf-8", errors="replace").splitlines()
        meta0 = unit_rows[0]["metadata"]
        lang_name = str(meta0["language_name"])
        target_script = str(meta0.get("target_script") or "Latin")

        held_indices = {int(r["metadata"]["target_index"]) for r in unit_rows}
        held_chapters = {_chapter_of_vref(str(r["metadata"]["verse_reference"])) for r in unit_rows}
        blocked_indices: set[int] = set()
        for hi in held_indices:
            for offset in range(-5, 6):
                blocked_indices.add(hi + offset)

        # Collect frozen exemplars referenced by the 3 test units (kept constant across all arms)
        exemplar_pool_indices: set[int] = set()
        for r in unit_rows:
            for ei in r["metadata"]["example_indices"]:
                exemplar_pool_indices.add(int(ei))

        def _make_row(idx: int) -> dict[str, Any] | None:
            if idx < 0 or idx >= min(len(eng_lines), len(tgt_lines), len(vref_lines)):
                return None
            en = norm_nfc(eng_lines[idx])
            tg = norm_nfc(tgt_lines[idx])
            vr = norm_nfc(vref_lines[idx])
            if not en or not tg or en == "<range>" or tg == "<range>":
                return None
            return {
                "target_index": idx,
                "vref": vr,
                "source_en": en,
                "target": tg,
            }

        # Build non-leaking train (80) + dev (20) pool: include the 10-ex context indices first, then stride corpus
        pool_rows: list[dict[str, Any]] = []
        seen_idx: set[int] = set()
        for ei in sorted(exemplar_pool_indices):
            if ei in blocked_indices:
                continue
            row = _make_row(ei)
            if row and _chapter_of_vref(row["vref"]) not in held_chapters:
                pool_rows.append(row)
                seen_idx.add(ei)

        n_total = min(len(eng_lines), len(tgt_lines), len(vref_lines))
        stride = max(1, n_total // 250)
        for idx in range(0, n_total, stride):
            if len(pool_rows) >= 100:
                break
            if idx in seen_idx or idx in blocked_indices:
                continue
            row = _make_row(idx)
            if row and _chapter_of_vref(row["vref"]) not in held_chapters:
                pool_rows.append(row)
                seen_idx.add(idx)

        train_rows = pool_rows[:80]
        dev_rows = pool_rows[80:100]

        test_rows: list[dict[str, Any]] = []
        exemplars_by_unit: dict[str, list[dict[str, Any]]] = {}
        glossary_by_unit: dict[str, list[tuple[str, str]]] = {}

        ibm1 = StatisticalSubwordIBM1(n_iter=4).fit(
            [r["source_en"] for r in train_rows],
            [r["target"] for r in train_rows],
        )

        for r in unit_rows:
            uid = str(r["unit_id"])
            t_idx = int(r["metadata"]["target_index"])
            vr = str(r["metadata"]["verse_reference"])
            test_rows.append({
                "unit_id": uid,
                "target_index": t_idx,
                "vref": vr,
                "source_en": norm_nfc(r["source_text"]),
                "target": norm_nfc(r["reference_text"]),
            })
            # EXACT 10 frozen exemplars from Luna/panel
            ex_list: list[dict[str, Any]] = []
            for ei in r["metadata"]["example_indices"]:
                er = _make_row(int(ei))
                if er is not None:
                    ex_list.append(er)
            exemplars_by_unit[uid] = ex_list
            glossary_by_unit[uid] = glossary_hints_for_verse(r["source_text"], ibm1=ibm1, max_terms=8)

        recs, meta = evaluate_language_arms(
            iso=iso,
            language_name=lang_name,
            target_script=target_script,
            sister_name="",
            sister_tag="SIS",
            train_rows=train_rows,
            dev_rows=dev_rows,
            test_rows=test_rows,
            exemplars_by_unit=exemplars_by_unit,
            glossary_by_unit=glossary_by_unit,
            arms=arms,
            optimizer=optimizer,
            gepa_budget=gepa_budget,
            ibm1=ibm1,
            cloning_guard=None,
            existing_notes="",
            cache_dir=cache_dir,
            reflection_lm=reflection_lm,
            refresh_cache=refresh_cache,
            seed=seed,
        )
        all_records.extend(recs)
        lang_metas[iso] = meta

    trials_path = out_dir / "trials_ebible_panel.jsonl"
    trials_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_records) + "\n", encoding="utf-8")

    summary = summarize_records(all_records, arms=arms, seed=seed)
    summary["metric_parity_max_diff"] = max_parity_diff
    summary["languages"] = lang_metas

    # Paired bootstrap against stored Raw Luna (same 24 units)
    luna_by_uid = {r["unit_id"]: float(r["metrics"]["chrf"]) for r in k10}
    vs_luna: dict[str, Any] = {}
    for arm in arms:
        arm_rows = sorted([r for r in all_records if r["arm"] == arm], key=lambda x: x["unit_id"])
        a_scores = [r["chrf_pp"] for r in arm_rows]
        b_scores = [luna_by_uid[r["unit_id"]] for r in arm_rows]
        vs_luna[arm] = paired_bootstrap_ci(a_scores, b_scores, seed=seed)
    summary["paired_vs_raw_luna"] = vs_luna

    report = render_ebible_panel_report(summary, arms=arms)
    (out_dir / "report_ebible_panel.md").write_text(report, encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Aggregation & Reporting
# ---------------------------------------------------------------------------

def summarize_records(
    records: Sequence[dict[str, Any]],
    *,
    arms: Sequence[str],
    seed: int = 42,
) -> dict[str, Any]:
    by_arm_lang: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    by_arm_unit: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_arm_lang[r["arm"]][r["iso"]].append(r)
        by_arm_unit[r["arm"]][r["unit_id"]] = r

    arm_stats: dict[str, Any] = {}
    for arm in arms:
        lang_means: dict[str, float] = {}
        lang_corps: dict[str, float] = {}
        all_rows: list[dict[str, Any]] = []
        for iso, rows in sorted(by_arm_lang[arm].items()):
            all_rows.extend(rows)
            lang_means[iso] = round(sum(x["chrf_pp"] for x in rows) / max(len(rows), 1), 2)
            hyps = [x["translated_text"] if not x["failed"] else "" for x in rows]
            refs = [x["reference_text"] for x in rows]
            lang_corps[iso] = round(corpus_chrf_pp(hyps, refs), 2)

        macro_chrf = round(sum(lang_means.values()) / max(len(lang_means), 1), 2) if lang_means else 0.0
        n_fail = sum(1 for x in all_rows if x["failed"])
        mean_lat = round(statistics.mean([x["latency_s"] for x in all_rows]), 2) if all_rows else 0.0
        mean_ibm1 = round(statistics.mean([x["ibm1_recall"] for x in all_rows]), 3) if all_rows else 0.0
        clone_fails = sum(1 for x in all_rows if not x.get("non_cloning_ok", True))
        repairs = sum(1 for x in all_rows if x.get("repair_triggered"))
        arm_stats[arm] = {
            "macro_chrf_pp": macro_chrf,
            "per_lang_mean_chrf_pp": lang_means,
            "per_lang_corpus_chrf_pp": lang_corps,
            "failures": n_fail,
            "total_units": len(all_rows),
            "mean_latency_s": mean_lat,
            "mean_ibm1_recall": mean_ibm1,
            "cloning_violations": clone_fails,
            "repairs_triggered": repairs,
        }

    # Paired bootstrap vs baseline
    paired_vs_baseline: dict[str, Any] = {}
    if "baseline" in by_arm_unit:
        base_units = by_arm_unit["baseline"]
        shared_uids = sorted(base_units.keys())
        base_scores = [base_units[u]["chrf_pp"] for u in shared_uids]
        for arm in arms:
            if arm == "baseline":
                continue
            arm_units = by_arm_unit.get(arm, {})
            if all(u in arm_units for u in shared_uids):
                a_scores = [arm_units[u]["chrf_pp"] for u in shared_uids]
                paired_vs_baseline[arm] = paired_bootstrap_ci(a_scores, base_scores, seed=seed)

    return {
        "generated_at": utc_now(),
        "arms": arm_stats,
        "paired_vs_baseline": paired_vs_baseline,
    }


def render_rosetta_report(summary: dict[str, Any], *, arms: Sequence[str]) -> str:
    lines = [
        "# Project Rosetta DSPy Pilot — Local Splits (`rosetta` Suite)",
        "",
        f"Generated: `{summary['generated_at']}`",
        "",
        "## Aggregate Scorecard (Intent-to-Treat)",
        "",
        "| Arm | Macro chrF++ | Δ vs Baseline [95% CI] | Failures | Mean IBM1 Recall | Cloning Violations | Mean s/verse |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        st = summary["arms"][arm]
        diff = summary["paired_vs_baseline"].get(arm)
        diff_str = f"{diff[0]:+.2f} [{diff[1]:+.2f}, {diff[2]:+.2f}]" if diff else "—"
        lines.append(
            f"| `{arm}` | {st['macro_chrf_pp']:.2f} | {diff_str} | {st['failures']}/{st['total_units']} | "
            f"{st['mean_ibm1_recall']:.3f} | {st['cloning_violations']} | {st['mean_latency_s']:.2f} |"
        )
    lines.extend(["", "## Per-Language Breakdown (Mean chrF++ / Corpus chrF++)", ""])
    isos = sorted(summary.get("languages", {}).keys())
    header = "| Arm | " + " | ".join(f"`{iso}`" for iso in isos) + " |"
    sep = "|---|" + "|".join("---:" for _ in isos) + "|"
    lines.extend([header, sep])
    for arm in arms:
        st = summary["arms"][arm]
        cells = [
            f"{st['per_lang_mean_chrf_pp'].get(iso, 0.0):.2f} ({st['per_lang_corpus_chrf_pp'].get(iso, 0.0):.2f})"
            for iso in isos
        ]
        lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def render_ebible_panel_report(summary: dict[str, Any], *, arms: Sequence[str]) -> str:
    lines = [
        "# Project Rosetta DSPy Pilot — Frozen 8-Language eBible Panel (24 Units, k=10)",
        "",
        f"Generated: `{summary['generated_at']}` | Metric parity max diff vs `ebiblebench`: `{summary.get('metric_parity_max_diff', 0.0):.4f}`",
        "",
        "## Primary Contrast (Identical 10 Exemplars Held Constant Across All Arms)",
        "",
        "| System / Arm | Macro chrF++ | Δ vs Local Baseline [95% CI] | Δ vs Raw Luna [95% CI] | Failures | Mean s/verse |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        st = summary["arms"][arm]
        d_base = summary["paired_vs_baseline"].get(arm)
        d_luna = (summary.get("paired_vs_raw_luna") or {}).get(arm)
        b_str = f"{d_base[0]:+.2f} [{d_base[1]:+.2f}, {d_base[2]:+.2f}]" if d_base else "—"
        l_str = f"{d_luna[0]:+.2f} [{d_luna[1]:+.2f}, {d_luna[2]:+.2f}]" if d_luna else "—"
        lines.append(
            f"| `{arm}` | {st['macro_chrf_pp']:.2f} | {b_str} | {l_str} | {st['failures']}/{st['total_units']} | {st['mean_latency_s']:.2f} |"
        )
    for label, score, fail_str in FROZEN_COMPARATORS:
        lines.append(f"| {label} | {score:.2f} | — | — | {fail_str} | — |")

    lines.extend(["", "## Per-Language Mean chrF++", ""])
    isos = sorted(summary.get("languages", {}).keys())
    lines.append("| Arm | " + " | ".join(f"`{iso}`" for iso in isos) + " |")
    lines.append("|---|" + "|".join("---:" for _ in isos) + "|")
    for arm in arms:
        st = summary["arms"][arm]
        cells = [f"{st['per_lang_mean_chrf_pp'].get(iso, 0.0):.2f}" for iso in isos]
        lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark DSPy grammar induction & local translation for Project Rosetta.")
    ap.add_argument("--suite", choices=["rosetta", "ebible-panel", "both"], default="both")
    ap.add_argument("--isos", default="gju,mgh", help="Comma-separated ISO codes for rosetta suite")
    ap.add_argument("--max-test-per-lang", type=int, default=30, help="Cap test verses per Rosetta language (0 = all)")
    ap.add_argument("--arms", default="baseline,dspy_rules,dspy_decomposed,dspy_compiled")
    ap.add_argument("--optimizer", choices=["auto", "gepa", "mipro", "bootstrap"], default="auto")
    ap.add_argument("--gepa-budget", type=int, default=36, help="Max metric calls per language for GEPA")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="gemma-4-26b")
    ap.add_argument("--teacher-model", default="", help="Optional separate reflection model on same base_url")
    ap.add_argument(
        "--ebible-trials-file",
        default="/home/clear/frontierrnd/ebible-benchmark-factory/benchmark_results/low-resource-panel-luna/20260721T030758Z-d4408a86/trials.jsonl",
    )
    ap.add_argument("--ebible-corpus-dir", default="/home/clear/frontierrnd/ebible-corpus")
    ap.add_argument("--out-dir", default="runs/dspy_pilot")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--refresh-cache", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    isos = [i.strip().lower() for i in args.isos.split(",") if i.strip()]

    lm = configure_local_lm(base_url=args.base_url, model=args.model, temperature=0.0, max_tokens=512)
    reflection_lm: dspy.LM | None = None
    if args.teacher_model.strip():
        t_name = args.teacher_model.strip()
        reflection_lm = dspy.LM(
            t_name if "/" in t_name else f"openai/{t_name}",
            api_base=args.base_url,
            api_key="local",
            temperature=0.2,
            max_tokens=1024,
        )
    else:
        reflection_lm = lm

    combined_summary: dict[str, Any] = {
        "model": args.model,
        "base_url": args.base_url,
        "optimizer": args.optimizer,
        "arms": arms,
        "generated_at": utc_now(),
    }

    if args.suite in ("rosetta", "both"):
        print(f"=== Running Track A (rosetta): {isos} ===", flush=True)
        combined_summary["rosetta"] = run_rosetta_suite(
            isos=isos,
            max_test_per_lang=args.max_test_per_lang,
            arms=arms,
            optimizer=args.optimizer,
            gepa_budget=args.gepa_budget,
            out_dir=out_dir,
            reflection_lm=reflection_lm,
            refresh_cache=args.refresh_cache,
            seed=args.seed,
        )

    if args.suite in ("ebible-panel", "both"):
        print("=== Running Track B (ebible-panel): 24 frozen units ===", flush=True)
        combined_summary["ebible_panel"] = run_ebible_panel_suite(
            trials_file=Path(args.ebible_trials_file),
            corpus_dir=Path(args.ebible_corpus_dir),
            arms=arms,
            optimizer=args.optimizer,
            gepa_budget=args.gepa_budget,
            out_dir=out_dir,
            reflection_lm=reflection_lm,
            refresh_cache=args.refresh_cache,
            seed=args.seed,
        )

    (out_dir / "summary.json").write_text(json.dumps(combined_summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Summary written to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
