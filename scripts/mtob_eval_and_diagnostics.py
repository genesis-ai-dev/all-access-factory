#!/usr/bin/env python3
"""
MTOB Readiness & Low-Data Diagnostics Runner for Project Rosetta.

Evaluates a language's zero-leakage splits (`splits/{train,dev,test}.jsonl`),
fits `AQU2727Retriever` and `StatisticalSubwordIBM1` strictly on `train.jsonl`,
checks loanword-aware foreign-leak handling, classifies the data regime
(`MTOB_BOOTSTRAP` vs `QLORA_READY`), and generates concrete MTOB prompt previews
for untranslated verses.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rosetta_prompt_engine import (
    AQU2727Retriever,
    StatisticalSubwordIBM1,
    build_forward_prompt,
    load_lexicon_tsv,
    norm_nfc,
    tokenize,
)

CATALOGS = ROOT / "data" / "catalogs"
PIVOTS = ROOT / "data" / "pivots"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def extract_loanwords(lang_dir: Path) -> list[str]:
    found: set[str] = set()
    wl_path = lang_dir / "loanword_whitelist.json"
    if wl_path.exists():
        try:
            data = json.loads(wl_path.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else data.get("loanwords", [])
            for x in items:
                w = str(x).strip().lower()
                if w:
                    found.add(w)
        except Exception:
            pass
    dossier_path = lang_dir / "grammar_dossier.md"
    if dossier_path.exists():
        txt = dossier_path.read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            if "loanword" in line.lower() or "borrows" in line.lower() or "vocabulary" in line.lower():
                for w in re.findall(r"`([A-Za-z][A-Za-z0-9_.-]{2,})`|\*([A-Za-z][A-Za-z0-9_-]{2,})\*", line):
                    tok = (w[0] or w[1]).strip().lower()
                    if tok and tok not in ("foreign_leak", "autonomous_qa_engine.py", "grammar_dossier.md"):
                        found.add(tok)
    return sorted(found)


def load_sister_pivot(manifest: dict[str, Any]) -> tuple[str, str, dict[str, str], dict[str, str]]:
    vrefs = [ln.strip() for ln in (CATALOGS / "vref.txt").read_text(encoding="utf-8").splitlines()]
    eng_path = PIVOTS / "eng-engULB.txt"
    eng_map: dict[str, str] = {}
    if eng_path.exists():
        for vr, t in zip(vrefs, eng_path.read_text(encoding="utf-8", errors="replace").splitlines()):
            if t.strip() and t.strip() != "<range>":
                eng_map[vr] = norm_nfc(t)

    pivots_loaded = list((manifest.get("sister_pivots_loaded") or {}).keys())
    sister_id = next((p for p in pivots_loaded if p != "eng-engULB"), "")
    sister_map: dict[str, str] = {}
    if sister_id and (PIVOTS / f"{sister_id}.txt").exists():
        for vr, t in zip(vrefs, (PIVOTS / f"{sister_id}.txt").read_text(encoding="utf-8", errors="replace").splitlines()):
            if t.strip() and t.strip() != "<range>":
                sister_map[vr] = norm_nfc(t)

    sister_name = "Hindi" if sister_id.startswith("hin") else ("Indonesian" if sister_id.startswith("ind") else ("Swahili" if sister_id.startswith("swh") else sister_id))
    sister_tag = sister_id.split("-")[0].upper() if sister_id else "SIS"
    return sister_name, sister_tag, eng_map, sister_map


def compact_grammar_excerpt(lang_dir: Path, max_chars: int = 1200) -> str:
    gp = lang_dir / "grammar_dossier.md"
    if not gp.exists():
        return ""
    lines = [
        ln for ln in gp.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.startswith("- `")
    ]
    return "\n".join(lines)[:max_chars]


def append_ledger(lang_dir: Path, step: str, status: str, message: str, delta: str | None = None) -> None:
    ledger = lang_dir / "harvest_ledger.jsonl"
    rec: dict[str, Any] = {
        "at": utc_now(),
        "step": step,
        "status": status,
        "message": message,
        "agent": "mtob-diagnostics",
    }
    if delta:
        rec["delta"] = delta
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="MTOB Readiness & Low-Data Diagnostics Runner.")
    ap.add_argument("--iso", required=True, help="ISO 639-3 code (e.g. gju, bjn, mgh)")
    args = ap.parse_args()

    iso = args.iso.strip().lower()
    lang_dir = ROOT / "data" / "languages" / iso
    splits_dir = lang_dir / "splits"
    run_dir = ROOT / "runs" / f"{iso}_mtob"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(splits_dir / "train.jsonl")
    dev_rows = load_jsonl(splits_dir / "dev.jsonl")
    test_rows = load_jsonl(splits_dir / "test.jsonl")
    if not train_rows:
        raise SystemExit(f"Missing or empty {splits_dir / 'train.jsonl'}; run build_benchmark_split.py --iso {iso} first.")

    manifest = json.loads((lang_dir / "seed_manifest.json").read_text(encoding="utf-8")) if (lang_dir / "seed_manifest.json").exists() else {}
    lang_name = str(manifest.get("name") or iso.upper())
    lexicon = load_lexicon_tsv(lang_dir / "lexicon.tsv")
    loanwords = extract_loanwords(lang_dir)
    whitelist_set = set(loanwords)

    # Zero-leakage check
    train_srcs = {norm_nfc(r.get("source_en", "")).lower() for r in train_rows if r.get("source_en")}
    test_overlap = sum(1 for r in test_rows if norm_nfc(r.get("source_en", "")).lower() in train_srcs)

    # Fit strictly on train.jsonl
    ret = AQU2727Retriever(train_rows, key_field="source_en")
    ibm1 = StatisticalSubwordIBM1(n_iter=4).fit(
        [r.get("source_en", "") for r in train_rows],
        [r.get("target", "") for r in train_rows],
    )

    ret_sims: list[float] = []
    recalls: list[float] = []
    precs: list[float] = []
    unaligned_rates: list[float] = []
    loanword_hits: list[str] = []

    for r in test_rows:
        s_en = r.get("source_en", "")
        tgt = r.get("target", "")
        hits = ret.retrieve_with_scores(s_en, k=4)
        ret_sims.append(hits[0][1] if hits else 0.0)
        sc = ibm1.score_pair(s_en, tgt)
        recalls.append(sc["stat_src_recall"])
        precs.append(sc["stat_tgt_precision"])
        unaligned_rates.append(sc["stat_unaligned_rate"])
        for tok in tokenize(tgt):
            if tok in whitelist_set and tok not in loanword_hits:
                loanword_hits.append(tok)

    # Also scan train for documented loanwords
    for r in train_rows:
        for tok in tokenize(r.get("target", "")):
            if tok in whitelist_set and tok not in loanword_hits:
                loanword_hits.append(tok)

    regime = "QLORA_READY" if len(train_rows) >= 500 else "MTOB_BOOTSTRAP"
    pairs_needed = max(0, 500 - len(train_rows))

    sister_name, sister_tag, eng_map, sister_map = load_sister_pivot(manifest)
    grammar_notes = compact_grammar_excerpt(lang_dir)

    preview_blocks: list[str] = []
    for vr in ["MRK 1:1", "LUK 15:1", "GEN 1:1"]:
        en_v = eng_map.get(vr, "")
        sis_v = sister_map.get(vr, "")
        if not en_v:
            continue
        exs = ret.retrieve(en_v, k=4)
        gloss = ibm1.glossary_hints(en_v, max_terms=6)
        # Supplement with verified lexicon matches if IBM1 sparse
        en_toks = set(tokenize(en_v))
        for sw, tw, _, _ in lexicon:
            if sw in en_toks and len(gloss) < 8 and not any(g[0] == sw for g in gloss):
                gloss.append((sw, tw))
        prompt = build_forward_prompt(
            en_text=en_v,
            sister_text=sis_v,
            exemplars=exs,
            glossary=gloss,
            target_name=lang_name,
            target_iso=iso,
            sister_name=sister_name,
            sister_tag=sister_tag,
            grammar_notes=grammar_notes if vr == "MRK 1:1" else None,
        )
        preview_blocks.append(f"=== {vr} ===\n{prompt}")

    preview_path = run_dir / "mtob_prompt_preview.txt"
    preview_path.write_text("\n\n".join(preview_blocks) + "\n", encoding="utf-8")

    report = {
        "iso3": iso,
        "name": lang_name,
        "generated_at": utc_now(),
        "regime": regime,
        "pairs_needed_for_qlora": pairs_needed,
        "train_count": len(train_rows),
        "dev_count": len(dev_rows),
        "test_count": len(test_rows),
        "zero_leakage_overlap": test_overlap,
        "lexicon_entries": len(lexicon),
        "documented_loanwords": loanwords,
        "observed_loanwords_in_corpus": loanword_hits,
        "test_metrics": {
            "mean_retrieval_top1_sim": round(statistics.mean(ret_sims), 4) if ret_sims else 0.0,
            "mean_ibm1_src_recall": round(statistics.mean(recalls), 4) if recalls else 0.0,
            "mean_ibm1_tgt_precision": round(statistics.mean(precs), 4) if precs else 0.0,
            "mean_unaligned_rate": round(statistics.mean(unaligned_rates), 4) if unaligned_rates else 0.0,
        },
        "preview_path": str(preview_path),
    }
    report_path = run_dir / "mtob_readiness_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    append_ledger(
        lang_dir,
        "mtob_eval",
        "ok",
        f"MTOB diagnostics complete ({regime}): train={len(train_rows)}, dev={len(dev_rows)}, test={len(test_rows)}, zero_leakage={test_overlap}, retrieval_sim={report['test_metrics']['mean_retrieval_top1_sim']}",
        delta=regime,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
