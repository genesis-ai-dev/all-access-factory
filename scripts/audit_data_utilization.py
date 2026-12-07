#!/usr/bin/env python3
"""
Data Utilization & Exhaustion Gate Auditor for Project Rosetta.

Audits `data/languages/<iso>/` across all 3 licensing lanes:
  - Lane 1 (Open CC BY-SA / PD / MIT): `verified_open` vs actionable pending sources
  - Lane 2 (Transformative Reference Research): `reference_synthesized` vs `reference_research` / legacy `quarantined_license`
  - Lane 3 (Rejected / Wrong ISO / Bot-Gated): `rejected_dialect`, `quarantined_dialect`, `blocked_channel_bot_gate`

Writes `data/languages/<iso>/data_utilization_report.json` with `needs_enrichment: bool`
so `rosetta_factory_daemon.py` automatically runs enrichment before drafting whenever
discovered actionable open or reference sources remain unextracted/unsynthesized.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def count_lines(path: Path, skip_header: bool = False) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        n = sum(1 for ln in f if ln.strip())
    return max(0, n - 1) if skip_header and n > 0 else n


def audit_language(iso: str) -> dict[str, Any]:
    iso = iso.strip().lower()
    lang_dir = ROOT / "data" / "languages" / iso
    inv_path = lang_dir / "sources_inventory.json"
    ref_dir = lang_dir / "reference_only"

    sources: list[dict[str, Any]] = []
    if inv_path.exists():
        try:
            inv = json.loads(inv_path.read_text(encoding="utf-8"))
            sources = list(inv.get("sources") or [])
        except Exception:
            sources = []

    open_extracted = 0
    open_pending = 0
    ref_synthesized = 0
    ref_pending = 0
    blocked_channels = 0
    rejected_mismatches = 0
    pending_ids: list[str] = []

    for s in sources:
        st = str(s.get("status") or "").strip().lower()
        sid = str(s.get("id") or s.get("title") or "unknown")
        if st in ("verified_open", "extracted", "ok"):
            open_extracted += 1
        elif st in ("reference_synthesized",):
            ref_synthesized += 1
        elif st in ("reference_research", "quarantined_license"):
            ref_pending += 1
            pending_ids.append(sid)
        elif st in ("blocked_channel_bot_gate", "blocked"):
            blocked_channels += 1
        elif st in ("rejected_dialect", "quarantined_dialect", "wrong_iso"):
            rejected_mismatches += 1
        elif st in ("queued", "discovered", "indexed", "pending"):
            # Archive/Wiktionary/Commons/Open textual & clean audio items count as pending open;
            # GRN oral audio needs explicit partner check unless already downloaded.
            if sid == "grn_oral_programs":
                blocked_channels += 1
            else:
                open_pending += 1
                pending_ids.append(sid)

    actionable_total = open_extracted + open_pending + ref_synthesized + ref_pending
    actionable_done = open_extracted + ref_synthesized
    utilization_pct = round(100.0 * actionable_done / actionable_total, 1) if actionable_total else (100.0 if (lang_dir / "splits" / "train.jsonl").exists() else 0.0)

    open_parallel_pairs = count_lines(lang_dir / "seed_parallel.jsonl")
    open_scripture_verses = count_lines(lang_dir / "seed_scripture.jsonl")
    open_lexicon_entries = count_lines(lang_dir / "lexicon.tsv", skip_header=True)
    research_glossary_entries = count_lines(ref_dir / "research_glossary.tsv", skip_header=True)
    cloning_guard_sentences = count_lines(ref_dir / "cloning_guard_sentences.txt")
    grammar_dossier_chars = len((lang_dir / "grammar_dossier.md").read_text(encoding="utf-8")) if (lang_dir / "grammar_dossier.md").exists() else 0

    needs_enrichment = bool(open_pending > 0 or ref_pending > 0 or (sources and not (lang_dir / "grammar_dossier.md").exists()))

    report = {
        "iso3": iso,
        "audited_at": utc_now(),
        "sources_total": len(sources),
        "open_sources_discovered": open_extracted + open_pending,
        "open_sources_extracted": open_extracted,
        "open_sources_pending": open_pending,
        "reference_sources_discovered": ref_synthesized + ref_pending,
        "reference_sources_synthesized": ref_synthesized,
        "reference_sources_pending": ref_pending,
        "blocked_channels": blocked_channels,
        "rejected_mismatches": rejected_mismatches,
        "pending_source_ids": pending_ids,
        "utilization_pct": utilization_pct,
        "needs_enrichment": needs_enrichment,
        "counts": {
            "open_scripture_verses": open_scripture_verses,
            "open_parallel_pairs": open_parallel_pairs,
            "open_lexicon_entries": open_lexicon_entries,
            "research_glossary_entries": research_glossary_entries,
            "cloning_guard_sentences": cloning_guard_sentences,
            "grammar_dossier_chars": grammar_dossier_chars,
        },
    }

    report_path = lang_dir / "data_utilization_report.json"
    lang_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[audit:{iso}] utilization={utilization_pct}% | open={open_extracted}/{open_extracted+open_pending} | "
        f"ref={ref_synthesized}/{ref_synthesized+ref_pending} | parallel={open_parallel_pairs} | "
        f"research_glossary={research_glossary_entries} | needs_enrichment={needs_enrichment}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit Project Rosetta language data utilization")
    ap.add_argument("--iso", required=True)
    args = ap.parse_args()
    audit_language(args.iso)


if __name__ == "__main__":
    main()
