#!/usr/bin/env python3
"""
Macro Shunting Controller for Project Rosetta (All-Access Factory).

What this tool does (plain English):
  Verse-by-verse translation (even with a trained QLoRA) drifts across chapters:
  an Old Testament term gets translated 3 different ways in Exodus, a repaired
  verse fixes a missing clause while introducing unnatural phrasing, or the model
  hallucinates on a concept it has never seen in its training spine.

  "Shunting" solves this by alternating between two linguistic levels (SFL ranks):

      [1. UP: Macro Book/Chapter Pass]  (FastIso v2.1 + FastNat v1.0, CPU)
        - Finds chapter-wide term splits -> creates `passage_locks`
        - Finds unnatural / foreign / bleed verses -> creates `remask_targets`
        - Finds concepts ungrounded in Lane 1 -> bridges to Lane 2 or flags DMM gaps
                  │
                  ▼
      [2. DOWN: Micro Verse Repair]      (QLoRA llama-server, GPU, --mode shunt-repair)
        - Regenerates ONLY flagged verses with chapter locks + span masks + Lane 2 hints
                  │
                  ▼
      [3. UP: Monotonic Acceptance Gate]
        - Accepts ONLY if FastIso + FastNat improve AND Char-4gram non-cloning passes

Two-Lane Licensing & Fair-Use Design:
  - Lane 1 (Open Spine): `data/languages/<iso>/seed_scripture.jsonl` + `lexicon.tsv`.
    Used to fit FastIso/FastNat and measure support coverage.
  - Lane 2 (Transformative Reference): `reference_only/research_glossary.tsv`
    (atomic lexical facts across multi-version references) + `cloning_guard_sentences.txt`
    (negative Char-4gram Jaccard filter ensuring zero copied prose).

Quick Usage:
  # Fast CPU-only audit on all AI-drafted books (writes shunt_plan.json + shunt_report.md)
  python3 scripts/rosetta_shunt_controller.py --iso mgh --mode audit-shunt

  # Audit specific books only
  python3 scripts/rosetta_shunt_controller.py --iso mgh --mode audit-shunt --books EXO,RUT

  # Closed-loop chapter<->verse repair using local llama-server (GPU)
  python3 scripts/rosetta_shunt_controller.py --iso mgh --mode shunt-repair --rounds 2 --gpu 1
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_onomasticon import DONOR_SYSTEMS, norm_sim
from rosetta_prompt_engine import (
    AQU2727Retriever,
    Char4GramNonCloningGuard,
    EN_STOPWORDS,
    ResearchGlossaryIndex,
    StatisticalSubwordIBM1,
    build_forward_prompt,
    load_compact_grammar_notes,
    norm_nfc,
    tokenize,
)

BRIDGE_MJS = SCRIPTS_DIR / "rosetta_shunt_fast_bridge.mjs"
SENT_BOUNDARY_CAP_RE = re.compile(r"(?:^|[.!?]\s+)([A-Z][a-z]+)")
MID_CAP_ENTITY_RE = re.compile(r"(?<![.!?]\s)\b([A-Z][a-z]{2,})\b")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Section 1: Data & Two-Lane Loaders
# ---------------------------------------------------------------------------


def load_spine_pairs(iso: str) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Load Lane 1 open support pairs (`seed_scripture.jsonl` -> `splits/train.jsonl` -> `seed_parallel.jsonl`)."""
    from rosetta_playbook import load_open_support_pairs

    rows, src_label = load_open_support_pairs(iso, min_pairs=6)
    if not rows:
        raise RuntimeError(f"No valid parallel pairs found for {iso} (checked seed_scripture, splits/train, seed_parallel)")
    sources = [norm_nfc(r.get("source_en") or "") for r in rows]
    targets = [norm_nfc(r.get("target") or r.get(iso) or "") for r in rows]
    print(f"[shunt] Loaded {len(rows):,} Lane 1 support pairs for {iso} from {src_label}", flush=True)
    return rows, sources, targets


def discover_draft_path(iso: str, run_dir: Path, explicit: Path | None = None) -> Path:
    """Locate the newest drafted Bible JSONL in `runs/<iso>_pilot/`."""
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Draft JSONL not found: {explicit}")
        return explicit
    candidates = [
        run_dir / "whole_bible_v2_bt.jsonl",
        run_dir / "whole_bible_v1_bt.jsonl",
        run_dir / "whole_bible_v1.jsonl",
        run_dir / "mtob_draft_ckpt.jsonl",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No draft Bible JSONL found in {run_dir}. Pass --draft-jsonl explicitly."
    )


def extract_verse_target(row: dict[str, Any], iso: str) -> str:
    return norm_nfc(row.get(iso) or row.get("target") or row.get("draft") or "")


def set_verse_target(row: dict[str, Any], iso: str, new_text: str) -> None:
    if iso in row:
        row[iso] = new_text
    elif "target" in row:
        row["target"] = new_text
    else:
        row[iso] = new_text


def load_draft_bible(draft_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with draft_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


# ---------------------------------------------------------------------------
# Section 2: Epistemic Gap & SFL Skip-Frame Auditor (Lane 1 -> Lane 2)
# ---------------------------------------------------------------------------


def _extract_non_entity_concepts(en_text: str) -> list[str]:
    """Return lowercased content words from `en_text`, filtering out proper names."""
    # Identify words that appear capitalized mid-sentence (biblical names/places)
    mid_caps = {m.group(1).lower() for m in MID_CAP_ENTITY_RE.finditer(en_text or "")}
    concepts: list[str] = []
    seen: set[str] = set()
    for w in tokenize(en_text):
        if len(w) < 4 or w in EN_STOPWORDS or w in mid_caps or w in seen:
            continue
        seen.add(w)
        concepts.append(w)
    return concepts


def discover_clause_skip_frames(
    target_lines: Sequence[str],
    max_frames: int = 25,
) -> list[dict[str, Any]]:
    """Discover high-PMI, high-interior-entropy discontinuous clause frames from Lane 1."""
    sent_toks = [tokenize(t) for t in target_lines if t.strip()]
    if len(sent_toks) < 20:
        return []
    uni: Counter[str] = Counter()
    for toks in sent_toks:
        uni.update(toks)
    anchors = {w for w, _ in uni.most_common(60)}
    total = max(1, sum(uni.values()))

    interiors: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for toks in sent_toks:
        n = len(toks)
        for i, wl in enumerate(toks):
            if wl not in anchors:
                continue
            for j in range(i + 2, min(n, i + 7)):
                wr = toks[j]
                if wr in anchors:
                    interiors[(wl, wr)][" ".join(toks[i + 1 : j])] += 1

    min_cnt = 5 if len(sent_toks) >= 400 else 3
    scored: list[tuple[float, str, str, int, float, float]] = []
    for (wl, wr), icnt in interiors.items():
        cnt = sum(icnt.values())
        if cnt < min_cnt:
            continue
        h_mid = 0.0
        for c in icnt.values():
            p = c / cnt
            if p > 0:
                h_mid -= p * math.log2(p)
        pmi = math.log2(max(1e-12, (cnt / total) / max(1e-12, (uni[wl] / total) * (uni[wr] / total))))
        if pmi >= 0.8 and h_mid >= 2.0:
            scored.append((pmi * h_mid * math.log1p(cnt), wl, wr, cnt, pmi, h_mid))

    scored.sort(reverse=True)
    return [
        {
            "frame": f"{wl} ___ {wr}",
            "left": wl,
            "right": wr,
            "count": cnt,
            "pmi": round(pmi, 2),
            "interior_entropy": round(h_mid, 2),
        }
        for _, wl, wr, cnt, pmi, h_mid in scored[:max_frames]
    ]


class EpistemicGapAuditor:
    """Identifies source concepts ungrounded in Lane 1 and bridges to Lane 2 references."""

    def __init__(
        self,
        lane1_sources: Sequence[str],
        open_lex_path: Path | None,
        research_glossary: ResearchGlossaryIndex,
        onomasticon_terms: set[str] | None = None,
    ) -> None:
        self.research_glossary = research_glossary
        self.onomasticon_terms = onomasticon_terms or set()
        self.src_counts: Counter[str] = Counter()
        for s in lane1_sources:
            self.src_counts.update(tokenize(s))

        # Count open lexicon coverage as well (Lane 1)
        if open_lex_path and open_lex_path.exists():
            with open_lex_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    for w in tokenize(row.get("source_en") or ""):
                        self.src_counts[w] = max(self.src_counts[w], 2)

    def inspect_verse(self, en_text: str, max_gaps: int = 4) -> list[dict[str, str]]:
        """Return epistemic gaps in `en_text`: either bridged by Lane 2 or marked for DMM."""
        gaps: list[dict[str, str]] = []
        for term in _extract_non_entity_concepts(en_text):
            if term in self.onomasticon_terms:
                continue
            sup_cnt = self.src_counts.get(term, 0)
            if sup_cnt > 1:
                continue

            # Concept has <=1 occurrence in Lane 1: check Lane 2 atomic research glossary
            l2_hits = self.research_glossary.lookup(term, limit=2)
            # Only count hits whose research concept isn't strictly from open_lex (which was checked)
            resolved_hint = ""
            for concept, tgt_val in l2_hits:
                if term in tokenize(concept):
                    resolved_hint = tgt_val
                    break

            if resolved_hint:
                gaps.append(
                    {
                        "term": term,
                        "lane1_count": str(sup_cnt),
                        "status": "resolved_via_lane2",
                        "hint": resolved_hint,
                    }
                )
            else:
                gaps.append(
                    {
                        "term": term,
                        "lane1_count": str(sup_cnt),
                        "status": "ungrounded_needs_dmm_review",
                        "blank_tag": f"[___:{term}]",
                    }
                )
            if len(gaps) >= max_gaps:
                break
        return gaps


# ---------------------------------------------------------------------------
# Section 3: Persistent FastNat + FastIso WASM Bridge
# ---------------------------------------------------------------------------


class FastShuntBridge:
    """Context manager keeping one Node WASM worker alive per language."""

    def __init__(
        self,
        support_sources: Sequence[str],
        support_targets: Sequence[str],
        node_bin: str = "node",
    ) -> None:
        if not BRIDGE_MJS.exists():
            raise FileNotFoundError(f"WASM bridge missing: {BRIDGE_MJS}")
        self._proc = subprocess.Popen(
            [node_bin, str(BRIDGE_MJS)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        pairs = [
            {"source": s, "target": t}
            for s, t in zip(support_sources, support_targets)
            if s.strip() and t.strip()
        ]
        self.init_info = self._call(
            {
                "cmd": "init",
                "support_targets": list(support_targets),
                "support_pairs": pairs,
            }
        )

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc.poll() is not None:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"FastShuntBridge Node exited unexpectedly: {err}")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Empty response from FastShuntBridge: {err}")
        resp = json.loads(line)
        if not resp.get("ok", False):
            raise RuntimeError(f"FastShuntBridge error: {resp.get('error', 'unknown')}")
        return resp

    def audit_book(self, sources: Sequence[str], drafts: Sequence[str]) -> dict[str, Any]:
        return self._call(
            {
                "cmd": "audit_book",
                "sources": list(sources),
                "drafts": list(drafts),
            }
        )

    def score_candidates(self, source: str, candidates: Sequence[str]) -> list[dict[str, Any]]:
        resp = self._call(
            {
                "cmd": "score_candidates",
                "source": source,
                "candidates": list(candidates),
            }
        )
        return resp["scores"]

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._call({"cmd": "close"})
            except Exception:
                pass
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    def __enter__(self) -> "FastShuntBridge":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Section 4: Macro UP Audit -> `shunt_plan.json` & `shunt_report.md`
# ---------------------------------------------------------------------------


SHUNT_LOCK_STOPWORDS_EN = EN_STOPWORDS | {
    "before", "down", "away", "against", "should", "came", "make", "longer",
    "into", "unto", "upon", "from", "with", "their", "them", "then", "there",
    "here", "very", "also", "even", "now", "will", "shall", "would", "could",
    "have", "has", "had", "were", "was", "are", "been", "being", "said", "say",
    "went", "come", "going", "put", "set", "gave", "give", "made", "take", "took",
    "like", "just", "only", "still", "again", "back", "over", "under", "around",
    "after", "each", "every", "some", "many", "much", "more", "most", "other",
}

_ALL_BIBLICAL_ANCHOR_NAMES: set[str] = {
    k.lower() for sys_map in DONOR_SYSTEMS.values() for k in sys_map.keys()
} | {
    v.lower() for sys_map in DONOR_SYSTEMS.values() for v in sys_map.values()
}


def _name_similarity(a: str, b: str) -> float:
    a_c = re.sub(r"[^a-z]", "", a.lower())
    b_c = re.sub(r"[^a-z]", "", b.lower())
    if not a_c or not b_c:
        return 0.0
    seq = SequenceMatcher(None, a_c, b_c).ratio()
    lev = norm_sim(a_c, b_c)
    if len(a_c) >= 3 and len(b_c) >= 3:
        ga = {a_c[i : i + 3] for i in range(len(a_c) - 2)}
        gb = {b_c[i : i + 3] for i in range(len(b_c) - 2)}
        jacc = len(ga & gb) / max(1, len(ga | gb))
        return max(lev, 0.55 * seq + 0.45 * jacc)
    return max(lev, seq)


def _extract_book_proper_nouns(sources: Sequence[str]) -> set[str]:
    """Identify biblical proper nouns in book sources (mid-sentence capitalized or >=2x capitalized)."""
    mid_caps: Counter[str] = Counter()
    all_caps: Counter[str] = Counter()
    for src in sources:
        for m in MID_CAP_ENTITY_RE.finditer(src or ""):
            w = m.group(1).lower()
            if w not in SHUNT_LOCK_STOPWORDS_EN:
                mid_caps[w] += 1
        for m in re.finditer(r"\b([A-Z][a-z]{2,})\b", src or ""):
            w = m.group(1).lower()
            if w not in SHUNT_LOCK_STOPWORDS_EN:
                all_caps[w] += 1
    out = set(mid_caps.keys()) | _ALL_BIBLICAL_ANCHOR_NAMES
    for w, cnt in all_caps.items():
        if cnt >= 2:
            out.add(w)
    return out


def _compute_target_stopwords(target_lines: Sequence[str], top_n: int = 25) -> set[str]:
    tok_counts: Counter[str] = Counter()
    for ln in target_lines:
        tok_counts.update(tokenize(ln))
    return {w for w, _ in tok_counts.most_common(top_n)}


def _build_passage_locks(
    term_splits: Sequence[dict[str, Any]],
    max_locks: int = 24,
    *,
    target_stopwords: set[str] | None = None,
    book_proper_nouns: set[str] | None = None,
    rejected_out: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Extract high-precision dominant book-level term locks from FastIso termSplits."""
    locks: dict[str, str] = {}
    ranked: list[tuple[int, str, str]] = []
    tgt_stops = target_stopwords or set()
    proper_nouns = book_proper_nouns or set()

    for ts in term_splits:
        sw = (ts.get("sourceWord") or "").strip().lower()
        dom = (ts.get("dominantTarget") or "").strip()
        dom_low = dom.lower()
        counts = ts.get("formCounts") or {}
        dom_cnt = int(counts.get(dom, 0))
        total_cnt = sum(int(v) for v in counts.values()) if counts else dom_cnt

        if not sw or not dom or len(sw) < 3 or len(dom_low) < 3:
            continue
        if sw in SHUNT_LOCK_STOPWORDS_EN:
            if rejected_out is not None:
                rejected_out.append({"source": sw, "target": dom, "reason": "source_stopword"})
            continue
        if dom_low in tgt_stops or dom_low in SHUNT_LOCK_STOPWORDS_EN:
            if rejected_out is not None:
                rejected_out.append({"source": sw, "target": dom, "reason": "target_stopword"})
            continue

        min_dom = 3 if total_cnt >= 6 else 2
        dom_ratio = dom_cnt / max(1, total_cnt)
        if dom_cnt < min_dom or dom_ratio < 0.45:
            if rejected_out is not None:
                rejected_out.append(
                    {"source": sw, "target": dom, "reason": f"weak_dominance:{dom_cnt}/{total_cnt}"}
                )
            continue

        # Proper-noun cross-contamination guard (prevents e.g. naphtali -> uzabuloni)
        if sw in proper_nouns and len(proper_nouns) > 1:
            sim_self = _name_similarity(dom_low, sw)
            # Strip 1-char Bantu noun-class prefix (u-/a-/n-/m-) when checking phonetic closeness
            dom_nopref = dom_low[1:] if len(dom_low) > 4 else dom_low
            sim_self = max(sim_self, _name_similarity(dom_nopref, sw))
            best_other = ""
            best_other_sim = 0.0
            for other in proper_nouns:
                if other == sw or len(other) < 4:
                    continue
                sim_o = max(_name_similarity(dom_low, other), _name_similarity(dom_nopref, other))
                if sim_o > best_other_sim:
                    best_other_sim = sim_o
                    best_other = other
            if best_other and best_other_sim > sim_self + 0.15 and best_other_sim >= 0.45:
                if rejected_out is not None:
                    rejected_out.append(
                        {
                            "source": sw,
                            "target": dom,
                            "reason": f"proper_noun_cross_contamination:{best_other}({best_other_sim:.2f}>{sim_self:.2f})",
                        }
                    )
                continue

        ranked.append((dom_cnt, sw, dom))

    ranked.sort(reverse=True)
    for _, sw, dom in ranked[:max_locks]:
        locks[sw] = dom
    return locks


def audit_book(
    iso: str,
    book: str,
    book_rows: list[dict[str, Any]],
    bridge: FastShuntBridge,
    gap_auditor: EpistemicGapAuditor,
    cloning_guard: Char4GramNonCloningGuard,
    target_stopwords: set[str] | None = None,
) -> dict[str, Any]:
    """Run one Macro UP pass on a book, returning locks, remask targets, and epistemic gaps."""
    sources = [norm_nfc(r.get("source_en") or "") for r in book_rows]
    drafts = [extract_verse_target(r, iso) for r in book_rows]

    wasm_res = bridge.audit_book(sources, drafts)
    iso_res = wasm_res["iso"]
    nat_res = wasm_res["nat"]
    span_details = wasm_res["spanDetails"]

    term_splits = iso_res.get("termSplits", [])
    book_proper_nouns = _extract_book_proper_nouns(sources)
    rejected_locks: list[dict[str, Any]] = []
    passage_locks = _build_passage_locks(
        term_splits,
        target_stopwords=target_stopwords,
        book_proper_nouns=book_proper_nouns,
        rejected_out=rejected_locks,
    )

    # Map each verse index to any FastIso term-split mismatches
    split_mismatches: dict[int, list[dict[str, str]]] = defaultdict(list)
    for ts in term_splits:
        sw = (ts.get("sourceWord") or "").strip().lower()
        dom = (ts.get("dominantTarget") or "").strip()
        if not sw or not dom or sw not in passage_locks:
            continue
        dom_low = dom.lower()
        for idx in ts.get("verseIndices", []):
            if 0 <= idx < len(drafts) and dom_low not in drafts[idx].lower():
                split_mismatches[idx].append({"source": sw, "expected_lock": dom})
        for idx in ts.get("missingIndices", []):
            if 0 <= idx < len(drafts):
                split_mismatches[idx].append({"source": sw, "expected_lock": dom})

    iso_flagged = set(iso_res.get("flaggedVerses", []))
    nat_flagged = set(nat_res.get("flaggedIndices", []))
    verse_iso_scores = iso_res.get("verseIsoScores", [0.0] * len(book_rows))
    nat_line_scores = nat_res.get("lineScores", [0.0] * len(book_rows))
    bleed_scores = iso_res.get("contextBleedScores", [0.0] * len(book_rows))

    remask_targets: list[dict[str, Any]] = []
    epistemic_gap_verses = 0
    cloning_violations = 0
    ai_verse_count = 0

    for idx, row in enumerate(book_rows):
        is_human = row.get("provenance") == "human_open_ebible"
        if is_human:
            continue
        ai_verse_count += 1

        txt = drafts[idx]
        clone_ok, clone_j = cloning_guard.check(txt)
        if not clone_ok:
            cloning_violations += 1

        gaps = gap_auditor.inspect_verse(sources[idx])
        if gaps:
            epistemic_gap_verses += 1

        reasons: list[str] = []
        if idx in iso_flagged:
            reasons.append("FASTISO_VERSE_ANOMALY")
        if idx in nat_flagged:
            reasons.append("FASTNAT_NATURALNESS_ANOMALY")
        if idx in split_mismatches:
            reasons.append("CHAPTER_TERM_SPLIT")
        if idx < len(bleed_scores) and bleed_scores[idx] > 0.25:
            reasons.append("NEIGHBOR_CONTEXT_BLEED")
        if not clone_ok:
            reasons.append(f"CLONING_GUARD_JACCARD:{clone_j:.3f}")

        sp = span_details.get(str(idx), {})
        nat_flags = sp.get("natFlags", [])
        for fl in nat_flags:
            reasons.append(f"FASTNAT_{fl['kind'].upper()}")

        if reasons:
            v_iso = float(verse_iso_scores[idx]) if idx < len(verse_iso_scores) else 0.0
            v_nat = float(nat_line_scores[idx]) if idx < len(nat_line_scores) else 0.0
            priority = -(0.6 * v_iso + 0.4 * v_nat) + (1.5 if idx in split_mismatches else 0.0) + (
                4.0 if not clone_ok else 0.0
            )
            remask_targets.append(
                {
                    "book": book,
                    "verse_idx": idx,
                    "vref": row.get("vref", f"{book} #{idx+1}"),
                    "priority": round(priority, 3),
                    "iso_score": round(v_iso, 3),
                    "nat_score": round(v_nat, 3),
                    "reasons": list(dict.fromkeys(reasons)),
                    "term_lock_fixes": split_mismatches.get(idx, []),
                    "safe_masked_template": sp.get("safeMaskedTemplate"),
                    "nat_flags": nat_flags,
                    "epistemic_gaps": gaps,
                    "source_en": sources[idx],
                    "current_draft": txt,
                }
            )

    remask_targets.sort(key=lambda t: -t["priority"])

    return {
        "book": book,
        "total_verses": len(book_rows),
        "ai_verses": ai_verse_count,
        "metrics": {
            "mean_verse_iso": round(float(iso_res["meanVerseIso"]), 4),
            "mean_win3_iso": round(float(iso_res["meanWin3Iso"]), 4),
            "transition_iso": round(float(iso_res["transitionIso"]), 4),
            "term_consistency_rate": round(float(iso_res["termConsistencyRate"]), 4),
            "fastnat_mean": round(float(nat_res["meanTotal"]), 4),
            "fastnat_conformal_p": round(float(nat_res["meanConformalP"]), 4),
            "term_split_count": len(term_splits),
            "remask_target_count": len(remask_targets),
            "epistemic_gap_verses": epistemic_gap_verses,
            "cloning_violations": cloning_violations,
        },
        "passage_locks": passage_locks,
        "rejected_locks": rejected_locks[:20],
        "term_splits": term_splits[:15],
        "remask_targets": remask_targets,
    }


def write_shunt_report(plan: dict[str, Any], report_path: Path) -> None:
    """Write a newcomer-friendly Markdown summary of the Macro UP Shunt Audit."""
    iso = plan["iso"]
    agg = plan["aggregate"]
    books = plan["books"]

    lines: list[str] = [
        f"# Project Rosetta — Macro Shunting Audit Report (`{iso}`)",
        "",
        f"- **Generated:** {plan['generated_at']}",
        f"- **Draft Source:** `{plan['draft_path']}`",
        f"- **Lane 1 Spine:** {plan['lane1_spine_count']:,} human verses | **Lane 2 Atomic Glossary:** {plan['lane2_research_entries']:,} entries",
        f"- **FastIso / FastNat Engines:** `FastIso {plan['engines']['isoVersion']}` + `FastNat {plan['engines']['natVersion']}`",
        "",
        "## 1. Whole-Draft Macro Summary",
        "",
        "| Metric | Value | What It Means |",
        "|---|---:|---|",
        f"| Books audited (with AI drafts) | {agg['books_audited']} | Books containing AI-drafted verses |",
        f"| AI verses audited | {agg['total_ai_verses']:,} | Non-human spine verses checked |",
        f"| Mean `FastIso Win3` | {agg['mean_win3_iso']:.3f} | 3-verse passage-level isomorphism (higher = better) |",
        f"| Mean `TermCons` | {agg['mean_term_consistency']:.3f} | Cross-verse lexical consistency rate |",
        f"| Mean `FastNat` | {agg['mean_fastnat']:.3f} | Monolingual naturalness z-score (higher = better) |",
        f"| Verses queued for shunted repair | {agg['total_remask_targets']:,} ({agg['remask_pct']:.1f}%) | Flagged by `FastIso`, `FastNat`, term splits, or cloning guard |",
        f"| Verses with epistemic gaps | {agg['total_epistemic_gap_verses']:,} | Contain >=1 source concept rare/unseen in Lane 1 |",
        f"| Non-cloning violations | {agg['total_cloning_violations']} | Drafts exceeding `Char-4gram Jaccard` threshold vs. reference prose |",
        "",
    ]

    if plan.get("clause_skip_frames"):
        frames_preview = ", ".join(f"`{f['frame']}`" for f in plan["clause_skip_frames"][:10])
        lines.append(f"**Discovered SFL Clause Skip-Frames (from Lane 1):** {frames_preview}")
        lines.append("")

    lines.extend(
        [
            "## 2. Worst Books by Passage Shunt Score (`FastIso Win3`)",
            "",
            "| Book | AI Verses | Win3 Iso | TermCons | FastNat | Term Splits | Remask Targets | Epistemic Gaps | Top Chapter Locks |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    sorted_books = sorted(books, key=lambda b: b["metrics"]["mean_win3_iso"])
    for bk in sorted_books[:15]:
        m = bk["metrics"]
        locks_str = ", ".join(f"`{k}->{v}`" for k, v in list(bk["passage_locks"].items())[:4]) or "—"
        lines.append(
            f"| `{bk['book']}` | {bk['ai_verses']} | {m['mean_win3_iso']:.2f} | {m['term_consistency_rate']:.3f} | "
            f"{m['fastnat_mean']:.2f} | {m['term_split_count']} | {m['remask_target_count']} | {m['epistemic_gap_verses']} | {locks_str} |"
        )
    lines.append("")

    # Top priority repair targets across the whole draft
    all_targets = [t for bk in books for t in bk["remask_targets"]]
    all_targets.sort(key=lambda t: -t["priority"])
    lines.extend(["## 3. Top Priority Shunt Remask Targets (Sample)", ""])
    for t in all_targets[:8]:
        lines.append(f"### `{t['vref']}` (priority `{t['priority']}`, `iso={t['iso_score']}`, `nat={t['nat_score']}`)")
        lines.append(f"- **Reasons:** {', '.join(t['reasons'])}")
        lines.append(f"- **Source (EN):** {t['source_en']}")
        lines.append(f"- **Current Draft:** {t['current_draft']}")
        if t.get("safe_masked_template"):
            lines.append(f"- **Safe Masked Span:** `{t['safe_masked_template']}`")
        if t.get("term_lock_fixes"):
            fix_str = "; ".join(f"`{x['source']}` -> `{x['expected_lock']}`" for x in t["term_lock_fixes"][:4])
            lines.append(f"- **Chapter Lock Fixes:** {fix_str}")
        if t.get("epistemic_gaps"):
            gap_str = "; ".join(
                f"`{g['term']}` ({g['status']}" + (f": `{g['hint']}`" if g.get("hint") else "") + ")"
                for g in t["epistemic_gaps"]
            )
            lines.append(f"- **Epistemic Gaps:** {gap_str}")
        lines.append("")

    # Most frequent ungrounded concepts for DMM review
    ungrounded_cnt: Counter[str] = Counter()
    for bk in books:
        for t in bk["remask_targets"]:
            for g in t.get("epistemic_gaps", []):
                if g["status"] == "ungrounded_needs_dmm_review":
                    ungrounded_cnt[g["term"]] += 1
    if ungrounded_cnt:
        lines.extend(["## 4. Top Ungrounded Concepts for DMM / Lane-2 Glossary Review", ""])
        lines.append(", ".join(f"`{w}` ({c}x)" for w, c in ungrounded_cnt.most_common(25)))
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def write_shunt_brief(
    plan: dict[str, Any],
    brief_path: Path,
    max_chars: int = 1500,
) -> str:
    """Write a compact (<= max_chars) prompt-ready digest of Macro Shunt diagnostics."""
    iso = plan.get("iso", "?")
    agg = plan.get("aggregate", {})
    books = plan.get("books", [])

    lines: list[str] = [
        f"# Macro Shunt Brief (`{iso}`)",
        (
            f"Summary: {agg.get('books_audited', 0)} books, {agg.get('total_ai_verses', 0):,} AI verses | "
            f"Win3={agg.get('mean_win3_iso', 0.0):.3f} | TermCons={agg.get('mean_term_consistency', 0.0):.3f} | "
            f"FastNat={agg.get('mean_fastnat', 0.0):.3f} | "
            f"Flagged={agg.get('total_remask_targets', 0):,} ({agg.get('remask_pct', 0.0):.1f}%) | "
            f"EpistemicGaps={agg.get('total_epistemic_gap_verses', 0):,} | "
            f"CloningViol={agg.get('total_cloning_violations', 0)}"
        ),
    ]

    if books:
        worst = sorted(books, key=lambda b: b.get("metrics", {}).get("mean_win3_iso", 0.0))[:6]
        lines.append("Worst books (by Win3):")
        for bk in worst:
            m = bk.get("metrics", {})
            locks = ", ".join(
                f"{k}->{v}" for k, v in list((bk.get("passage_locks") or {}).items())[:2]
            )
            lock_part = f" | locks: {locks}" if locks else ""
            lines.append(
                f"- {bk.get('book')}: Win3={m.get('mean_win3_iso', 0.0):.2f}, "
                f"TermCons={m.get('term_consistency_rate', 0.0):.2f}, "
                f"FastNat={m.get('fastnat_mean', 0.0):.2f}, "
                f"remask={m.get('remask_target_count', 0)}{lock_part}"
            )

    all_targets = [t for bk in books for t in bk.get("remask_targets", [])]
    all_targets.sort(key=lambda t: -float(t.get("priority", 0.0)))
    if all_targets:
        lines.append("Top flagged verses:")
        for t in all_targets[:5]:
            reasons = ",".join((t.get("reasons") or [])[:3])
            extras: list[str] = []
            if t.get("term_lock_fixes"):
                fixes = ",".join(
                    f"{x['source']}->{x['expected_lock']}" for x in t["term_lock_fixes"][:2]
                )
                extras.append(f"lock[{fixes}]")
            if t.get("epistemic_gaps"):
                gaps = ",".join(
                    g["term"] + (f":{g['hint']}" if g.get("hint") else "")
                    for g in t["epistemic_gaps"][:2]
                )
                extras.append(f"gaps[{gaps}]")
            extra_str = (" | " + " ".join(extras)) if extras else ""
            lines.append(f"- {t.get('vref')}: {reasons}{extra_str}")

    ungrounded_cnt: Counter[str] = Counter()
    for bk in books:
        for t in bk.get("remask_targets", []):
            for g in t.get("epistemic_gaps", []):
                if g.get("status") == "ungrounded_needs_dmm_review":
                    ungrounded_cnt[g["term"]] += 1
    if ungrounded_cnt:
        top_gaps = ", ".join(f"{w}({c})" for w, c in ungrounded_cnt.most_common(10))
        lines.append(f"Ungrounded concepts: {top_gaps}")

    text = "\n".join(lines).strip()
    if len(text) > max_chars:
        if max_chars <= 3:
            text = text[:max_chars]
        else:
            cut = text[: max_chars - 4].rsplit("\n", 1)[0].strip()
            text = (cut if cut else text[: max_chars - 4].rstrip()) + "\n..."
    brief_path.parent.mkdir(parents=True, exist_ok=True)
    brief_path.write_text(text + "\n", encoding="utf-8")
    return text


def run_audit_shunt(
    iso: str,
    draft_path: Path,
    run_dir: Path,
    books_filter: set[str] | None = None,
    sync_hub: bool = False,
) -> dict[str, Any]:
    """Execute Macro UP Audit across drafted books and save `shunt_plan.json` + `shunt_report.md`."""
    t0 = time.time()
    lang_dir = ROOT / "data" / "languages" / iso
    _, lane1_sources, lane1_targets = load_spine_pairs(iso)
    open_lex_path = lang_dir / "lexicon.tsv"
    res_glossary_path = lang_dir / "reference_only" / "research_glossary.tsv"
    guard_path = lang_dir / "reference_only" / "cloning_guard_sentences.txt"

    research_glossary = ResearchGlossaryIndex(
        open_lex_path=open_lex_path,
        research_glossary_path=res_glossary_path,
    )
    cloning_guard = Char4GramNonCloningGuard(guard_path=guard_path, threshold=0.35)
    gap_auditor = EpistemicGapAuditor(
        lane1_sources=lane1_sources,
        open_lex_path=open_lex_path,
        research_glossary=research_glossary,
    )
    clause_frames = discover_clause_skip_frames(lane1_targets)
    target_stopwords = _compute_target_stopwords(lane1_targets, top_n=25)

    draft_rows = load_draft_bible(draft_path)
    by_book: dict[str, list[dict[str, Any]]] = defaultdict(list)
    book_order: list[str] = []
    for r in draft_rows:
        bk = (r.get("book") or r.get("vref", "").split(" ", 1)[0]).strip()
        if not bk:
            continue
        if books_filter and bk not in books_filter:
            continue
        if bk not in by_book:
            book_order.append(bk)
        by_book[bk].append(r)

    book_plans: list[dict[str, Any]] = []
    with FastShuntBridge(lane1_sources, lane1_targets) as bridge:
        engines = {
            "isoVersion": bridge.init_info.get("isoVersion", "unknown"),
            "natVersion": bridge.init_info.get("natVersion", "unknown"),
        }
        for bk_idx, bk in enumerate(book_order, start=1):
            bk_rows = by_book[bk]
            has_ai = any(r.get("provenance") != "human_open_ebible" for r in bk_rows)
            if not has_ai:
                continue
            bp = audit_book(
                iso,
                bk,
                bk_rows,
                bridge,
                gap_auditor,
                cloning_guard,
                target_stopwords=target_stopwords,
            )
            book_plans.append(bp)
            bm = bp["metrics"]
            print(
                f"  [audit-shunt] {iso} [{bk_idx}/{len(book_order)}] {bk}: "
                f"ai={bp['ai_verses']} remask={bm['remask_target_count']} "
                f"Win3={bm['mean_win3_iso']:.2f} TermCons={bm['term_consistency_rate']:.2f}",
                flush=True,
            )

    n_books = max(1, len(book_plans))
    total_ai = sum(b["ai_verses"] for b in book_plans)
    total_remask = sum(b["metrics"]["remask_target_count"] for b in book_plans)
    total_gaps = sum(b["metrics"]["epistemic_gap_verses"] for b in book_plans)
    total_cloning = sum(b["metrics"]["cloning_violations"] for b in book_plans)

    plan = {
        "iso": iso,
        "generated_at": utc_now(),
        "elapsed_sec": round(time.time() - t0, 2),
        "draft_path": str(draft_path),
        "lane1_spine_count": len(lane1_sources),
        "lane2_research_entries": research_glossary.research_entries,
        "engines": engines,
        "clause_skip_frames": clause_frames,
        "aggregate": {
            "books_audited": len(book_plans),
            "total_ai_verses": total_ai,
            "total_remask_targets": total_remask,
            "remask_pct": round(100.0 * total_remask / max(1, total_ai), 2),
            "total_epistemic_gap_verses": total_gaps,
            "total_cloning_violations": total_cloning,
            "mean_win3_iso": round(sum(b["metrics"]["mean_win3_iso"] for b in book_plans) / n_books, 4),
            "mean_term_consistency": round(
                sum(b["metrics"]["term_consistency_rate"] for b in book_plans) / n_books, 4
            ),
            "mean_fastnat": round(sum(b["metrics"]["fastnat_mean"] for b in book_plans) / n_books, 4),
        },
        "books": book_plans,
    }

    plan_path = run_dir / "shunt_plan.json"
    report_path = run_dir / "shunt_report.md"
    brief_path = run_dir / "shunt_brief.md"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    write_shunt_report(plan, report_path)
    write_shunt_brief(plan, brief_path)
    print(
        f"[audit-shunt] {iso}: audited {len(book_plans)} AI books ({total_ai:,} AI verses) in "
        f"{plan['elapsed_sec']}s -> queued {total_remask:,} remask targets ({plan['aggregate']['remask_pct']}%) | "
        f"Win3={plan['aggregate']['mean_win3_iso']:.3f} TermCons={plan['aggregate']['mean_term_consistency']:.3f} "
        f"FastNat={plan['aggregate']['mean_fastnat']:.3f}",
        flush=True,
    )
    print(f"  Wrote {plan_path}, {report_path}, and {brief_path}", flush=True)

    if sync_hub:
        from rosetta_hub_client import log_trace

        log_trace(
            stage="qa",
            action="shunt_audit",
            iso3=iso,
            status="ok",
            summary=(
                f"Macro shunt audit ({iso}): {total_remask:,}/{total_ai:,} remask targets, "
                f"Win3={plan['aggregate']['mean_win3_iso']:.3f}, "
                f"TermCons={plan['aggregate']['mean_term_consistency']:.3f}"
            ),
            payload=plan["aggregate"],
        )
    return plan


# ---------------------------------------------------------------------------
# Section 5: Monotonic Gate & Closed-Loop Shunting Repair (`--mode shunt-repair`)
# ---------------------------------------------------------------------------


def should_accept_repair(
    current_score: dict[str, float],
    cand_score: dict[str, float],
    cand_text: str,
    cloning_guard: Char4GramNonCloningGuard,
    required_locks: Sequence[str] = (),
    min_gain: float = 0.05,
) -> tuple[bool, str]:
    """Strict monotonic gate: reject cloning, lock drops, or FastIso+FastNat regressions."""
    if not cand_text or not cand_text.strip():
        return False, "empty_candidate"
    clone_ok, j = cloning_guard.check(cand_text)
    if not clone_ok:
        return False, f"cloning_guard_failed:{j:.3f}"

    cand_low = cand_text.lower()
    for lock_term in required_locks:
        if lock_term.lower() not in cand_low:
            return False, f"missing_chapter_lock:{lock_term}"

    gain = float(cand_score["combined"]) - float(current_score["combined"])
    if gain < min_gain:
        return False, f"non_monotonic_gain:{gain:.3f}"
    return True, f"accepted_gain:{gain:.3f}"


def build_shunt_repair_prompt(
    target: dict[str, Any],
    sister_text: str,
    fwd_ret: AQU2727Retriever,
    ibm1: StatisticalSubwordIBM1,
    research_glossary: ResearchGlossaryIndex,
    chapter_locks: dict[str, str],
    iso: str,
    lang_name: str,
    grammar_notes: str,
) -> str:
    """Build targeted DOWN prompt carrying chapter locks, span masks, and Lane-2 gap hints."""
    en_text = target["source_en"]
    exemplars = fwd_ret.retrieve(en_text, k=6)
    glossary_pairs = ibm1.glossary_hints(en_text, max_terms=8)

    # Override/inject chapter passage locks + Lane-2 epistemic hints
    seen_s = {s.lower() for s, _ in glossary_pairs}
    en_words = set(tokenize(en_text))
    for sw, tgt_lock in chapter_locks.items():
        if sw in en_words and sw not in seen_s:
            glossary_pairs.append((sw, tgt_lock))
            seen_s.add(sw)
    for g in target.get("epistemic_gaps", []):
        if g.get("hint") and g["term"] not in seen_s:
            glossary_pairs.append((g["term"], g["hint"]))
            seen_s.add(g["term"])
    for l2_s, l2_t in research_glossary.lookup(en_text, limit=4):
        if l2_s.lower() not in seen_s:
            glossary_pairs.append((l2_s, l2_t))
            seen_s.add(l2_s.lower())

    guidance: list[str] = []
    if target.get("term_lock_fixes"):
        fixes = ", ".join(f"{x['source']}={x['expected_lock']}" for x in target["term_lock_fixes"][:4])
        guidance.append(f"Use consistent chapter terminology: {fixes}.")
    if target.get("safe_masked_template"):
        guidance.append(f"Keep valid words and fix the [___] span in: {target['safe_masked_template']}")
    for fl in target.get("nat_flags", [])[:3]:
        if fl.get("suggestedFix"):
            guidance.append(f"Replace '{fl['token']}' with '{fl['suggestedFix']}'.")
        elif fl["kind"] == "repeat_loop":
            guidance.append(f"Remove repetitive loop around '{fl['token']}'.")
    if not guidance:
        guidance.append("Translate faithfully and naturally while keeping chapter terms consistent.")

    return build_forward_prompt(
        en_text=en_text,
        sister_text=sister_text,
        exemplars=exemplars,
        glossary=glossary_pairs,
        target_name=lang_name,
        target_iso=iso,
        grammar_notes=grammar_notes or None,
        repair_note=" ".join(guidance),
    )


def run_shunt_repair(
    iso: str,
    draft_path: Path,
    run_dir: Path,
    rounds: int = 2,
    max_per_round: int = 400,
    k_cands: int = 3,
    port: int = 18083,
    parallel: int = 8,
    gpu: str = "1",
    books_filter: set[str] | None = None,
    sync_hub: bool = False,
) -> dict[str, Any]:
    """Run closed-loop UP -> DOWN -> Monotonic UP shunting repair over local llama-server."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from pilot_translate_and_bt import LlamaServerContext
    from rosetta_hub_client import resolve_lang_meta

    lang_dir = ROOT / "data" / "languages" / iso
    fwd_gguf = run_dir / "checkpoints" / f"{iso}_fwd.gguf"
    if not fwd_gguf.exists():
        raise FileNotFoundError(f"Forward GGUF LoRA required for shunt-repair: {fwd_gguf}")

    meta = resolve_lang_meta(iso)
    lang_name = meta.get("name", iso)
    human_rows, lane1_sources, lane1_targets = load_spine_pairs(iso)
    fwd_ret = AQU2727Retriever(human_rows, key_field="source_en")
    ibm1 = StatisticalSubwordIBM1(n_iter=4).fit(lane1_sources, lane1_targets)
    research_glossary = ResearchGlossaryIndex(
        open_lex_path=lang_dir / "lexicon.tsv",
        research_glossary_path=lang_dir / "reference_only" / "research_glossary.tsv",
    )
    cloning_guard = Char4GramNonCloningGuard(
        guard_path=lang_dir / "reference_only" / "cloning_guard_sentences.txt",
        threshold=0.35,
    )
    grammar_notes = load_compact_grammar_notes(lang_dir)
    gap_auditor = EpistemicGapAuditor(lane1_sources, lang_dir / "lexicon.tsv", research_glossary)

    draft_rows = load_draft_bible(draft_path)
    row_by_vref = {r.get("vref"): r for r in draft_rows if r.get("vref")}
    temps = [0.0, 0.35, 0.65][:k_cands]
    round_logs: list[dict[str, Any]] = []

    with FastShuntBridge(lane1_sources, lane1_targets) as bridge, LlamaServerContext(
        fwd_gguf, port=port, parallel=parallel, gpu=gpu
    ) as srv:
        for rnd in range(1, rounds + 1):
            by_book: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in draft_rows:
                bk = (r.get("book") or r.get("vref", "").split(" ", 1)[0]).strip()
                if bk and (not books_filter or bk in books_filter):
                    by_book[bk].append(r)

            targets_all: list[tuple[dict[str, str], dict[str, Any]]] = []
            for bk, bk_rows in by_book.items():
                if not any(r.get("provenance") != "human_open_ebible" for r in bk_rows):
                    continue
                bp = audit_book(iso, bk, bk_rows, bridge, gap_auditor, cloning_guard)
                locks = bp["passage_locks"]
                for t in bp["remask_targets"]:
                    targets_all.append((locks, t))

            targets_all.sort(key=lambda pair: -pair[1]["priority"])
            batch_targets = targets_all[:max_per_round]
            if not batch_targets:
                print(f"[shunt-repair] Round {rnd}: 0 remaining remask targets.", flush=True)
                break

            # Generate K candidates per shunted verse on GPU
            jobs: list[tuple[str, str, float, int]] = []
            for locks, t in batch_targets:
                vr = t["vref"]
                row = row_by_vref[vr]
                sis = norm_nfc(row.get("source_sister") or row.get("source_swh") or "")
                prompt = build_shunt_repair_prompt(
                    t, sis, fwd_ret, ibm1, research_glossary, locks, iso, lang_name, grammar_notes
                )
                for ci, temp in enumerate(temps):
                    jobs.append((vr, prompt, temp, rnd * 1000 + ci))

            cands_by_vref: dict[str, list[str]] = defaultdict(list)
            with ThreadPoolExecutor(max_workers=parallel) as pool:
                futs = {
                    pool.submit(
                        srv.complete, p, stop=["</translation>", "\n"], max_tokens=190, temperature=tp, repeat_penalty=1.16, seed=sd
                    ): vr
                    for vr, p, tp, sd in jobs
                }
                for fut in as_completed(futs):
                    vr = futs[fut]
                    txt = norm_nfc(fut.result())
                    if txt and txt not in cands_by_vref[vr]:
                        cands_by_vref[vr].append(txt)

            # Monotonic UP Gate
            accepted = 0
            for locks, t in batch_targets:
                vr = t["vref"]
                cur_txt = t["current_draft"]
                cands = cands_by_vref.get(vr, [])
                if not cands:
                    continue
                scored = bridge.score_candidates(t["source_en"], [cur_txt] + cands)
                cur_sc = scored[0]
                req_locks = [x["expected_lock"] for x in t.get("term_lock_fixes", [])]

                best_cand = None
                best_sc = cur_sc
                for c_txt, c_sc in zip(cands, scored[1:]):
                    ok, _ = should_accept_repair(cur_sc, c_sc, c_txt, cloning_guard, required_locks=req_locks)
                    if ok and c_sc["combined"] > best_sc["combined"]:
                        best_cand = c_txt
                        best_sc = c_sc
                if best_cand is not None:
                    set_verse_target(row_by_vref[vr], iso, best_cand)
                    accepted += 1

            round_logs.append({"round": rnd, "targeted": len(batch_targets), "accepted": accepted})
            print(f"[shunt-repair] Round {rnd}/{rounds}: targeted={len(batch_targets)} accepted={accepted}", flush=True)

    out_jsonl = run_dir / "whole_bible_shunted.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in draft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Run final post-repair UP audit
    post_plan = run_audit_shunt(iso, out_jsonl, run_dir, books_filter=books_filter, sync_hub=sync_hub)
    summary = {
        "iso": iso,
        "rounds": round_logs,
        "output_jsonl": str(out_jsonl),
        "post_aggregate": post_plan["aggregate"],
    }
    (run_dir / "shunt_repair_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Section 6: CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Project Rosetta Macro Shunting Controller (audit-shunt & shunt-repair)"
    )
    ap.add_argument("--iso", required=True, help="Target ISO-639-3 code (e.g. mgh, kde, bjn, gju)")
    ap.add_argument(
        "--mode",
        choices=["audit-shunt", "shunt-repair"],
        default="audit-shunt",
        help="audit-shunt = fast CPU UP audit; shunt-repair = UP<->DOWN GPU loop",
    )
    ap.add_argument("--draft-jsonl", type=Path, default=None, help="Optional explicit draft JSONL path")
    ap.add_argument("--run-dir", type=Path, default=None, help="Optional run dir (default: runs/<iso>_pilot)")
    ap.add_argument("--books", default="", help="Optional comma-separated book codes (e.g. EXO,RUT)")
    ap.add_argument("--rounds", type=int, default=2, help="Shunt cycles for --mode shunt-repair")
    ap.add_argument("--max-per-round", type=int, default=400, help="Max verses repaired per round")
    ap.add_argument("--k-cands", type=int, default=3, help="Candidates per verse in shunt-repair")
    ap.add_argument("--port", type=int, default=18083)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--sync-hub", action="store_true", help="Log summary trace to ai.frontierrnd.com")
    args = ap.parse_args()

    iso = args.iso.strip().lower()
    run_dir = args.run_dir or (ROOT / "runs" / f"{iso}_pilot")
    run_dir.mkdir(parents=True, exist_ok=True)
    draft_path = discover_draft_path(iso, run_dir, args.draft_jsonl)
    books_filter = {b.strip().upper() for b in args.books.split(",") if b.strip()} or None

    if args.mode == "audit-shunt":
        run_audit_shunt(iso, draft_path, run_dir, books_filter=books_filter, sync_hub=args.sync_hub)
    else:
        run_shunt_repair(
            iso=iso,
            draft_path=draft_path,
            run_dir=run_dir,
            rounds=args.rounds,
            max_per_round=args.max_per_round,
            k_cands=args.k_cands,
            port=args.port,
            parallel=args.parallel,
            gpu=args.gpu,
            books_filter=books_filter,
            sync_hub=args.sync_hub,
        )


if __name__ == "__main__":
    main()
