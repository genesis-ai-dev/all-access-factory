#!/usr/bin/env python3
"""Pluggable Dual-Axis (FastIso Fidelity x FastNat Naturalness) Gate & Corpus Purity Auditor.

Directly bridges the ongoing Translation Naturalness Scoring Research (`FastNat` + Skelegrams
+ Multi-Script SCA Phonetic SLOR) into `all-access-factory` across three roles:
  1. Phase 1 Anchor-Purity Gate: detects cross-language/dialect contamination in scraped
     OPUS/Door43 corpora against a verified vernacular anchor (e.g. Wikipedia or open eBible).
  2. Phase 2 Pareto Reranker & Diagnostic Router: combines Axis 1 (FastIso) + Axis 2 (FastNat)
     and classifies escalations as FIDELITY_FAIL vs NATURALNESS_FAIL vs DUAL_FAIL.
  3. Phase 3 Aquilla QA Heatmap: emits per-verse dual-axis scores and review badges.

Set `--fastnat-metric` to swap in whichever winning metric/formula emerges from `fastnat_bench.py`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FASTNAT_PATH = Path(
    "/Users/ryderwishart/.gemini/antigravity/brain/b1ef080e-e3bd-4724-9941-98678ab26808/scratch/fastnat_bench.py"
)

# Default cross-genre naturalness metric until fastnat_bench.py crowns the final winner
DEFAULT_FASTNAT_METRIC = "fastnat_topic_free"


def load_fastnat_module(module_path: Path = DEFAULT_FASTNAT_PATH) -> Any:
    if not module_path.exists():
        raise FileNotFoundError(f"FastNat research module not found at {module_path}")
    spec = importlib.util.spec_from_file_location("fastnat_bench", str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fastnat_bench"] = mod
    spec.loader.exec_module(mod)
    return mod


class DualAxisScorer:
    """Wrapper unifying Axis 1 (FastIso fidelity) and Axis 2 (FastNat naturalness)."""

    def __init__(
        self,
        anchor_texts: Sequence[str],
        *,
        naturalness_metric: str = DEFAULT_FASTNAT_METRIC,
        include_phonetic: bool = False,
        fastnat_path: Path = DEFAULT_FASTNAT_PATH,
    ) -> None:
        self.mod = load_fastnat_module(fastnat_path)
        self.metric = naturalness_metric
        self.suite = self.mod.FastNatSuite(anchor_texts, include_phonetic=include_phonetic)

    def score_naturalness(self, text: str) -> dict[str, float]:
        return self.suite.score_all(text)

    def classify_verse(
        self,
        fastiso_z: float,
        fastnat_score: float,
        *,
        fidelity_thresh: float = -1.25,
        naturalness_thresh: float = -1.25,
    ) -> dict[str, Any]:
        fid_bad = fastiso_z < fidelity_thresh
        nat_bad = fastnat_score < naturalness_thresh
        if fid_bad and nat_bad:
            route = "DUAL_FAIL"
            badge = "RED"
        elif fid_bad:
            route = "FIDELITY_FAIL"
            badge = "RED"
        elif nat_bad:
            route = "NATURALNESS_FAIL"
            badge = "AMBER"
        else:
            route = "PASS"
            badge = "GREEN"
        return {
            "route": route,
            "badge": badge,
            "fastiso_z": round(fastiso_z, 4),
            "fastnat": round(fastnat_score, 4),
            "pareto_joint": round(0.55 * fastiso_z + 0.45 * fastnat_score, 4),
        }


def audit_bjn_purity(metric: str) -> None:
    """Demonstrate Phase 1 Anchor-Purity Gate on harvested `bjn` corpora:
    fit FastNat strictly on authentic Banjar Wikipedia + translatewiki, then score
    held-out authentic Banjar vs OPUS-NLLB (Minangkabau-contaminated) vs Door43 trial."""
    bjn_dir = ROOT / "data" / "languages" / "bjn"
    wiki_lines = [
        ln.strip() for ln in (bjn_dir / "seed_monolingual.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ][:98]  # first 98 lines are authentic bjn.wikipedia.org paragraphs

    par_rows = [
        json.loads(ln) for ln in (bjn_dir / "seed_parallel.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tw_lines = [r["target"] for r in par_rows if r["origin"] == "opus:translatewiki" and len(r["target"]) >= 25]
    nllb_lines = [r["target"] for r in par_rows if r["origin"] == "opus:NLLB" and len(r["target"]) >= 25][:300]
    d43_lines = [r["target"] for r in par_rows if r["origin"] == "door43" and len(r["target"]) >= 25][:300]

    # Split authentic anchor (Wikipedia + translatewiki) 80/20 to verify zero-leakage in-domain baseline
    anchor_all = wiki_lines + tw_lines[:600]
    fit_anchor = anchor_all[:int(len(anchor_all) * 0.8)]
    heldout_auth = anchor_all[int(len(anchor_all) * 0.8):]

    scorer = DualAxisScorer(fit_anchor, naturalness_metric=metric, include_phonetic=True)

    print(f"\n=== Phase 1 Anchor-Purity Audit on `bjn` (metric={metric}) ===")
    print(f"Fitted on {len(fit_anchor)} authentic Banjar anchor strings (Wikipedia + translatewiki)\n")
    print(f"{'Corpus Slice':35s} | {'N':>4s} | {'Mean':>7s} | {'Median':>7s} | {'SCA_SLOR':>8s} | {'Verdict'}")
    print("-" * 88)
    for label, texts in [
        ("Held-Out Authentic Banjar (Anchor)", heldout_auth),
        ("OPUS NLLB (Suspect Minangkabau)", nllb_lines),
        ("Door43 Trial Bible (Suspect Dialect)", d43_lines),
    ]:
        scores = [scorer.score_naturalness(t) for t in texts]
        vals = [s[metric] for s in scores]
        sca_vals = [s["sca_char_slor"] for s in scores]
        mean_v = statistics.mean(vals)
        med_v = statistics.median(vals)
        sca_m = statistics.mean(sca_vals)
        verdict = "CLEAN ANCHOR" if mean_v > -0.6 else ("CONTAMINATED / DRIFT!" if mean_v < -1.0 else "BORDERLINE")
        print(f"{label:35s} | {len(texts):4d} | {mean_v:7.3f} | {med_v:7.3f} | {sca_m:8.3f} | {verdict}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-bjn", action="store_true", help="Run live Phase 1 Anchor-Purity audit on bjn")
    ap.add_argument("--metric", default=DEFAULT_FASTNAT_METRIC)
    args = ap.parse_args()
    if args.audit_bjn:
        audit_bjn_purity(args.metric)
    else:
        print("Use --audit-bjn to run the live FastNat Anchor-Purity Gate demonstration.")


if __name__ == "__main__":
    main()
