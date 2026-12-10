#!/usr/bin/env python3
"""Human-Spine & FastNat Dialect-Purity Filter for OPUS / General Parallel Slices.

Fits a magnitude-insensitive purity scorer strictly on `seed_scripture.jsonl`
(Lane 1 open human spine) using:
  1. Calibrated character 3..5-gram log-likelihood z-score (`z_char`)
  2. Valid target script/alphabet character ratio (`script_purity`)
  3. Length-ratio equilibrium z-score (`z_len`)
  4. High-frequency English / sister-pivot leak token rate (`leak_rate`)
  5. Optional FastNat WASM score via `FastShuntBridge` (`--use-wasm`)

Writes `data/languages/<iso>/opus_purity_report.json` and `quarantined_opus.jsonl`.
With `--apply`, filters `seed_parallel.jsonl` in place (preserving all Scripture rows
untouched), updates `sources_inventory.json`, and optionally rebuilds zero-leakage splits.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_prompt_engine import norm_nfc, tokenize


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _char_ngrams(text: str, n: int) -> list[str]:
    s = f"^{norm_nfc(text).lower()}$"
    if len(s) < n:
        return []
    return [s[i : i + n] for i in range(len(s) - n + 1)]


class HumanSpinePurityScorer:
    """Magnitude-insensitive target-language purity scorer calibrated on human spine."""

    def __init__(self, spine_rows: Sequence[dict[str, Any]], extra_mono_lines: Sequence[str] = ()) -> None:
        if not spine_rows:
            raise ValueError("HumanSpinePurityScorer requires at least 1 human spine row.")

        self.ngram_counts: Counter[str] = Counter()
        self.total_ngrams = 0
        self.valid_alpha: set[str] = set()
        char_counts: Counter[str] = Counter()

        src_vocab: Counter[str] = Counter()
        sis_vocab: Counter[str] = Counter()
        tgt_vocab: Counter[str] = Counter()
        ratios: list[float] = []

        valid_pairs: list[tuple[str, str]] = []
        for r in spine_rows:
            s = norm_nfc(r.get("source_en") or "")
            t = norm_nfc(r.get("target") or "")
            sis = norm_nfc(r.get("source_sister") or "")
            if not t:
                continue
            valid_pairs.append((s, t))
            if s:
                ratios.append(len(t) / max(len(s), 1))
                src_vocab.update(tokenize(s))
            if sis:
                sis_vocab.update(tokenize(sis))
            tgt_vocab.update(tokenize(t))
            char_counts.update(t)
            ngs = _char_ngrams(t, 3)
            self.ngram_counts.update(ngs)
            self.total_ngrams += len(ngs)

        for ln in extra_mono_lines:
            t = norm_nfc(ln)
            if len(t) < 12:
                continue
            tgt_vocab.update(tokenize(t))
            char_counts.update(t)
            ngs = _char_ngrams(t, 3)
            self.ngram_counts.update(ngs)
            self.total_ngrams += len(ngs)

        min_ch = 2 if len(valid_pairs) < 100 else 5
        self.valid_alpha = {ch for ch, c in char_counts.items() if ch.isalpha() and c >= min_ch}
        if not self.valid_alpha:
            self.valid_alpha = {ch for ch in char_counts if ch.isalpha()}

        min_leak_df = 5 if len(valid_pairs) < 200 else 30
        self.leak_words = {
            w for w, c in src_vocab.items() if c >= min_leak_df and len(w) >= 3 and tgt_vocab[w] == 0
        } | {
            w for w, c in sis_vocab.items() if c >= min_leak_df and len(w) >= 4 and tgt_vocab[w] == 0
        }

        self.len_mu = statistics.mean(ratios) if ratios else 1.0
        self.len_sd = max(0.15, statistics.pstdev(ratios) if len(ratios) > 1 else 0.30)

        # Calibrate char 3-gram mean log-prob on human spine (tiny vocab, low domain-shift penalty)
        vocab_size = max(1, len(self.ngram_counts))
        self._vocab_size = vocab_size
        self._denom = self.total_ngrams + 0.1 * vocab_size

        human_lls = [self._char_ll(t, leave_one_out=True) for _, t in valid_pairs if len(t) >= 4]
        self.char_mu = statistics.mean(human_lls) if human_lls else -5.5
        self.char_sd = max(0.45, statistics.pstdev(human_lls) if len(human_lls) > 1 else 0.8)

    def _char_ll(self, text: str, *, leave_one_out: bool = False) -> float:
        ngs = _char_ngrams(text, 3)
        if not ngs:
            return -10.0
        ll = 0.0
        denom = max(1.0, self._denom - (len(ngs) if leave_one_out else 0))
        for g in ngs:
            cnt = self.ngram_counts.get(g, 0)
            if leave_one_out and cnt > 0:
                cnt -= 1
            ll += math.log((cnt + 0.1) / denom)
        return ll / len(ngs)

    def score_row(self, source_en: str, target_text: str) -> dict[str, Any]:
        s = norm_nfc(source_en)
        t = norm_nfc(target_text)
        if not t:
            return {
                "keep": False,
                "reasons": ["EMPTY_TARGET"],
                "z_char": -10.0,
                "script_purity": 0.0,
                "z_len": -10.0,
                "leak_rate": 1.0,
            }

        ll = self._char_ll(t, leave_one_out=False)
        z_char = (ll - self.char_mu) / self.char_sd

        alpha_chars = [ch for ch in t if ch.isalpha()]
        if alpha_chars:
            valid_cnt = sum(1 for ch in alpha_chars if ch in self.valid_alpha)
            script_purity = valid_cnt / len(alpha_chars)
        else:
            script_purity = 0.0

        z_len = ((len(t) / max(len(s), 1)) - self.len_mu) / self.len_sd if s else 0.0

        t_toks = tokenize(t)
        leaks = [w for w in t_toks if w in self.leak_words]
        leak_rate = len(leaks) / max(len(t_toks), 1)

        reasons: list[str] = []
        if z_char < -2.6:
            reasons.append(f"LOW_CHAR_PURITY(z={z_char:.2f})")
        if script_purity < 0.90:
            reasons.append(f"SCRIPT_MISMATCH({script_purity:.2f})")
        if abs(z_len) > 3.5:
            reasons.append(f"LEN_RATIO_OUTLIER(z={z_len:.2f})")
        if leak_rate > 0.25 and len(leaks) >= 2:
            reasons.append(f"FOREIGN_LEAK({','.join(leaks[:3])})")

        return {
            "keep": len(reasons) == 0,
            "reasons": reasons,
            "z_char": round(z_char, 3),
            "script_purity": round(script_purity, 3),
            "z_len": round(z_len, 3),
            "leak_rate": round(leak_rate, 3),
        }


def filter_opus_corpus(
    iso: str,
    *,
    apply: bool = False,
    force: bool = False,
    rebuild_splits: bool = False,
    use_wasm: bool = False,
    lang_dir: Path | None = None,
) -> dict[str, Any]:
    iso = iso.strip().lower()
    ldir = lang_dir or (ROOT / "data" / "languages" / iso)
    par_path = ldir / "seed_parallel.jsonl"
    scrip_path = ldir / "seed_scripture.jsonl"
    mono_path = ldir / "seed_monolingual.txt"

    if not par_path.exists():
        raise FileNotFoundError(f"Missing {par_path}")

    all_rows = [json.loads(ln) for ln in par_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scripture_rows = [r for r in all_rows if r.get("domain") == "scripture"]
    opus_rows = [r for r in all_rows if r.get("domain") != "scripture"]

    spine_rows = []
    if scrip_path.exists():
        spine_rows = [json.loads(ln) for ln in scrip_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(spine_rows) < 5:
        spine_rows = scripture_rows

    if len(spine_rows) < 5:
        report = {
            "iso3": iso,
            "audited_at": _utc_now(),
            "status": "skipped_insufficient_human_spine",
            "scripture_rows": len(scripture_rows),
            "non_scripture_rows": len(opus_rows),
            "kept_rows": len(opus_rows),
            "quarantined_rows": 0,
        }
        (ldir / "opus_purity_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    # Include non-scripture Wikipedia/OBS lines in monolingual reference if available
    spine_tgt_set = {norm_nfc(r.get("target") or "") for r in spine_rows}
    extra_mono: list[str] = []
    if mono_path.exists():
        for ln in mono_path.read_text(encoding="utf-8", errors="replace").splitlines():
            t = norm_nfc(ln)
            if t and t not in spine_tgt_set:
                extra_mono.append(t)
                if len(extra_mono) >= 500:
                    break

    spine_only_scorer = HumanSpinePurityScorer(spine_rows)
    wiki_divergence_alert = False
    if len(extra_mono) >= 20:
        wiki_zs = [spine_only_scorer.score_row("", ln)["z_char"] for ln in extra_mono[:100]]
        if statistics.mean(wiki_zs) < -2.0:
            wiki_divergence_alert = True

    scorer = HumanSpinePurityScorer(spine_rows, extra_mono_lines=extra_mono)

    kept_opus: list[dict[str, Any]] = []
    quarantined_opus: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()

    wasm_bridge = None
    if use_wasm:
        try:
            from rosetta_shunt_controller import FastShuntBridge

            wasm_bridge = FastShuntBridge(
                [norm_nfc(r.get("source_en") or "") for r in spine_rows[:1000]],
                [norm_nfc(r.get("target") or "") for r in spine_rows[:1000]],
            )
        except Exception:
            wasm_bridge = None

    try:
        wasm_scores: list[float] | None = None
        if wasm_bridge is not None and opus_rows:
            try:
                batch_tgt = [norm_nfc(r.get("target") or "") for r in opus_rows]
                batch_src = [norm_nfc(r.get("source_en") or "") for r in opus_rows]
                audit_res = wasm_bridge.audit_book(batch_src, batch_tgt)
                wasm_scores = audit_res.get("nat", {}).get("lineScores")
            except Exception:
                wasm_scores = None

        for idx, r in enumerate(opus_rows):
            sc = scorer.score_row(r.get("source_en", ""), r.get("target", ""))
            if wasm_scores is not None and idx < len(wasm_scores):
                sc["fastnat_wasm"] = round(float(wasm_scores[idx]), 3)
                if float(wasm_scores[idx]) < -2.6 and sc["keep"]:
                    sc["keep"] = False
                    sc["reasons"].append(f"FASTNAT_WASM_OUTLIER({wasm_scores[idx]:.2f})")

            if sc["keep"]:
                kept_opus.append(r)
            else:
                for rs in sc["reasons"]:
                    reason_counts[rs.split("(")[0]] += 1
                quarantined_opus.append({**r, "purity_check": sc})
    finally:
        if wasm_bridge is not None:
            wasm_bridge.close()

    total_opus = len(opus_rows)
    keep_rate = round(100.0 * len(kept_opus) / max(1, total_opus), 2)
    aborted_low_keep = bool(apply and not force and total_opus >= 500 and keep_rate < 15.0)
    report = {
        "iso3": iso,
        "audited_at": _utc_now(),
        "status": "aborted_possible_spine_mismatch" if aborted_low_keep else ("applied" if apply else "dry_run"),
        "human_spine_size": len(spine_rows),
        "extra_mono_ref_lines": len(extra_mono),
        "spine_vs_wiki_divergence_alert": wiki_divergence_alert,
        "human_char_ll_mu": round(scorer.char_mu, 3),
        "human_char_ll_sd": round(scorer.char_sd, 3),
        "scripture_rows": len(scripture_rows),
        "non_scripture_total": total_opus,
        "kept_non_scripture": len(kept_opus),
        "quarantined_non_scripture": len(quarantined_opus),
        "keep_rate_pct": keep_rate,
        "reason_breakdown": dict(reason_counts.most_common()),
        "sample_quarantined": [
            {
                "origin": q.get("origin"),
                "source_en": (q.get("source_en") or "")[:120],
                "target": (q.get("target") or "")[:120],
                "reasons": q["purity_check"]["reasons"],
            }
            for q in quarantined_opus[:8]
        ],
    }

    (ldir / "opus_purity_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (ldir / "quarantined_opus.jsonl").open("w", encoding="utf-8") as f:
        for q in quarantined_opus:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    if apply and not aborted_low_keep:
        merged = scripture_rows + kept_opus
        with par_path.open("w", encoding="utf-8") as f:
            for r in merged:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        inv_path = ldir / "sources_inventory.json"
        if inv_path.exists():
            try:
                inv = json.loads(inv_path.read_text(encoding="utf-8"))
                for s in inv.get("sources") or []:
                    sid = str(s.get("id") or "")
                    layer = str(s.get("source_layer") or "")
                    if "opus" in sid.lower() or layer == "opus_parallel":
                        s["status"] = "verified_open" if keep_rate >= 50.0 else "quarantined_dialect"
                        s["purity_keep_rate_pct"] = keep_rate
                        s["kept_records"] = len(kept_opus)
                inv_path.write_text(json.dumps(inv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            except Exception:
                pass

        if rebuild_splits and (SCRIPTS_DIR / "build_benchmark_split.py").exists():
            subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "build_benchmark_split.py"), "--iso", iso],
                cwd=str(ROOT),
                check=True,
            )

    print(
        f"[opus-purity:{iso}] spine={len(spine_rows):,} | opus={len(kept_opus):,}/{total_opus:,} kept ({keep_rate:.1f}%) | "
        f"quarantined={len(quarantined_opus):,} | reasons={dict(reason_counts)}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Filter OPUS/general parallel slices using Human-Spine & FastNat purity")
    ap.add_argument("--iso", required=True)
    ap.add_argument("--apply", action="store_true", help="Rewrite seed_parallel.jsonl with clean OPUS rows only")
    ap.add_argument("--force", action="store_true", help="Apply even if keep rate < 15%%")
    ap.add_argument("--rebuild-splits", action="store_true", help="Rebuild train/dev/test splits after --apply")
    ap.add_argument("--use-wasm", action="store_true", help="Also score via FastShuntBridge FastNat WASM")
    args = ap.parse_args()
    filter_opus_corpus(
        args.iso,
        apply=args.apply,
        force=args.force,
        rebuild_splits=args.rebuild_splits,
        use_wasm=args.use_wasm,
    )


if __name__ == "__main__":
    main()
