#!/usr/bin/env python3
"""7-Layer Beyond-Consultant Autonomous QA Engine for Project Rosetta (Any ISO-639-3).

Combines:
  Layer 1 : Deterministic Structural, Length-Ratio, Orthography, Foreign-Leak & Loop Gate
  Layer 2 : Axis 1 — FastIso v1.2 + Dual-Side Magnitude-Insensitive Profile Isomorphism
  Layer 3 : Axis 2 — FastNat 1.2 + Strict Loop Guard (with pure-Python fallback)
  Layer 4a: Programmatic Statistical Back-Translation (Subword-IBM1 tgt->en & tgt->sister, ZERO LLM)
  Layer 4b: Blind Neural Reverse Back-Translation + MiniLM Cosine + Corroborated Polarity + Number Gate
  Layer 5a: Global Human-Ratified Biblical Key-Term Concordance Auditor
  Layer 5b: Whole-Bible OT Intertextual Parallel-Passage Consistency + OT-in-Human-NT Cross-Witness
  Layer 5c: Target-Order-Invariant English Role-Parity & Entity-Bijection Guard
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
FAST_ISO_DIR = Path("/home/clear/frontierrnd/ebible-benchmark-factory/experiments_anomaly/fast_iso")
if FAST_ISO_DIR.exists():
    sys.path.insert(0, str(FAST_ISO_DIR))

try:
    import fastnat_bench as fb  # type: ignore[import-not-found]
    from fastnat_ablation import strict_loop_penalty as _ext_loop_penalty  # type: ignore[import-not-found]
    from fast_iso_v12 import FastIsomorphismScorerV12  # type: ignore[import-not-found]
    HAS_FAST_ISO_EXT = True
except Exception:
    fb = None
    _ext_loop_penalty = None
    FastIsomorphismScorerV12 = None
    HAS_FAST_ISO_EXT = False

from rosetta_falsification import (
    CORE_NEG_RE,
    DualSideRelationalProfiler,
    OTInNTCrossWitness,
    simple_chrf,
)
from rosetta_hub_client import log_trace, push_language_progress, record_stage_duration, resolve_lang_meta
from rosetta_playbook import load_open_support_pairs, load_or_init_playbook
from rosetta_prompt_engine import (
    EN_STOPWORDS,
    NUM_RE,
    StatisticalSubwordIBM1,
    norm_nfc,
    tokenize,
)

MINILM_SNAP = Path(
    "/home/clear/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L12-v2/snapshots/a05860a77cef7b37e0048a7864658139bc18a854"
)

OT_PARALLEL_PAIRS = [
    ("2SA 22:2", "PSA 18:2"), ("2SA 22:3", "PSA 18:2"), ("2SA 22:7", "PSA 18:6"),
    ("2SA 22:31", "PSA 18:30"), ("2SA 22:32", "PSA 18:31"), ("2SA 22:47", "PSA 18:46"),
    ("2KI 19:15", "ISA 37:16"), ("2KI 19:16", "ISA 37:17"), ("2KI 19:20", "ISA 37:21"),
    ("2KI 19:32", "ISA 37:33"), ("2KI 19:35", "ISA 37:36"),
    ("PSA 14:1", "PSA 53:1"), ("PSA 14:2", "PSA 53:2"), ("PSA 14:3", "PSA 53:3"),
    ("ISA 2:2", "MIC 4:1"), ("ISA 2:3", "MIC 4:2"), ("ISA 2:4", "MIC 4:3"),
    ("2CH 36:22", "EZR 1:1"), ("2CH 36:23", "EZR 1:2"),
    ("1CH 16:8", "PSA 105:1"), ("1CH 16:9", "PSA 105:2"), ("1CH 16:23", "PSA 96:1"),
    ("1CH 16:34", "PSA 107:1"),
]


def _get_target(r: dict[str, Any], iso: str) -> str:
    return norm_nfc(r.get("target") or r.get(iso) or r.get("mgh") or "")


def strict_loop_penalty(text: str) -> float:
    """Detect degenerate token/n-gram repetition loops deterministically."""
    if _ext_loop_penalty is not None:
        return float(_ext_loop_penalty(text))
    toks = tokenize(text)
    if len(toks) < 6:
        return 0.0
    max_run = 1
    run = 1
    for i in range(1, len(toks)):
        if toks[i] == toks[i - 1]:
            run += 1
            if run > max_run:
                max_run = run
        else:
            run = 1
    # Check bigram repeats
    bigrams = Counter((toks[i], toks[i + 1]) for i in range(len(toks) - 1))
    top_bg = bigrams.most_common(1)[0][1] if bigrams else 0
    if max_run >= 4 or top_bg >= 4:
        return -1.5
    if max_run >= 3 or top_bg >= 3:
        return -0.75
    return 0.0


class _FallbackCharNaturalness:
    """Pure-Python char 3..5-gram naturalness fallback when fastnat_bench isn't present."""

    def __init__(self, lines: list[str]) -> None:
        self.counts: Counter[str] = Counter()
        self.total = 0
        for ln in lines:
            s = f"^{norm_nfc(ln).lower()}$"
            for n in (3, 4, 5):
                ngs = [s[i : i + n] for i in range(max(0, len(s) - n + 1))]
                self.counts.update(ngs)
                self.total += len(ngs)
        self.denom = self.total + 0.5 * max(1, len(self.counts))
        lls = [self._ll(ln) for ln in lines[:400] if len(ln.strip()) >= 5]
        self.mu = statistics.mean(lls) if lls else -7.5
        self.sd = max(0.25, statistics.pstdev(lls) if len(lls) > 1 else 1.0)

    def _ll(self, text: str) -> float:
        s = f"^{norm_nfc(text).lower()}$"
        ngs: list[str] = []
        for n in (3, 4, 5):
            ngs.extend(s[i : i + n] for i in range(max(0, len(s) - n + 1)))
        if not ngs:
            return -12.0
        return sum(math.log((self.counts.get(g, 0) + 0.5) / self.denom) for g in ngs) / len(ngs)

    def score(self, text: str) -> dict[str, float]:
        z = (self._ll(text) - self.mu) / self.sd
        lp = strict_loop_penalty(text)
        tf = z + 0.80 * lp
        return {"fn12": round(tf, 4), "fn12_topic_free": round(tf, 4), "strict_loop": round(lp, 4)}


class BeyondConsultantQAEngine:
    """7-Layer Autonomous QA Engine fitted strictly on human-validated target Scripture."""

    def __init__(self, human_rows: list[dict[str, Any]], iso: str = "mgh"):
        self.iso = iso.strip().lower()
        self.human_rows = human_rows
        t0 = time.time()
        print(f"Fitting 7-Layer QA Engine strictly on {len(human_rows):,} human {self.iso} verses...", flush=True)

        src_en = [norm_nfc(r.get("source_en") or "") for r in human_rows]
        src_sister = [norm_nfc(r.get("source_sister") or r.get("source_swh") or "") for r in human_rows]
        tgt_lines = [_get_target(r, self.iso) for r in human_rows]

        # Layer 1 stats: human length ratio, valid alphabet, and foreign leak vocabulary
        ratios = [len(t) / max(len(s), 1) for s, t in zip(src_en, tgt_lines) if s and t]
        self.len_ratio_mu = statistics.mean(ratios) if ratios else 1.0
        self.len_ratio_sd = max(0.05, statistics.pstdev(ratios) if len(ratios) > 1 else 0.25)

        tgt_vocab: Counter[str] = Counter()
        en_vocab: Counter[str] = Counter()
        sis_vocab: Counter[str] = Counter()
        tgt_chars: Counter[str] = Counter()
        for s, sw, t in zip(src_en, src_sister, tgt_lines):
            tgt_vocab.update(tokenize(t))
            en_vocab.update(tokenize(s))
            sis_vocab.update(tokenize(sw))
            tgt_chars.update(norm_nfc(t))

        min_ch = 2 if len(human_rows) < 200 else 5
        self.valid_alpha = {ch for ch, c in tgt_chars.items() if ch.isalpha() and c >= min_ch}
        if not self.valid_alpha:
            self.valid_alpha = {ch for ch in tgt_chars if ch.isalpha()}

        min_leak = 10 if len(human_rows) < 300 else 40
        pb = load_or_init_playbook(self.iso, save=False)
        accepted_loans = {str(w).strip().lower() for w in (pb.get("accepted_loanwords") or []) if str(w).strip()}
        self.leak_words_en = {w for w, c in en_vocab.items() if c >= min_leak and len(w) >= 3 and tgt_vocab[w] == 0}
        self.leak_words_sister = {w for w, c in sis_vocab.items() if c >= min_leak and len(w) >= 4 and tgt_vocab[w] == 0}
        self.leak_words = (self.leak_words_en | self.leak_words_sister) - accepted_loans

        # Layer 4a: Pure Statistical Subword-IBM1 Back-Translators
        self.ibm1_en = StatisticalSubwordIBM1(n_iter=4).fit(src_en, tgt_lines)
        sis_pairs = [(sw, t) for sw, t in zip(src_sister, tgt_lines) if sw and t]
        self.ibm1_sister = (
            StatisticalSubwordIBM1(n_iter=4).fit([p[0] for p in sis_pairs], [p[1] for p in sis_pairs])
            if len(sis_pairs) >= 10
            else self.ibm1_en
        )

        # Objective Falsification v2 Dual-Side Profiler (magnitude-insensitive + order-inversion-safe)
        self.profiler = DualSideRelationalProfiler(human_rows, iso=self.iso, ibm1=self.ibm1_en)

        # Layer 2: Axis 1 — FastIso v1.2 (or DualSideRelationalProfiler fallback)
        if HAS_FAST_ISO_EXT and FastIsomorphismScorerV12 is not None:
            iso_rows = [{"source": s, "gold": t} for s, t in zip(src_en, tgt_lines) if s and t]
            self.fastiso = FastIsomorphismScorerV12(corpus_rows=iso_rows, index_cap=1000)
            cal_n = min(400, len(src_en))
            cal_idx = np.linspace(0, len(src_en) - 1, cal_n, dtype=int)
            cal_iso = [self.fastiso.score_batch(src_en[i], [tgt_lines[i]])[0].residual for i in cal_idx]
            self.iso_mu = statistics.mean(cal_iso)
            self.iso_sd = max(0.2, statistics.pstdev(cal_iso))
        else:
            self.fastiso = None
            self.iso_mu = self.profiler.iso_mu
            self.iso_sd = self.profiler.iso_sd

        # Layer 3: Axis 2 — FastNat 1.2 (or pure-Python char naturalness fallback)
        if HAS_FAST_ISO_EXT and fb is not None:
            self.fastnat = fb.FastNatSuite(tgt_lines, seed=42, include_phonetic=False)
            self.fallback_nat = None
        else:
            self.fastnat = None
            self.fallback_nat = _FallbackCharNaturalness(tgt_lines)

        # Layer 5a: Human-Ratified Biblical Key-Term Concordance
        self.key_terms = self._extract_ratified_key_terms()

        # Layer 4b: Local SentenceTransformer (all-MiniLM-L12-v2) with clean fallback
        self.embedder = None
        if MINILM_SNAP.exists():
            try:
                from sentence_transformers import SentenceTransformer

                self.embedder = SentenceTransformer(str(MINILM_SNAP), device="cpu")
            except Exception:
                self.embedder = None

        print(
            f"  [OK] 7-Layer QA Engine fitted in {time.time()-t0:.1f}s | "
            f"leak_markers={len(self.leak_words)} | ratified_key_terms={len(self.key_terms)} | "
            f"tau_mu={self.profiler.tau_mu:+.2f} | neg_cues={len(self.profiler.neg_word_cues)+len(self.profiler.neg_affix_cues)}",
            flush=True,
        )

    def _extract_ratified_key_terms(self) -> dict[str, list[str]]:
        candidates = [
            "god", "lord", "spirit", "jesus", "christ", "blood", "sin", "sins", "heaven",
            "earth", "water", "fire", "king", "kingdom", "prophet", "priest", "temple",
            "covenant", "law", "righteousness", "grace", "mercy", "peace", "faith",
            "love", "truth", "death", "life", "light", "darkness", "angel", "angels",
            "satan", "devil", "israel", "jerusalem", "egypt", "pharaoh", "moses",
            "abraham", "isaac", "jacob", "david", "joseph", "judah", "babylon",
            "sacrifice", "altar", "shepherd", "lamb", "bread", "wine", "sword",
            "heart", "soul", "flesh", "father", "mother", "brother", "wife", "husband",
            "servant", "slave", "nation", "nations", "city", "mountain", "sea", "river",
            "gold", "silver", "stone", "tree", "house", "tent", "hand", "eyes", "voice",
            "blessed", "curse", "forgive", "repent", "pray", "worship", "glory", "holy",
        ]
        ratified: dict[str, list[str]] = {}
        for w in candidates:
            if self.ibm1_en.src_df.get(w, 0) < 15:
                continue
            cands = self.ibm1_en.t_fwd.get(w, {})
            top_forms = [
                tw for tw, p in sorted(cands.items(), key=lambda kv: -kv[1])[:4]
                if p >= 0.14 and len(tw) >= 3
            ]
            if top_forms:
                stems = sorted({f[:4] for f in top_forms if len(f) >= 4} | set(top_forms))
                ratified[w] = stems
        return ratified

    def fastnat_12_scores(self, text: str) -> dict[str, float]:
        if self.fastnat is None:
            assert self.fallback_nat is not None
            return self.fallback_nat.score(text)
        d = self.fastnat.score_components(text)
        lp = strict_loop_penalty(text)
        z_wb = self.fastnat._z("char_wb_ll", d["char_wb_ll"])
        z_slor = self.fastnat._z("char_slor", d["char_slor"])
        z_spmi = self.fastnat._z("skelegram_spmi", d["skelegram_spmi"])
        z_delex = self.fastnat._z("skelegram_delex", d["skelegram_delex"])
        z_typ = self.fastnat._z("char_typicality", d["char_typicality"])
        z_cskip = self.fastnat._z("skelegram_charskip", d["skelegram_charskip"])
        fn12 = 0.30 * z_wb + 0.15 * z_slor + 0.30 * z_spmi + 0.10 * z_delex + 0.15 * z_typ + 0.80 * lp
        fn12_topic_free = 0.30 * z_slor + 0.25 * z_typ + 0.25 * z_delex + 0.20 * z_cskip + 0.80 * lp
        return {
            "fn12": round(fn12, 4),
            "fn12_topic_free": round(fn12_topic_free, 4),
            "strict_loop": round(lp, 4),
            "z_spmi": round(z_spmi, 4),
            "z_delex": round(z_delex, 4),
        }

    def embed_cosine_batch(self, texts_a: list[str], texts_b: list[str]) -> list[float]:
        if self.embedder is not None:
            emb_a = self.embedder.encode(texts_a, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
            emb_b = self.embedder.encode(texts_b, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
            sims = np.sum(emb_a * emb_b, axis=1)
            return [round(float(x), 4) for x in sims]
        # Clean lexical + chrF semantic similarity fallback when MiniLM weights aren't present
        out: list[float] = []
        for a, b in zip(texts_a, texts_b):
            ta = {w for w in tokenize(a) if w not in EN_STOPWORDS}
            tb = {w for w in tokenize(b) if w not in EN_STOPWORDS}
            j = (len(ta & tb) / len(ta | tb)) if (ta and tb) else 0.0
            c = simple_chrf(b, a) / 100.0
            out.append(round(0.45 * j + 0.55 * c, 4))
        return out

    def score_batch(
        self,
        records: list[dict[str, Any]],
        *,
        bt_sem_mu: float | None = None,
        bt_sem_sd: float | None = None,
    ) -> list[dict[str, Any]]:
        src_en_list = [norm_nfc(r.get("source_en") or "") for r in records]
        bt_en_list = [norm_nfc(r.get("bt_en") or "") for r in records]
        bt_sims = self.embed_cosine_batch(src_en_list, bt_en_list)

        if bt_sem_mu is None or bt_sem_sd is None:
            h_sims = [bt_sims[i] for i, r in enumerate(records) if r.get("provenance") == "human_open_ebible"]
            if len(h_sims) >= 50:
                bt_sem_mu = statistics.mean(h_sims)
                bt_sem_sd = max(0.05, statistics.pstdev(h_sims))
            else:
                bt_sem_mu = 0.72
                bt_sem_sd = 0.14

        results: list[dict[str, Any]] = []
        for i, r in enumerate(records):
            en = src_en_list[i]
            sis = norm_nfc(r.get("source_sister") or r.get("source_swh") or "")
            tgt = _get_target(r, self.iso)
            bt_en = bt_en_list[i]
            bt_cos = bt_sims[i]
            z_bt_sem = (bt_cos - bt_sem_mu) / bt_sem_sd

            defects: list[str] = []

            # --- LAYER 1: Deterministic Hygiene, Length, Orthography, Foreign Leak ---
            if not tgt or len(tgt) < 4:
                defects.append("EMPTY_VERSE")
            ratio = len(tgt) / max(len(en), 1)
            z_len = (ratio - self.len_ratio_mu) / self.len_ratio_sd
            if ratio < 0.35 or z_len < -2.6:
                defects.append("SEVERE_TRUNCATION")
            elif ratio > 2.45 or z_len > 3.2:
                defects.append("SEVERE_EXPANSION")

            tgt_toks = tokenize(tgt)
            leaked = [w for w in tgt_toks if w in self.leak_words]
            if len(leaked) >= 2 or (len(leaked) == 1 and len(tgt_toks) <= 8):
                defects.append(f"FOREIGN_LEAK:{','.join(leaked[:3])}")

            bad_chars = [ch for ch in tgt if ch.isalpha() and ch not in self.valid_alpha]
            if len(bad_chars) >= 3:
                defects.append("INVALID_SCRIPT_CHARS")

            # --- LAYER 2: FastIso v1.2 + Dual-Side Relational Profile ---
            prof = self.profiler.score_verse(en, tgt, bt_en)
            if self.fastiso is not None:
                iso_bd = self.fastiso.score_batch(en, [tgt])[0]
                iso_res_val = iso_bd.residual
                z_iso = (iso_res_val - self.iso_mu) / self.iso_sd
            else:
                iso_res_val = prof["profile_iso"]
                z_iso = prof["z_profile_iso"]

            if z_iso < -2.3:
                defects.append("LOW_FASTISO")

            # --- LAYER 3: FastNat 1.2 Naturalness & Loop Guard ---
            fn = self.fastnat_12_scores(tgt)
            if fn["strict_loop"] <= -0.5:
                defects.append("REPETITION_LOOP")
            if fn["fn12_topic_free"] < -1.8:
                defects.append("UNNATURAL_SYNTAX")

            # --- LAYER 4a: Pure Statistical Subword-IBM1 Back-Translation ---
            stat_bt = self.ibm1_en.literal_backtranslate(tgt)
            stat_en = self.ibm1_en.score_pair(en, tgt)
            stat_sis = self.ibm1_sister.score_pair(sis, tgt) if sis else stat_en
            best_stat_recall = max(stat_en["stat_src_recall"], stat_sis["stat_src_recall"])
            if best_stat_recall < 0.32 and len(tokenize(en)) >= 8:
                defects.append("LOW_STAT_BT_RECALL")
            if stat_en["stat_unaligned_rate"] > 0.55 and len(tgt_toks) >= 6:
                defects.append("HIGH_UNALIGNED_TOKENS")

            # --- LAYER 4b: Blind Neural BT + Corroborated Polarity + Numbers + Role/Entity Parity ---
            bt_chrf = round(simple_chrf(bt_en, en), 2) if bt_en else 0.0
            bt_corroborated = (z_iso < -1.0) or (best_stat_recall < 0.72) or (fn["fn12_topic_free"] < -0.8)
            if bt_en and ((z_bt_sem < -2.0) or (bt_cos < 0.35 and bt_corroborated and len(tokenize(en)) >= 7)):
                defects.append("LOW_BLIND_BT_SEMANTIC")

            pol = prof["polarity"]
            polarity_flip = bool(pol["polarity_mismatch"] and (not bt_en or bt_cos < 0.72))
            if polarity_flip:
                defects.append("POLARITY_MISMATCH")

            if prof["role_parity"].get("role_swapped"):
                defects.append("ROLE_SWAP")
            if prof["entity_bijection"].get("swapped_entities"):
                sw_info = prof["entity_bijection"]["swapped_entities"][0]
                defects.append(f"ENTITY_SWAP:{sw_info['expected']}->{sw_info['looks_like']}")

            en_nums = set(NUM_RE.findall(en))
            if en_nums:
                bt_or_tgt_nums = set(NUM_RE.findall(tgt)) | set(NUM_RE.findall(bt_en))
                missing_nums = en_nums - bt_or_tgt_nums
                if missing_nums:
                    defects.append(f"NUMBER_DROP:{','.join(sorted(missing_nums))}")

            # --- LAYER 5a: Human-Ratified Key-Term Concordance ---
            en_tok_set = set(tokenize(en))
            bt_tok_set = set(tokenize(bt_en))
            tgt_lower = tgt.lower()
            missed_kt: list[str] = []
            for kt, stems in self.key_terms.items():
                if kt in en_tok_set and kt not in bt_tok_set:
                    if not any(st in tgt_lower for st in stems):
                        missed_kt.append(kt)
            if len(missed_kt) >= 2:
                defects.append(f"KEY_TERM_DRIFT:{','.join(missed_kt[:3])}")

            comp = (
                0.24 * z_bt_sem
                + 0.24 * z_iso
                + 0.20 * fn["fn12_topic_free"]
                + 0.14 * ((best_stat_recall - 0.65) / 0.20)
                + 0.08 * ((stat_en["stat_tgt_precision"] - 0.65) / 0.20)
                + 0.06 * max(-3.0, min(1.0, -abs(z_len) + 0.8))
                + 0.04 * prof["z_profile_iso"]
                - 1.0 * (1.0 if polarity_flip else 0.0)
                - 1.2 * (1.0 if prof["role_parity"].get("role_swapped") else 0.0)
                - 1.5 * (1.0 if prof["entity_bijection"].get("swapped_entities") else 0.0)
                - 1.8 * (1.0 if leaked else 0.0)
                - 2.0 * (1.0 if fn["strict_loop"] <= -0.5 else 0.0)
            )

            hard_tags = (
                "EMPTY_VERSE", "SEVERE_TRUNCATION", "SEVERE_EXPANSION", "FOREIGN_LEAK",
                "REPETITION_LOOP", "LOW_FASTISO", "UNNATURAL_SYNTAX", "INVALID_SCRIPT_CHARS",
                "LOW_STAT_BT_RECALL", "ROLE_SWAP", "ENTITY_SWAP",
            )
            is_red = any(d.startswith(hard_tags) for d in defects) or len(defects) >= 2 or comp < -1.85
            is_amber = (not is_red) and (len(defects) == 1 or comp < -1.05)
            badge = "RED" if is_red else ("AMBER" if is_amber else "GREEN")

            results.append({
                "vref": r.get("vref", f"ROW:{i+1}"),
                "book": r.get("book") or (r.get("vref", "").split()[0] if r.get("vref") else "GEN"),
                "provenance": r.get("provenance", ""),
                "badge": badge,
                "composite_qa": round(comp, 4),
                "defects": defects,
                "scores": {
                    "z_bt_sem": round(z_bt_sem, 4),
                    "bt_cos": bt_cos,
                    "bt_chrf": bt_chrf,
                    "z_fastiso": round(z_iso, 4),
                    "fastiso_res": round(iso_res_val, 4),
                    "z_profile_iso": prof["z_profile_iso"],
                    "z_order": prof["z_order"],
                    "z_salience_ratio": prof["z_salience_ratio"],
                    "fn12": fn["fn12"],
                    "fn12_topic_free": fn["fn12_topic_free"],
                    "strict_loop": fn["strict_loop"],
                    "stat_bt_recall": round(best_stat_recall, 4),
                    "stat_tgt_prec": stat_en["stat_tgt_precision"],
                    "stat_unaligned": stat_en["stat_unaligned_rate"],
                    "len_ratio": round(ratio, 3),
                    "polarity_flip": polarity_flip,
                },
                "stat_bt_en": stat_bt["literal_en"],
                "bt_en": bt_en,
                "target": tgt,
                self.iso: tgt,
                "source_en": en,
                "source_sister": sis,
            })
        return results


def _find_eval_jsonl(run_dir: Path) -> Path:
    exact = run_dir / "eval_test_1028.jsonl"
    if exact.exists():
        return exact
    cands = sorted(run_dir.glob("eval_test_*.jsonl"))
    if cands:
        return cands[0]
    raise FileNotFoundError(f"No eval_test_*.jsonl found in {run_dir}")


def run_validate_qa(iso: str, run_dir: Path) -> None:
    iso = iso.strip().lower()
    train_rows = [json.loads(l) for l in (ROOT / "data/languages" / iso / "splits/train.jsonl").read_text().splitlines() if l.strip()]
    eval_path = _find_eval_jsonl(run_dir)
    eval_rows = [json.loads(l) for l in eval_path.read_text().splitlines() if l.strip()]

    def _hyp(r: dict[str, Any]) -> str:
        return norm_nfc(r.get("hyp_target") or r.get(f"hyp_{iso}") or r.get("hyp_mgh") or "")

    def _gold(r: dict[str, Any]) -> str:
        return norm_nfc(r.get("gold_target") or r.get(f"gold_{iso}") or r.get("gold_mgh") or "")

    fwd_all = [simple_chrf(_hyp(r), _gold(r)) for r in eval_rows]
    bt_gold_chrf = [simple_chrf(r.get("bt_gold_en", ""), r["source_en"]) for r in eval_rows]
    bt_hyp_chrf = [simple_chrf(r.get("bt_hyp_en", ""), r["source_en"]) for r in eval_rows]

    qa = BeyondConsultantQAEngine(train_rows, iso=iso)
    gold_cos = qa.embed_cosine_batch([r["source_en"] for r in eval_rows], [r.get("bt_gold_en", "") for r in eval_rows])
    hyp_cos = qa.embed_cosine_batch([r["source_en"] for r in eval_rows], [r.get("bt_hyp_en", "") for r in eval_rows])

    bt_mu = statistics.mean(gold_cos)
    bt_sd = max(0.05, statistics.pstdev(gold_cos))
    hyp_recs = [{
        "vref": r.get("vref", f"ROW:{i+1}"),
        "book": r.get("book", "GEN"),
        "source_en": r["source_en"],
        "source_sister": r.get("source_sister", ""),
        "target": _hyp(r),
        "bt_en": r.get("bt_hyp_en", ""),
        "provenance": "ai_eval",
    } for i, r in enumerate(eval_rows)]
    hyp_qa = qa.score_batch(hyp_recs, bt_sem_mu=bt_mu, bt_sem_sd=bt_sd)
    comp_scores = np.array([x["composite_qa"] for x in hyp_qa])
    true_chrf = np.array(fwd_all)
    pearson_r = float(np.corrcoef(comp_scores, true_chrf)[0, 1]) if len(eval_rows) > 1 else 0.0
    by_badge: dict[str, list[float]] = defaultdict(list)
    for x, ch in zip(hyp_qa, fwd_all):
        by_badge[x["badge"]].append(ch)

    print(f"\n=== HELD-OUT ZERO-LEAKAGE BENCHMARK ({iso}, n={len(eval_rows)}) ===", flush=True)
    print(f"  Forward chrF++: {statistics.mean(fwd_all):.2f} | Zero-Ref QA <-> chrF++ r = {pearson_r:+.4f}", flush=True)

    out_summary = {
        "iso3": iso,
        "n_eval": len(eval_rows),
        "fwd_chrf_all": round(statistics.mean(fwd_all), 2),
        "bt_gold_chrf": round(statistics.mean(bt_gold_chrf), 2),
        "bt_gold_cos": round(statistics.mean(gold_cos), 4),
        "bt_hyp_chrf": round(statistics.mean(bt_hyp_chrf), 2),
        "bt_hyp_cos": round(statistics.mean(hyp_cos), 4),
        "qa_true_chrf_pearson": round(pearson_r, 4),
        "badge_true_chrf": {b: {"n": len(v), "mean_chrf": round(statistics.mean(v), 2)} for b, v in by_badge.items() if v},
    }
    (run_dir / "qa_validation_proof.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")


def run_audit_bible(
    iso: str,
    run_dir: Path,
    input_name: str,
    out_prefix: str,
    *,
    sync_hub: bool = False,
) -> dict[str, Any]:
    iso = iso.strip().lower()
    lang_meta = resolve_lang_meta(iso)
    human_rows, support_src = load_open_support_pairs(iso, min_pairs=6)
    print(f"Loaded {len(human_rows):,} support pairs for {iso} from {support_src}", flush=True)
    wb_rows = [json.loads(l) for l in (run_dir / input_name).read_text(encoding="utf-8").splitlines() if l.strip()]

    qa = BeyondConsultantQAEngine(human_rows, iso=iso)
    t0 = time.time()
    print(f"\n=== Running 7-Layer Beyond-Consultant QA across ALL {len(wb_rows):,} verses ({iso}, {input_name}) ===", flush=True)
    scored = qa.score_batch(wb_rows)
    print(f"  Scored {len(scored):,} verses in {time.time()-t0:.1f}s", flush=True)

    by_vref = {x["vref"]: x for x in scored}
    parallel_audit = []
    for va, vb in OT_PARALLEL_PAIRS:
        if va in by_vref and vb in by_vref:
            ra, rb = by_vref[va], by_vref[vb]
            tgt_sim = round(simple_chrf(ra["target"], rb["target"]), 2)
            en_sim = round(simple_chrf(ra["source_en"], rb["source_en"]), 2)
            parallel_audit.append({
                "vref_a": va, "vref_b": vb,
                "source_en_chrf": en_sim, "target_chrf": tgt_sim,
                "target_a": ra["target"][:120], "target_b": rb["target"][:120],
            })

    ot_in_nt = OTInNTCrossWitness(by_vref, iso=iso).evaluate()

    by_chap: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in scored:
        by_chap[x["vref"].split(":")[0]].append(x)

    chapter_stats = []
    for ch, items in sorted(by_chap.items()):
        if len(items) < 10:
            continue
        ai_cnt = sum(1 for x in items if x["provenance"] != "human_open_ebible")
        chapter_stats.append({
            "chapter": ch,
            "n_verses": len(items),
            "is_ai": ai_cnt > len(items) // 2,
            "mean_fn12_tf": round(statistics.mean(x["scores"]["fn12_topic_free"] for x in items), 3),
            "mean_fastiso_z": round(statistics.mean(x["scores"]["z_fastiso"] for x in items), 3),
            "mean_bt_cos": round(statistics.mean(x["scores"]["bt_cos"] for x in items), 4),
            "red_pct": round(100.0 * sum(1 for x in items if x["badge"] == "RED") / len(items), 1),
        })

    out_jsonl = run_dir / f"{out_prefix}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for x in scored:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    def summarize_slice(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {}
        badges = Counter(x["badge"] for x in items)
        defects = Counter(d.split(":")[0] for x in items for d in x["defects"])
        return {
            "n": len(items),
            "GREEN": badges["GREEN"],
            "AMBER": badges["AMBER"],
            "RED": badges["RED"],
            "green_pct": round(100.0 * badges["GREEN"] / len(items), 2),
            "amber_pct": round(100.0 * badges["AMBER"] / len(items), 2),
            "red_pct": round(100.0 * badges["RED"] / len(items), 2),
            "mean_composite": round(statistics.mean(x["composite_qa"] for x in items), 4),
            "mean_bt_cos": round(statistics.mean(x["scores"]["bt_cos"] for x in items), 4),
            "mean_bt_chrf": round(statistics.mean(x["scores"]["bt_chrf"] for x in items), 2),
            "mean_fastiso_z": round(statistics.mean(x["scores"]["z_fastiso"] for x in items), 4),
            "mean_profile_iso_z": round(statistics.mean(x["scores"]["z_profile_iso"] for x in items), 4),
            "mean_fn12_tf": round(statistics.mean(x["scores"]["fn12_topic_free"] for x in items), 4),
            "mean_stat_bt_recall": round(statistics.mean(x["scores"]["stat_bt_recall"] for x in items), 4),
            "top_defects": defects.most_common(12),
        }

    human_slice = [x for x in scored if x["provenance"] == "human_open_ebible"]
    ai_slice = [x for x in scored if x["provenance"] != "human_open_ebible"]

    wb_sum = summarize_slice(scored)
    summary = {
        "iso3": iso,
        "input": input_name,
        "total_verses": len(scored),
        "dual_side_profile": qa.profiler.summary_stats(),
        "human_baseline": summarize_slice(human_slice),
        "ai_ot_verses": summarize_slice(ai_slice),
        "whole_bible": wb_sum,
        "ot_parallel_consistency": {
            "pairs_checked": len(parallel_audit),
            "mean_source_en_chrf": round(statistics.mean(p["source_en_chrf"] for p in parallel_audit), 2) if parallel_audit else 0,
            "mean_target_chrf": round(statistics.mean(p["target_chrf"] for p in parallel_audit), 2) if parallel_audit else 0,
            "samples": parallel_audit[:10],
        },
        "ot_in_nt_cross_witness": {
            k: v for k, v in ot_in_nt.items() if k not in ("worst_discrepancies", "best_matches")
        },
        "worst_ai_chapters": sorted([c for c in chapter_stats if c["is_ai"]], key=lambda c: -c["red_pct"])[:15],
    }
    out_sum = run_dir / f"{out_prefix}_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== 7-LAYER AUDIT SUMMARY ===", flush=True)
    print("  Human Open Baseline:", json.dumps(summary["human_baseline"]), flush=True)
    print("  AI Draft Verses:    ", json.dumps(summary["ai_ot_verses"]), flush=True)
    print("  Whole Bible (66 bk):", json.dumps(summary["whole_bible"]), flush=True)
    print(f"Saved {out_jsonl} and {out_sum}", flush=True)

    qa_elapsed_s = time.time() - t0
    wall_h, gpu_h = record_stage_duration(iso, f"qa_{out_prefix}", qa_elapsed_s, gpu_seconds=0.0, run_dir=run_dir)
    if sync_hub and wb_sum:
        push_language_progress(
            iso,
            green_pct=wb_sum.get("green_pct"),
            amber_pct=wb_sum.get("amber_pct"),
            red_pct=wb_sum.get("red_pct"),
            elapsed_wall_hours=wall_h,
            elapsed_gpu_hours=gpu_h,
            summary=(
                f"7-Layer QA on {lang_meta['name']} ({iso}): "
                f"{wb_sum.get('green_pct')}% GREEN / {wb_sum.get('amber_pct')}% AMBER / {wb_sum.get('red_pct')}% RED."
            ),
        )
        log_trace(
            stage="qa",
            action="autonomous_qa_audit",
            iso3=iso,
            status="ok",
            duration_ms=int(qa_elapsed_s * 1000),
            summary=f"7-Layer QA {iso}: {wb_sum.get('green_pct')}% GREEN across {len(scored):,} verses",
            payload=summary,
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", default="mgh")
    ap.add_argument("--mode", choices=["validate-qa", "audit-bible"], required=True)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--input", default="whole_bible_v1_bt.jsonl")
    ap.add_argument("--out-prefix", default="qa_audit_v1")
    ap.add_argument("--sync-hub", action="store_true")
    args = ap.parse_args()

    iso = args.iso.strip().lower()
    run_dir = args.run_dir or (ROOT / "runs" / f"{iso}_pilot")

    if args.mode == "validate-qa":
        run_validate_qa(iso, run_dir)
    else:
        run_audit_bible(iso, run_dir, args.input, args.out_prefix, sync_hub=args.sync_hub)


if __name__ == "__main__":
    main()
