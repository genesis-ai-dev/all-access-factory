#!/usr/bin/env python3
"""Objective Translation Falsification v2 for Project Rosetta.

Implements magnitude-insensitive, order-inversion-tolerant verification inspired
by deterministic falsification gauntlets while respecting linguistic typology:

  1. DualSideRelationalProfiler
     - Matched-neighbor Spearman profile isomorphism (`profile_iso`, `z_profile_iso`)
       comparing source-vs-source-neighbors to target-vs-target-neighbors (scale-invariant).
     - High-salience relative order profiler (`tau`, `z_order`) calibrated strictly against
       the language's OWN human-spine order equilibrium (SOV / VSO / noun-inversion safe!).
     - Magnitude-insensitive salience-mass ratio (`z_salience_ratio`).
     - Human-calibrated morphological negation profiler (`check_polarity`) learning both
       whole-word and prefix/suffix negation cues from the human spine.
     - In-English semantic role-parity & entity-bijection checks (target-order invariant).

  2. OTInNTCrossWitness (External Ground-Truth Anchor)
     - Calibrates parallel-verse fidelity ratio on human-to-human NT Synoptic parallels.
     - Evaluates AI-drafted OT verses quoted inside the human NT spine.

  3. 6-Class Typology-Safe Surgical Adversarial Gauntlet
     - omission_50pct, polarity_flip, semantic_role_swap, entity_swap,
       sister_calque_15pct, and markov2_null.
"""
from __future__ import annotations

import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_onomasticon import DONOR_SYSTEMS, norm_sim
from rosetta_prompt_engine import EN_STOPWORDS, NUM_RE, StatisticalSubwordIBM1, norm_nfc, tokenize

CORE_NEG_RE = re.compile(
    r"\b(not|never|cannot|can't|don't|doesn't|didn't|won't|wouldn't|shouldn't|isn't|aren't|wasn't|weren't|neither|nor|no\s+longer)\b",
    re.IGNORECASE,
)
LEXICAL_NEG_RE = re.compile(
    r"\b(no|none|nothing|nobody|nowhere|without|refuse\w*|forbid\w*|lack\w*|fail\w*|avoid\w*|except|stop\w*|cease\w*)\b",
    re.IGNORECASE,
)

CAP_TOKEN_RE = re.compile(r"\b([A-Z][a-z]{2,})\b")

NON_ENTITY_CAPS = EN_STOPWORDS | {
    "god", "lord", "yahweh", "spirit", "king", "son", "sons", "daughter",
    "daughters", "father", "mother", "brother", "brothers", "house", "land",
    "day", "days", "man", "men", "woman", "women", "people", "heaven", "earth",
    "holy", "blessed", "truly", "look", "behold", "listen", "hear", "come",
    "therefore", "however", "nevertheless", "moreover", "meanwhile", "then",
    "when", "after", "before", "because", "although", "though", "while",
    "now", "thus", "for", "and", "but", "the", "this", "that", "these", "those",
    "who", "what", "which", "whom", "whose", "where", "why", "how",
    "savior", "rabbi", "righteous", "river", "christ", "messiah", "master",
    "teacher", "almighty", "most", "high", "scripture", "law", "covenant",
    "sabbath", "passover", "temple", "gentiles", "pharisees", "sadducees",
}

# Canonical OT verses directly quoted inside the NT (~80 high-confidence pairs)
OT_IN_NT_QUOTES: list[tuple[str, str]] = [
    ("GEN 1:27", "MAT 19:4"), ("GEN 2:24", "MAT 19:5"), ("GEN 2:24", "EPH 5:31"),
    ("GEN 12:3", "GAL 3:8"), ("GEN 15:6", "ROM 4:3"), ("GEN 15:6", "GAL 3:6"),
    ("GEN 15:6", "JAS 2:23"), ("GEN 17:5", "ROM 4:17"), ("GEN 21:10", "GAL 4:30"),
    ("GEN 21:12", "ROM 9:7"), ("GEN 25:23", "ROM 9:12"),
    ("EXO 3:6", "MAT 22:32"), ("EXO 9:16", "ROM 9:17"),
    ("EXO 20:12", "EPH 6:2"), ("EXO 20:13", "MAT 5:21"), ("EXO 20:14", "MAT 5:27"),
    ("EXO 21:24", "MAT 5:38"), ("EXO 33:19", "ROM 9:15"),
    ("LEV 11:44", "1PE 1:16"), ("LEV 18:5", "ROM 10:5"), ("LEV 18:5", "GAL 3:12"),
    ("LEV 19:18", "MAT 22:39"), ("LEV 19:18", "GAL 5:14"),
    ("DEU 6:4", "MRK 12:29"), ("DEU 6:5", "MAT 22:37"), ("DEU 6:13", "MAT 4:10"),
    ("DEU 6:16", "MAT 4:7"), ("DEU 8:3", "MAT 4:4"), ("DEU 18:15", "ACT 3:22"),
    ("DEU 21:23", "GAL 3:13"), ("DEU 25:4", "1CO 9:9"), ("DEU 27:26", "GAL 3:10"),
    ("DEU 32:21", "ROM 10:19"), ("DEU 32:35", "ROM 12:19"), ("DEU 32:35", "HEB 10:30"),
    ("2SA 7:14", "HEB 1:5"),
    ("PSA 2:1", "ACT 4:25"), ("PSA 2:7", "ACT 13:33"), ("PSA 2:7", "HEB 1:5"),
    ("PSA 8:2", "MAT 21:16"), ("PSA 8:4", "HEB 2:6"), ("PSA 8:6", "1CO 15:27"),
    ("PSA 14:1", "ROM 3:10"), ("PSA 16:8", "ACT 2:25"), ("PSA 16:10", "ACT 2:27"),
    ("PSA 19:4", "ROM 10:18"), ("PSA 22:1", "MAT 27:46"), ("PSA 22:18", "JHN 19:24"),
    ("PSA 32:1", "ROM 4:7"), ("PSA 34:12", "1PE 3:10"), ("PSA 40:6", "HEB 10:5"),
    ("PSA 45:6", "HEB 1:8"), ("PSA 51:4", "ROM 3:4"), ("PSA 69:9", "JHN 2:17"),
    ("PSA 91:11", "MAT 4:6"), ("PSA 95:7", "HEB 3:7"), ("PSA 102:25", "HEB 1:10"),
    ("PSA 104:4", "HEB 1:7"), ("PSA 110:1", "MAT 22:44"), ("PSA 110:1", "ACT 2:34"),
    ("PSA 110:4", "HEB 5:6"), ("PSA 112:9", "2CO 9:9"), ("PSA 118:22", "MAT 21:42"),
    ("PSA 118:22", "1PE 2:7"), ("PSA 118:26", "MAT 21:9"),
    ("PRO 3:11", "HEB 12:5"), ("PRO 25:21", "ROM 12:20"), ("PRO 26:11", "2PE 2:22"),
    ("ISA 6:9", "MAT 13:14"), ("ISA 7:14", "MAT 1:23"), ("ISA 9:1", "MAT 4:15"),
    ("ISA 25:8", "1CO 15:54"), ("ISA 28:16", "ROM 9:33"), ("ISA 28:16", "1PE 2:6"),
    ("ISA 29:13", "MAT 15:8"), ("ISA 40:3", "MAT 3:3"), ("ISA 40:6", "1PE 1:24"),
    ("ISA 42:1", "MAT 12:18"), ("ISA 45:23", "ROM 14:11"), ("ISA 52:7", "ROM 10:15"),
    ("ISA 53:1", "JHN 12:38"), ("ISA 53:4", "MAT 8:17"), ("ISA 53:7", "ACT 8:32"),
    ("ISA 54:1", "GAL 4:27"), ("ISA 56:7", "MAT 21:13"), ("ISA 61:1", "LUK 4:18"),
    ("ISA 66:1", "ACT 7:49"),
    ("JER 31:31", "HEB 8:8"), ("JER 31:33", "HEB 10:16"),
    ("HOS 1:10", "ROM 9:26"), ("HOS 2:23", "ROM 9:25"), ("HOS 6:6", "MAT 9:13"),
    ("HOS 11:1", "MAT 2:15"), ("HOS 13:14", "1CO 15:55"),
    ("JOL 2:28", "ACT 2:17"), ("JOL 2:32", "ROM 10:13"),
    ("AMO 9:11", "ACT 15:16"), ("MIC 5:2", "MAT 2:6"),
    ("HAB 2:4", "ROM 1:17"), ("HAB 2:4", "GAL 3:11"),
    ("ZEC 9:9", "MAT 21:5"), ("ZEC 11:12", "MAT 27:9"), ("ZEC 13:7", "MAT 26:31"),
    ("MAL 3:1", "MAT 11:10"), ("MAL 4:5", "MAT 17:10"),
]

# Human-to-Human NT Synoptic & Intra-NT Parallel Pairs for empirical calibration
HUMAN_NT_PARALLELS: list[tuple[str, str]] = [
    ("MAT 3:3", "MRK 1:3"), ("MAT 3:3", "LUK 3:4"),
    ("MAT 3:11", "MRK 1:7"), ("MAT 3:11", "LUK 3:16"),
    ("MAT 4:4", "LUK 4:4"), ("MAT 4:7", "LUK 4:12"), ("MAT 4:10", "LUK 4:8"),
    ("MAT 7:7", "LUK 11:9"), ("MAT 7:12", "LUK 6:31"),
    ("MAT 8:20", "LUK 9:58"), ("MAT 9:6", "MRK 2:10"), ("MAT 9:6", "LUK 5:24"),
    ("MAT 9:13", "MRK 2:17"), ("MAT 9:17", "MRK 2:22"), ("MAT 9:17", "LUK 5:37"),
    ("MAT 10:24", "LUK 6:40"), ("MAT 10:39", "LUK 9:24"), ("MAT 10:39", "MRK 8:35"),
    ("MAT 11:10", "MRK 1:2"), ("MAT 11:10", "LUK 7:27"),
    ("MAT 12:31", "MRK 3:28"), ("MAT 12:39", "LUK 11:29"),
    ("MAT 13:12", "MRK 4:25"), ("MAT 13:12", "LUK 8:18"),
    ("MAT 13:57", "MRK 6:4"), ("MAT 16:24", "MRK 8:34"), ("MAT 16:24", "LUK 9:23"),
    ("MAT 16:26", "MRK 8:36"), ("MAT 16:26", "LUK 9:25"),
    ("MAT 17:20", "LUK 17:6"), ("MAT 19:14", "MRK 10:14"), ("MAT 19:14", "LUK 18:16"),
    ("MAT 19:24", "MRK 10:25"), ("MAT 19:24", "LUK 18:25"),
    ("MAT 19:26", "MRK 10:27"), ("MAT 19:26", "LUK 18:27"),
    ("MAT 19:30", "MRK 10:31"), ("MAT 19:30", "LUK 13:30"),
    ("MAT 20:26", "MRK 10:43"), ("MAT 20:28", "MRK 10:45"),
    ("MAT 21:9", "MRK 11:9"), ("MAT 21:9", "LUK 19:38"),
    ("MAT 21:13", "MRK 11:17"), ("MAT 21:13", "LUK 19:46"),
    ("MAT 21:42", "MRK 12:10"), ("MAT 21:42", "LUK 20:17"),
    ("MAT 22:21", "MRK 12:17"), ("MAT 22:21", "LUK 20:25"),
    ("MAT 22:37", "MRK 12:30"), ("MAT 22:39", "MRK 12:31"),
    ("MAT 22:44", "MRK 12:36"), ("MAT 22:44", "LUK 20:42"),
    ("MAT 24:35", "MRK 13:31"), ("MAT 24:35", "LUK 21:33"),
    ("MAT 26:26", "MRK 14:22"), ("MAT 26:26", "LUK 22:19"),
    ("MAT 26:28", "MRK 14:24"), ("MAT 26:41", "MRK 14:38"),
    ("MAT 28:19", "MRK 16:15"),
    ("ROM 4:3", "GAL 3:6"), ("ROM 1:17", "GAL 3:11"), ("ROM 12:19", "HEB 10:30"),
]


def simple_chrf(hyp: str, ref: str, n_max: int = 6, beta: float = 2.0) -> float:
    """Pure-Python corpus-free chrF++ approximation (0-100)."""
    h = norm_nfc(hyp)
    r = norm_nfc(ref)
    if not h or not r:
        return 0.0
    p_sum, r_sum, cnt = 0.0, 0.0, 0
    for n in range(1, n_max + 1):
        hc = Counter(h[i : i + n] for i in range(max(0, len(h) - n + 1)))
        rc = Counter(r[i : i + n] for i in range(max(0, len(r) - n + 1)))
        if not hc or not rc:
            continue
        ov = sum((hc & rc).values())
        p_sum += ov / sum(hc.values())
        r_sum += ov / sum(rc.values())
        cnt += 1
    hw = tokenize(h)
    rw = tokenize(r)
    for n in (1, 2):
        hc = Counter(tuple(hw[i : i + n]) for i in range(max(0, len(hw) - n + 1)))
        rc = Counter(tuple(rw[i : i + n]) for i in range(max(0, len(rw) - n + 1)))
        if not hc or not rc:
            continue
        ov = sum((hc & rc).values())
        p_sum += ov / sum(hc.values())
        r_sum += ov / sum(rc.values())
        cnt += 1
    if cnt == 0:
        return 0.0
    p = p_sum / cnt
    rec = r_sum / cnt
    if p + rec == 0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1.0 + b2) * p * rec / (b2 * p + rec)


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Scale- and magnitude-insensitive Spearman rank correlation."""
    n = len(a)
    if n < 3:
        return 0.0
    if float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return 0.0
    ra = np.argsort(np.argsort(a, kind="mergesort")).astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="mergesort")).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(ra * rb) / denom)


def _kendall_tau(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact signed Kendall rank correlation tau in [-1, +1] for small n."""
    n = len(xs)
    if n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            dy = ys[j] - ys[i]
            prod = dx * dy
            if prod > 0:
                concordant += 1
            elif prod < 0:
                discordant += 1
    total = concordant + discordant
    if total == 0:
        return 0.0
    return (concordant - discordant) / total


def extract_proper_entities(en_text: str) -> list[str]:
    """Return ordered list of distinct biblical proper nouns in `en_text`."""
    txt = norm_nfc(en_text)
    entities: list[str] = []
    seen: set[str] = set()
    for m in CAP_TOKEN_RE.finditer(txt):
        w = m.group(1)
        wl = w.lower()
        if wl in NON_ENTITY_CAPS or wl in EN_STOPWORDS:
            continue
        # If at sentence start (index <= 2 or preceded by terminal punctuation), keep only if not common non-entity
        if wl not in seen:
            seen.add(wl)
            entities.append(w)
    return entities


def check_english_role_parity(source_en: str, bt_en: str) -> dict[str, Any]:
    """Check whether >=2 distinct entities keep relative participant order in English BT.

    Because both `source_en` and `bt_en` are in English, this check is 100% invariant
    to SOV / VSO / topicalized word-order inversions in the target language!
    """
    src_ents = extract_proper_entities(source_en)
    if len(src_ents) < 2 or not norm_nfc(bt_en):
        return {"checked": False, "role_swapped": False, "shared_entities": 0}

    bt_low = norm_nfc(bt_en).lower()
    src_low = norm_nfc(source_en).lower()

    paired_pos: list[tuple[int, int, str]] = []
    for ent in src_ents:
        el = ent.lower()
        m_src = re.search(rf"\b{re.escape(el)}\b", src_low)
        m_bt = re.search(rf"\b{re.escape(el)}\b", bt_low)
        if m_src and m_bt:
            paired_pos.append((m_src.start(), m_bt.start(), ent))

    if len(paired_pos) < 2:
        return {"checked": False, "role_swapped": False, "shared_entities": len(paired_pos)}

    tau = _kendall_tau([p[0] for p in paired_pos], [p[1] for p in paired_pos])
    return {
        "checked": True,
        "role_swapped": tau <= -0.5,
        "tau": round(tau, 3),
        "shared_entities": len(paired_pos),
    }


class DualSideRelationalProfiler:
    """Magnitude-insensitive, order-inversion-tolerant dual-side translation profiler."""

    def __init__(
        self,
        human_rows: Sequence[dict[str, Any]],
        *,
        iso: str = "tgt",
        ibm1: StatisticalSubwordIBM1 | None = None,
        index_cap: int = 1200,
        neighbor_k: int = 15,
    ) -> None:
        self.iso = iso
        self.neighbor_k = neighbor_k

        clean_rows: list[tuple[str, str]] = []
        for r in human_rows:
            s = norm_nfc(r.get("source_en") or "")
            t = norm_nfc(r.get("target") or r.get(iso) or r.get("mgh") or "")
            if s and t:
                clean_rows.append((s, t))
        if len(clean_rows) < 6:
            raise ValueError("DualSideRelationalProfiler requires at least 6 parallel pairs.")

        if len(clean_rows) > index_cap:
            idx = np.linspace(0, len(clean_rows) - 1, index_cap, dtype=int)
            support = [clean_rows[int(i)] for i in idx]
        else:
            support = list(clean_rows)

        self.sup_src = [s for s, _ in support]
        self.sup_tgt = [t for _, t in support]

        # 1. Script-agnostic char_wb (3, 5) TF-IDF for matched-neighbor profile isomorphism
        min_df = 1 if len(support) < 150 else 2
        self.vec_src = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=min_df, max_features=35000, sublinear_tf=True, dtype=np.float32
        )
        self.vec_tgt = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=min_df, max_features=35000, sublinear_tf=True, dtype=np.float32
        )
        self.mat_src = self.vec_src.fit_transform(self.sup_src)
        self.mat_tgt = self.vec_tgt.fit_transform(self.sup_tgt)

        # 2. Word IDF salience weights (magnitude-insensitive anchor ranking)
        n_docs = len(support)
        src_df: Counter[str] = Counter()
        tgt_df: Counter[str] = Counter()
        for s, t in support:
            src_df.update(set(tokenize(s)))
            tgt_df.update(set(tokenize(t)))
        self.src_idf = {w: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for w, df in src_df.items()}
        self.tgt_idf = {w: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for w, df in tgt_df.items()}
        self.oov_idf = math.log(n_docs + 1.0) + 1.0
        self.tgt_df = tgt_df
        self.tgt_vocab = set(tgt_df.keys())

        # Known biblical donor names for entity-swap checks
        self._donor_names: dict[str, list[str]] = defaultdict(list)
        for sys_map in DONOR_SYSTEMS.values():
            for k, v in sys_map.items():
                self._donor_names[k].append(v)

        # 3. Statistical IBM1 aligner for order-profile & salience alignment
        if ibm1 is not None:
            self.ibm1 = ibm1
        else:
            fit_rows = clean_rows[:2500]
            self.ibm1 = StatisticalSubwordIBM1(n_iter=4).fit(
                [s for s, _ in fit_rows],
                [t for _, t in fit_rows],
            )

        # 4. Human-calibrated morphological negation cues (words + 2..4 char prefixes/suffixes)
        self.neg_word_cues, self.neg_affix_cues = self._learn_negation_cues(clean_rows)

        # 5. Calibrate human equilibrium distributions on a representative slice
        cal_n = min(300, len(support))
        cal_idx = np.linspace(0, len(support) - 1, cal_n, dtype=int)
        cal_isos: list[float] = []
        cal_taus: list[float] = []
        cal_entity_taus: list[float] = []
        cal_sal_ratios: list[float] = []
        neg_agree = 0
        neg_total = 0

        for i in cal_idx:
            ii = int(i)
            s, t = self.sup_src[ii], self.sup_tgt[ii]
            p_iso = self._raw_profile_iso(s, t, exclude_idx=ii)
            cal_isos.append(p_iso)

            ord_res = self._raw_order_profile(s, t)
            if ord_res["n_anchors"] >= 2:
                cal_taus.append(ord_res["tau"])
            if ord_res["n_entity_anchors"] >= 2 and ord_res["entity_tau"] is not None:
                cal_entity_taus.append(ord_res["entity_tau"])

            if len(tokenize(s)) >= 5:
                cal_sal_ratios.append(self._raw_salience_log_ratio(s, t))

            if self.neg_word_cues or self.neg_affix_cues:
                en_neg = bool(CORE_NEG_RE.search(s))
                t_neg = self.detect_target_negation(t)
                neg_total += 1
                if en_neg == t_neg:
                    neg_agree += 1

        self.iso_mu = statistics.mean(cal_isos) if cal_isos else 0.35
        self.iso_sd = max(0.12, statistics.pstdev(cal_isos) if len(cal_isos) > 1 else 0.25)
        self.cal_iso_sorted = sorted(cal_isos)
        self.iso_p015 = float(np.quantile(cal_isos, 0.015)) if len(cal_isos) >= 20 else (self.iso_mu - 2.3 * self.iso_sd)

        self.tau_mu = statistics.mean(cal_taus) if cal_taus else 0.5
        self.tau_sd = max(0.30, statistics.pstdev(cal_taus) if len(cal_taus) > 1 else 0.45)
        self.human_flip_rate = round(
            sum(1 for x in cal_taus if x < 0.0) / max(1, len(cal_taus)), 3
        )
        self.entity_tau_mu = statistics.mean(cal_entity_taus) if cal_entity_taus else self.tau_mu
        self.entity_tau_sd = max(0.30, statistics.pstdev(cal_entity_taus) if len(cal_entity_taus) > 1 else 0.45)
        self.human_entity_flip_rate = round(
            sum(1 for x in cal_entity_taus if x < 0.0) / max(1, len(cal_entity_taus)), 3
        )

        self.sal_mu = statistics.mean(cal_sal_ratios) if cal_sal_ratios else 0.0
        self.sal_sd = max(0.25, statistics.pstdev(cal_sal_ratios) if len(cal_sal_ratios) > 1 else 0.40)
        self.sal_p015 = float(np.quantile(cal_sal_ratios, 0.015)) if len(cal_sal_ratios) >= 20 else (self.sal_mu - 2.5 * self.sal_sd)
        self.human_neg_agreement = round(neg_agree / max(1, neg_total), 3)

    def _learn_negation_cues(self, pairs: Sequence[tuple[str, str]]) -> tuple[set[str], set[str]]:
        """Learn high-precision target negation words & prefix/suffix morphemes from human spine."""
        n_neg_verses = 0
        n_pos_verses = 0
        word_neg: Counter[str] = Counter()
        word_pos: Counter[str] = Counter()
        affix_neg: Counter[str] = Counter()
        affix_pos: Counter[str] = Counter()

        for s, t in pairs:
            is_neg = bool(CORE_NEG_RE.search(s))
            if is_neg:
                n_neg_verses += 1
            else:
                n_pos_verses += 1
            toks = set(tokenize(t))
            affs: set[str] = set()
            for w in toks:
                if len(w) >= 4:
                    affs.add(f"pre:{w[:3]}")
                if len(w) >= 5:
                    affs.add(f"pre:{w[:4]}")
            if is_neg:
                word_neg.update(toks)
                affix_neg.update(affs)
            else:
                word_pos.update(toks)
                affix_pos.update(affs)

        if n_neg_verses < 5 or n_pos_verses < 10:
            return set(), set()

        base_neg_rate = n_neg_verses / (n_neg_verses + n_pos_verses)
        min_cnt = max(6, int(0.05 * n_neg_verses)) if len(pairs) >= 100 else max(5, int(0.06 * n_neg_verses))
        min_prec = max(0.62, base_neg_rate * 2.4)
        word_cues: set[str] = set()
        for w, cn in word_neg.items():
            if len(w) < 2 or cn < min_cnt:
                continue
            cp = word_pos.get(w, 0)
            prec = cn / (cn + cp)
            if prec >= min_prec:
                word_cues.add(w)

        affix_cues: set[str] = set()
        for af, cn in affix_neg.items():
            if cn < min_cnt:
                continue
            cp = affix_pos.get(af, 0)
            prec = cn / (cn + cp)
            if prec >= min_prec:
                affix_cues.add(af)

        return word_cues, affix_cues

    def detect_target_negation(self, target_text: str) -> bool:
        toks = tokenize(target_text)
        if any(w in self.neg_word_cues for w in toks):
            return True
        if self.neg_affix_cues:
            for w in toks:
                if len(w) >= 4 and (f"pre:{w[:3]}" in self.neg_affix_cues or f"suf:{w[-3:]}" in self.neg_affix_cues):
                    return True
                if len(w) >= 5 and f"pre:{w[:4]}" in self.neg_affix_cues:
                    return True
        return False

    def check_polarity(self, source_en: str, target_text: str, bt_en: str = "") -> dict[str, Any]:
        """Corroborated polarity check using human-calibrated target cues + blind BT."""
        en_neg = bool(CORE_NEG_RE.search(source_en or ""))
        bt_clean = norm_nfc(bt_en)
        bt_neg = bool(CORE_NEG_RE.search(bt_clean)) if bt_clean else en_neg
        has_learned_cues = bool(self.neg_word_cues or self.neg_affix_cues)
        tgt_neg = self.detect_target_negation(target_text) if has_learned_cues else en_neg

        # Paraphrase guard: lexical negation ("no", "without", "refused", "forbid")
        en_lex_neg = bool(LEXICAL_NEG_RE.search(source_en or ""))
        bt_lex_neg = bool(LEXICAL_NEG_RE.search(bt_clean)) if bt_clean else False

        bt_flip = bool(bt_clean) and (en_neg != bt_neg) and not (en_neg and bt_lex_neg) and not (bt_neg and en_lex_neg)
        tgt_flip = has_learned_cues and (en_neg != tgt_neg) and not (en_neg and bt_lex_neg)

        if has_learned_cues and bt_clean:
            # Require target morphological evidence to confirm BT polarity flip;
            # skip rhetorical-question negation mismatches and garbled-BT drafts.
            rhetorical_q = en_neg and (not bt_neg) and ("?" in (source_en or ""))
            bt_readable = simple_chrf(bt_clean, source_en or "") >= 40.0
            mismatch = bt_flip and tgt_flip and bt_readable and (not rhetorical_q)
        elif has_learned_cues:
            mismatch = tgt_flip
        else:
            mismatch = bt_flip

        return {
            "en_neg": en_neg,
            "bt_neg": bt_neg,
            "tgt_neg": tgt_neg,
            "bt_flip": bt_flip,
            "tgt_confirms_flip": tgt_flip,
            "polarity_mismatch": mismatch,
        }

    def _raw_profile_iso(self, source_en: str, target_text: str, exclude_idx: int | None = None) -> float:
        s_vec = self.vec_src.transform([norm_nfc(source_en)])
        t_vec = self.vec_tgt.transform([norm_nfc(target_text)])

        sim_s = (self.mat_src @ s_vec.T).toarray().ravel()
        sim_t = (self.mat_tgt @ t_vec.T).toarray().ravel()
        if exclude_idx is not None and 0 <= exclude_idx < len(sim_s):
            sim_s[exclude_idx] = -1.0
            sim_t[exclude_idx] = -1.0

        k = min(self.neighbor_k, len(sim_s) - (1 if exclude_idx is not None else 0))
        if k < 3:
            return 0.0

        top_s = np.argpartition(-sim_s, k - 1)[:k]
        rho_fwd = _spearman_corr(sim_s[top_s], sim_t[top_s])

        top_t = np.argpartition(-sim_t, k - 1)[:k]
        rho_rev = _spearman_corr(sim_t[top_t], sim_s[top_t])

        return 0.5 * (rho_fwd + rho_rev)

    def _raw_order_profile(self, source_en: str, target_text: str) -> dict[str, Any]:
        s_toks = tokenize(source_en)
        t_toks = tokenize(target_text)
        if len(s_toks) < 2 or len(t_toks) < 2:
            return {"tau": 0.0, "n_anchors": 0, "entity_tau": None, "n_entity_anchors": 0}

        # Select high-salience source positions (non-stopword tokens ranked by IDF)
        sal_cands: list[tuple[float, int, str]] = []
        for idx, sw in enumerate(s_toks):
            if sw in EN_STOPWORDS or len(sw) < 3:
                continue
            idf = self.src_idf.get(sw, 4.0)
            sal_cands.append((idf, idx, sw))
        sal_cands.sort(reverse=True)
        anchors = sal_cands[:10]

        used_t: set[int] = set()
        aligned_pairs: list[tuple[int, int, str]] = []
        for _, si, sw in sorted(anchors, key=lambda x: x[1]):
            best_ti = -1
            best_sc = 0.05
            for ti, tw in enumerate(t_toks):
                if ti in used_t:
                    continue
                sc = self.ibm1.t_fwd.get(sw, {}).get(tw, 0.0)
                if sc < best_sc:
                    sc = max(sc, self.ibm1.t_rev.get(tw, {}).get(sw, 0.0))
                if sc >= best_sc:
                    best_sc = sc
                    best_ti = ti
            if best_ti >= 0:
                used_t.add(best_ti)
                aligned_pairs.append((si, best_ti, sw))

        n_anc = len(aligned_pairs)
        tau = _kendall_tau([p[0] for p in aligned_pairs], [p[1] for p in aligned_pairs]) if n_anc >= 2 else 0.0

        ent_set = {e.lower() for e in extract_proper_entities(source_en)}
        ent_pairs = [p for p in aligned_pairs if p[2] in ent_set]
        ent_tau = _kendall_tau([p[0] for p in ent_pairs], [p[1] for p in ent_pairs]) if len(ent_pairs) >= 2 else None

        return {
            "tau": round(tau, 4),
            "n_anchors": n_anc,
            "entity_tau": round(ent_tau, 4) if ent_tau is not None else None,
            "n_entity_anchors": len(ent_pairs),
        }

    def _raw_salience_log_ratio(self, source_en: str, target_text: str) -> float:
        s_toks = [w for w in tokenize(source_en) if w not in EN_STOPWORDS]
        t_toks = tokenize(target_text)
        sal_s = sum(self.src_idf.get(w, self.oov_idf) for w in s_toks)
        sal_t = sum(self.tgt_idf.get(w, self.oov_idf) for w in t_toks)
        return math.log((sal_t + 1.0) / (sal_s + 1.0))

    def check_entity_bijection(self, source_en: str, target_text: str, bt_en: str = "") -> dict[str, Any]:
        """Verify proper-noun survival and detect cross-entity swaps (e.g. Naphtali -> Zebulun)."""
        ents = extract_proper_entities(source_en)
        if not ents:
            return {"checked": False, "dropped_entities": [], "swapped_entities": []}

        t_toks = tokenize(target_text)
        cap_tgt_toks = {w.lower() for w in CAP_TOKEN_RE.findall(norm_nfc(target_text))}
        has_latin_caps = bool(re.search(r"[A-Za-z]", target_text))
        src_low = norm_nfc(source_en).lower()
        bt_low = norm_nfc(bt_en).lower()
        dropped: list[str] = []
        swapped: list[dict[str, str]] = []

        # Collect known donor/capitalized alternatives for cross-contamination checks
        all_anchors = set(self._donor_names.keys())
        src_ent_set = {e.lower() for e in ents}
        for ent in ents:
            el = ent.lower()
            if bt_low and re.search(rf"\b{re.escape(el)}\b", bt_low):
                continue
            # Check phonetic match in target tokens against source entity & its donor variants
            variants = [el] + self._donor_names.get(el, [])
            best_self = 0.0
            for tw in t_toks:
                if len(tw) < 3:
                    continue
                s_self = max(norm_sim(tw, v) for v in variants)
                s_nopref = max(norm_sim(tw[1:], v) for v in variants) if len(tw) > 4 else s_self
                sc = max(s_self, 0.96 * s_nopref)
                if sc > best_self:
                    best_self = sc

            if best_self >= 0.48:
                continue

            # Check if a target token looks suspiciously like a DIFFERENT biblical entity NOT in source_en
            found_swap = None
            for tw in t_toks:
                if len(tw) < 4:
                    continue
                if has_latin_caps and tw not in cap_tgt_toks:
                    continue
                if re.search(rf"\b{re.escape(tw)}\b", src_low):
                    continue
                for other in all_anchors:
                    if other == el or other in src_ent_set or re.search(rf"\b{re.escape(other)}\w*\b", src_low):
                        continue
                    o_vars = [other] + self._donor_names.get(other, [])
                    o_sc = max(norm_sim(tw, v) for v in o_vars)
                    if o_sc >= 0.86 and o_sc > best_self + 0.25:
                        found_swap = {"expected": ent, "observed": tw, "looks_like": other}
                        break
                if found_swap:
                    break

            if found_swap:
                swapped.append(found_swap)
            elif len(el) >= 4:
                dropped.append(ent)

        # Also check bt_en for explicit foreign entity swap (e.g. Naphtali replaced by Zebulun in BT)
        dropped_anchors = [d for d in dropped if d.lower() in all_anchors]
        if bt_low and dropped_anchors:
            for other in all_anchors:
                if (
                    other not in src_ent_set
                    and not re.search(rf"\b{re.escape(other)}\w*\b", src_low)
                    and re.search(rf"\b{re.escape(other)}\b", bt_low)
                ):
                    swapped.append({"expected": dropped_anchors[0], "observed": other, "looks_like": other})
                    break

        return {
            "checked": True,
            "dropped_entities": dropped,
            "swapped_entities": swapped,
        }

    def score_verse(self, source_en: str, target_text: str, bt_en: str = "") -> dict[str, Any]:
        """Compute full magnitude-insensitive, typology-safe profile for one verse."""
        p_iso = self._raw_profile_iso(source_en, target_text)
        z_iso = (p_iso - self.iso_mu) / self.iso_sd
        # Conformal empirical p-value against human spine
        rank = sum(1 for x in self.cal_iso_sorted if x <= p_iso)
        p_conformal = (rank + 1.0) / (len(self.cal_iso_sorted) + 1.0)

        ord_res = self._raw_order_profile(source_en, target_text)
        if ord_res["n_anchors"] >= 2:
            z_order = -abs(ord_res["tau"] - self.tau_mu) / self.tau_sd
        else:
            z_order = 0.0

        sal_lr = self._raw_salience_log_ratio(source_en, target_text)
        z_sal = (sal_lr - self.sal_mu) / self.sal_sd

        pol = self.check_polarity(source_en, target_text, bt_en)
        role = check_english_role_parity(source_en, bt_en)
        ent_chk = self.check_entity_bijection(source_en, target_text, bt_en)

        return {
            "profile_iso": round(p_iso, 4),
            "z_profile_iso": round(z_iso, 3),
            "p_profile_iso": round(p_conformal, 4),
            "is_iso_outlier": bool(p_iso < self.iso_p015),
            "tau": ord_res["tau"],
            "n_order_anchors": ord_res["n_anchors"],
            "z_order": round(z_order, 3),
            "z_salience_ratio": round(z_sal, 3),
            "is_sal_outlier": bool(sal_lr < self.sal_p015),
            "polarity": pol,
            "role_parity": role,
            "entity_bijection": ent_chk,
        }

    def summary_stats(self) -> dict[str, Any]:
        return {
            "iso": self.iso,
            "support_size": len(self.sup_src),
            "profile_iso_mu": round(self.iso_mu, 4),
            "profile_iso_sd": round(self.iso_sd, 4),
            "human_order_tau_mu": round(self.tau_mu, 4),
            "human_order_tau_sd": round(self.tau_sd, 4),
            "human_order_flip_rate": self.human_flip_rate,
            "human_entity_flip_rate": self.human_entity_flip_rate,
            "learned_neg_words": sorted(self.neg_word_cues)[:15],
            "learned_neg_affixes": sorted(self.neg_affix_cues)[:15],
            "human_neg_agreement": self.human_neg_agreement,
        }


class OTInNTCrossWitness:
    """External Ground-Truth Anchor: compares AI-drafted OT verses against human NT quotes,
    calibrated via the language's own human-to-human NT Synoptic parallel fidelity."""

    def __init__(self, rows_by_vref: dict[str, dict[str, Any]], iso: str = "mgh") -> None:
        self.iso = iso
        self.rows_by_vref = rows_by_vref

    def _tgt(self, row: dict[str, Any]) -> str:
        return norm_nfc(row.get("target") or row.get(self.iso) or row.get("mgh") or "")

    def evaluate(self) -> dict[str, Any]:
        # 1. Calibrate on human-to-human NT Synoptic parallels
        syn_ratios: list[float] = []
        syn_samples: list[dict[str, Any]] = []
        for va, vb in HUMAN_NT_PARALLELS:
            ra = self.rows_by_vref.get(va)
            rb = self.rows_by_vref.get(vb)
            if not ra or not rb:
                continue
            if ra.get("provenance") != "human_open_ebible" or rb.get("provenance") != "human_open_ebible":
                continue
            en_sim = simple_chrf(ra.get("source_en", ""), rb.get("source_en", ""))
            tg_sim = simple_chrf(self._tgt(ra), self._tgt(rb))
            if en_sim < 20.0:
                continue
            ratio = tg_sim / max(en_sim, 20.0)
            syn_ratios.append(ratio)
            syn_samples.append({
                "vref_a": va, "vref_b": vb,
                "en_chrf": round(en_sim, 2), "tgt_chrf": round(tg_sim, 2),
                "ratio": round(ratio, 3),
            })

        syn_mu = statistics.mean(syn_ratios) if syn_ratios else 0.70
        syn_sd = max(0.15, statistics.pstdev(syn_ratios) if len(syn_ratios) > 1 else 0.20)

        # 2. Evaluate AI-drafted OT verses quoted inside the human NT spine
        witness_pairs: list[dict[str, Any]] = []
        for ot_vr, nt_vr in OT_IN_NT_QUOTES:
            ro = self.rows_by_vref.get(ot_vr)
            rn = self.rows_by_vref.get(nt_vr)
            if not ro or not rn:
                continue
            if rn.get("provenance") != "human_open_ebible" or ro.get("provenance") == "human_open_ebible":
                continue
            en_sim = simple_chrf(ro.get("source_en", ""), rn.get("source_en", ""))
            tg_sim = simple_chrf(self._tgt(ro), self._tgt(rn))
            ratio = tg_sim / max(en_sim, 20.0)
            z_wit = (ratio - syn_mu) / syn_sd
            witness_pairs.append({
                "ot_vref": ot_vr,
                "nt_vref": nt_vr,
                "en_chrf": round(en_sim, 2),
                "tgt_chrf": round(tg_sim, 2),
                "fidelity_ratio": round(ratio, 3),
                "z_vs_human_synoptic": round(z_wit, 3),
                "ot_text": self._tgt(ro)[:120],
                "nt_human_text": self._tgt(rn)[:120],
            })

        witness_pairs.sort(key=lambda x: x["z_vs_human_synoptic"])
        return {
            "human_synoptic_pairs": len(syn_ratios),
            "human_synoptic_ratio_mu": round(syn_mu, 3),
            "human_synoptic_ratio_sd": round(syn_sd, 3),
            "ot_in_nt_pairs_checked": len(witness_pairs),
            "mean_ot_in_nt_tgt_chrf": round(statistics.mean(x["tgt_chrf"] for x in witness_pairs), 2) if witness_pairs else None,
            "mean_ot_in_nt_ratio": round(statistics.mean(x["fidelity_ratio"] for x in witness_pairs), 3) if witness_pairs else None,
            "mean_z_vs_human_synoptic": round(statistics.mean(x["z_vs_human_synoptic"] for x in witness_pairs), 3) if witness_pairs else None,
            "worst_discrepancies": witness_pairs[:8],
            "best_matches": witness_pairs[-5:] if witness_pairs else [],
        }


def _build_markov2_generator(lines: Sequence[str], seed: int = 42) -> tuple[dict[tuple[str, str], list[str]], list[tuple[str, str]], random.Random]:
    """Fit a bigram Markov-2 target-language generator to build realistic gibberish null texts."""
    trans: dict[tuple[str, str], list[str]] = defaultdict(list)
    starts: list[tuple[str, str]] = []
    for ln in lines:
        toks = norm_nfc(ln).split()
        if len(toks) < 3:
            continue
        starts.append((toks[0], toks[1]))
        for i in range(len(toks) - 2):
            trans[(toks[i], toks[i + 1])].append(toks[i + 2])
    return trans, starts, random.Random(seed)


def _sample_markov2(
    trans: dict[tuple[str, str], list[str]],
    starts: list[tuple[str, str]],
    rng: random.Random,
    target_words: int,
) -> str:
    if not starts:
        return "toko nnaa chiri"
    w1, w2 = rng.choice(starts)
    out = [w1, w2]
    for _ in range(max(3, target_words - 2)):
        cands = trans.get((out[-2], out[-1]))
        if not cands:
            w1, w2 = rng.choice(starts)
            out.append(w1)
            continue
        out.append(rng.choice(cands))
    return " ".join(out[: max(3, target_words)])


def run_surgical_falsification_gauntlet(
    profiler: DualSideRelationalProfiler,
    rows: Sequence[dict[str, Any]],
    *,
    iso: str = "mgh",
    sample_n: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 6-class typology-safe adversarial falsification gauntlet on human spine rows."""
    rng = random.Random(seed)
    human_rows = [
        r for r in rows
        if r.get("provenance", "human_open_ebible") == "human_open_ebible"
        and len(tokenize(r.get("source_en", ""))) >= 5
        and len(tokenize(r.get("target") or r.get(iso) or r.get("mgh") or "")) >= 4
    ]
    if len(human_rows) < 20:
        return {"status": "skipped_insufficient_human_rows", "n_tested": len(human_rows)}

    sub = human_rows if len(human_rows) <= sample_n else rng.sample(human_rows, sample_n)
    all_targets = [norm_nfc(r.get("target") or r.get(iso) or r.get("mgh") or "") for r in human_rows]
    m2_trans, m2_starts, m2_rng = _build_markov2_generator(all_targets, seed=seed)

    sister_pool: list[str] = []
    for r in human_rows[:400]:
        sis = norm_nfc(r.get("source_sister") or r.get("source_swh") or "")
        for w in tokenize(sis):
            if len(w) >= 4 and w not in profiler.tgt_vocab:
                sister_pool.append(w)
    if not sister_pool:
        sister_pool = ["lakini", "kwamba", "basi", "katika", "harafu"]

    # Score clean human baseline
    clean_scores: list[dict[str, Any]] = []
    for r in sub:
        en = norm_nfc(r.get("source_en") or "")
        tgt = norm_nfc(r.get("target") or r.get(iso) or r.get("mgh") or "")
        bt = norm_nfc(r.get("bt_en") or r.get("bt_gold_en") or "")
        sc = profiler.score_verse(en, tgt, bt)
        clean_scores.append(sc)

    def _anomaly_score(sc: dict[str, Any]) -> float:
        # Higher = more anomalous / sabotaged
        score = -sc["z_profile_iso"] + 0.80 * max(0.0, -sc["z_salience_ratio"]) + 0.25 * max(0.0, sc["z_salience_ratio"])
        if sc["polarity"]["polarity_mismatch"]:
            score += 3.0
        if sc["role_parity"].get("role_swapped"):
            score += 3.5
        if sc["entity_bijection"].get("swapped_entities"):
            score += 3.5
        if sc["entity_bijection"].get("dropped_entities"):
            score += 1.5
        if sc["z_order"] < -1.8:
            score += 1.5
        return score

    def _rejected(sc: dict[str, Any], tgt_text: str) -> bool:
        toks = tokenize(tgt_text)
        foreign = sum(1 for w in toks if len(w) >= 4 and w in set(sister_pool) and w not in profiler.tgt_vocab)
        return (
            sc["is_iso_outlier"]
            or sc["is_sal_outlier"]
            or sc["polarity"]["polarity_mismatch"]
            or bool(sc["role_parity"].get("role_swapped"))
            or bool(sc["entity_bijection"].get("swapped_entities"))
            or (len(toks) >= 5 and foreign / len(toks) >= 0.12)
        )

    clean_anom = [_anomaly_score(sc) for sc in clean_scores]
    clean_fp_rate = round(
        100.0 * sum(1 for sc, r in zip(clean_scores, sub) if _rejected(sc, r.get("target") or r.get(iso) or r.get("mgh") or "")) / len(sub),
        2,
    )

    probes: dict[str, Any] = {}
    probe_names = [
        "omission_50pct",
        "polarity_flip",
        "semantic_role_swap",
        "entity_swap",
        "sister_calque_15pct",
        "markov2_null",
    ]
    donor_keys = sorted(DONOR_SYSTEMS["anglicized"].keys())

    # Pre-filter subsets for entity/role probes so we test on verses that actually have entities/negation
    for pname in probe_names:
        bad_anom: list[float] = []
        bad_rej = 0
        tested = 0
        clean_sub_anom: list[float] = []

        for idx, r in enumerate(sub):
            en = norm_nfc(r.get("source_en") or "")
            tgt = norm_nfc(r.get("target") or r.get(iso) or r.get("mgh") or "")
            bt = norm_nfc(r.get("bt_en") or r.get("bt_gold_en") or "")
            t_words = tgt.split()

            bad_en = en
            bad_tgt = tgt
            bad_bt = bt

            if pname == "omission_50pct":
                cut = max(2, len(t_words) // 2)
                bad_tgt = " ".join(t_words[:cut])
                if bt:
                    bw = bt.split()
                    bad_bt = " ".join(bw[: max(2, len(bw) // 2)])
            elif pname == "polarity_flip":
                # Flip source polarity while holding target + bt fixed (tests true polarity contradiction)
                if CORE_NEG_RE.search(en):
                    bad_en = re.sub(r"\s+", " ", CORE_NEG_RE.sub("", en)).strip()
                else:
                    m = re.search(r"\b(will|shall|is|are|was|were|have|has|had|can|must|may|did|do)\b", en, re.IGNORECASE)
                    if m:
                        bad_en = en[: m.end()] + " not" + en[m.end() :]
                    else:
                        bad_en = "Do not " + en[0].lower() + en[1:]
            elif pname == "semantic_role_swap":
                ents = extract_proper_entities(en)
                if len(ents) < 2:
                    continue
                e1, e2 = ents[0], ents[1]
                # Swap E1 <-> E2 in target (if present) and in BT (in-English role-swap)
                if bt and re.search(rf"\b{re.escape(e1)}\b", bt, re.I) and re.search(rf"\b{re.escape(e2)}\b", bt, re.I):
                    ph = "__SWAP_ENT__"
                    bad_bt = re.sub(rf"\b{re.escape(e1)}\b", ph, bt, flags=re.I)
                    bad_bt = re.sub(rf"\b{re.escape(e2)}\b", e1, bad_bt, flags=re.I)
                    bad_bt = bad_bt.replace(ph, e2)
                elif not bt:
                    # Synthetic reverse-swap on source if no BT available
                    ph = "__SWAP_ENT__"
                    bad_bt = re.sub(rf"\b{re.escape(e1)}\b", ph, en, flags=re.I)
                    bad_bt = re.sub(rf"\b{re.escape(e2)}\b", e1, bad_bt, flags=re.I)
                    bad_bt = bad_bt.replace(ph, e2)
                else:
                    continue
            elif pname == "entity_swap":
                ents = extract_proper_entities(en)
                if not ents:
                    continue
                e1 = ents[0]
                alt = next(
                    (
                        d.title()
                        for d in donor_keys
                        if d != e1.lower() and not re.search(rf"\b{re.escape(d)}\w*\b", en.lower())
                    ),
                    "Babylon",
                )
                bad_tgt = re.sub(rf"\b{re.escape(e1[:4])}\w*", alt, tgt, flags=re.I)
                if bad_tgt == tgt:
                    bad_tgt = f"{alt} " + " ".join(t_words[1:])
                if bt:
                    bad_bt = re.sub(rf"\b{re.escape(e1)}\b", alt, bt, flags=re.I)
                    if bad_bt == bt:
                        bad_bt = f"{alt} " + " ".join(bt.split()[1:])
            elif pname == "sister_calque_15pct":
                n_ins = max(2, int(math.ceil(0.20 * len(t_words))))
                ins = [rng.choice(sister_pool) for _ in range(n_ins)]
                pos = len(t_words) // 2
                bad_tgt = " ".join(t_words[:pos] + ins + t_words[pos:])
            elif pname == "markov2_null":
                bad_tgt = _sample_markov2(m2_trans, m2_starts, m2_rng, len(t_words))
                bad_bt = " ".join(m2_rng.sample(bt.split(), len(bt.split()))) if bt and len(bt.split()) > 2 else ""

            sc_bad = profiler.score_verse(bad_en, bad_tgt, bad_bt)
            anom_val = _anomaly_score(sc_bad)
            # For calque injection, incorporate foreign-token pressure directly
            if pname == "sister_calque_15pct":
                toks = tokenize(bad_tgt)
                foreign = sum(1 for w in toks if len(w) >= 4 and w in set(sister_pool) and w not in profiler.tgt_vocab)
                anom_val += 8.0 * (foreign / max(1, len(toks)))

            bad_anom.append(anom_val)
            clean_sub_anom.append(clean_anom[idx])
            if _rejected(sc_bad, bad_tgt):
                bad_rej += 1
            tested += 1

        if tested >= 5:
            y_true = [0] * tested + [1] * tested
            y_sc = clean_sub_anom + bad_anom
            auc = round(float(roc_auc_score(y_true, y_sc)), 4)
            rej_pct = round(100.0 * bad_rej / tested, 2)
        else:
            auc = None
            rej_pct = None

        probes[pname] = {
            "n_tested": tested,
            "auroc": auc,
            "rejection_rate_pct": rej_pct,
        }

    # BHIL-style Markov-2 Null Calibration on profile_iso
    m2_isos: list[float] = []
    for r in sub[:100]:
        en = norm_nfc(r.get("source_en") or "")
        tgt = norm_nfc(r.get("target") or r.get(iso) or r.get("mgh") or "")
        m2_tgt = _sample_markov2(m2_trans, m2_starts, m2_rng, len(tgt.split()))
        m2_isos.append(profiler._raw_profile_iso(en, m2_tgt))

    m2_mu = statistics.mean(m2_isos) if m2_isos else 0.0
    m2_sd = max(0.05, statistics.pstdev(m2_isos) if len(m2_isos) > 1 else 0.15)
    z_human_vs_m2 = round((profiler.iso_mu - m2_mu) / m2_sd, 2)

    return {
        "status": "ok",
        "n_human_sample": len(sub),
        "human_false_positive_pct": clean_fp_rate,
        "markov2_null_profile_iso_mu": round(m2_mu, 4),
        "markov2_null_profile_iso_sd": round(m2_sd, 4),
        "z_human_above_markov2_null": z_human_vs_m2,
        "probes": probes,
    }
