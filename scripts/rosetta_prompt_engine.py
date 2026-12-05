#!/usr/bin/env python3
"""Language-Agnostic Prompt, AQU-2727 Char-Ngram Cover Retrieval, and Pure-Statistical
Subword-IBM1 Literal Back-Translation Engine for Project Rosetta.

Works identically on full-NT pilots (e.g. mgh) and ultra-low-resource MTOB packs (e.g. gju).
Zero pretrained weights. Pure CPU. Strict zero-leakage chapter filtering.
"""
from __future__ import annotations

import csv
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

WORD_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)
NUM_RE = re.compile(r"\b\d+(?:,\d+)*\b")
CAP_ENTITY_RE = re.compile(r"(?<![.!?]\s)\b([A-Z][a-z]{2,})\b")

EN_STOPWORDS = {
    "the", "and", "of", "to", "in", "that", "he", "for", "it", "with", "as", "his",
    "they", "be", "at", "one", "have", "this", "from", "by", "not", "but", "what",
    "all", "were", "we", "when", "your", "can", "said", "there", "use", "an", "each",
    "which", "she", "do", "how", "their", "if", "will", "up", "other", "about", "out",
    "many", "then", "them", "these", "so", "some", "her", "would", "make", "like",
    "him", "into", "has", "two", "more", "go", "no", "way", "could", "my", "than",
    "been", "who", "its", "now", "did", "down", "day", "also", "are", "was", "is",
    "you", "shall", "unto", "upon", "him", "her", "our", "us", "me", "i", "or", "on",
    "a", "am", "had", "may", "nor", "yet", "because", "before", "after", "over",
    "through", "against", "among", "between", "under", "again", "very", "even",
}

NEGATION_WORDS_EN = {
    "not", "never", "no", "none", "nothing", "neither", "nor", "nobody",
    "nowhere", "without", "cannot", "can't", "don't", "doesn't", "didn't",
    "won't", "wouldn't", "shouldn't", "isn't", "aren't", "wasn't", "weren't",
    "hasn't", "haven't", "hadn't", "shall not", "do not", "did not", "will not",
}


def norm_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join((text or "").split())).strip()


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(norm_nfc(text).lower())


def morph_views(toks: list[str]) -> list[str]:
    """Surface + 4-char morphological prefix/suffix stems."""
    out: list[str] = []
    for w in toks:
        out.append(w)
        if len(w) >= 5:
            out.append("p:" + w[:4])
            out.append("s:" + w[-4:])
    return out


def load_lexicon_tsv(lex_path: Path) -> list[tuple[str, str, int, float]]:
    if not lex_path.exists():
        return []
    entries: list[tuple[str, str, int, float]] = []
    with lex_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            s = norm_nfc(r.get("source_en", ""))
            t = norm_nfc(r.get("target", ""))
            if s and t:
                entries.append((s, t, int(float(r.get("co_count") or 1)), float(r.get("pmi") or 1.0)))
    return entries


class AQU2727Retriever:
    """Fast vectorized script-agnostic char n-gram retriever with greedy token-coverage bonus."""

    def __init__(self, records: Sequence[dict[str, Any]], key_field: str = "source_en"):
        self.records = list(records)
        self.key_field = key_field
        texts = [norm_nfc(r.get(key_field, "")) for r in self.records]
        min_df = 1 if len(self.records) < 200 else 2
        self.vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=min_df,
            max_features=60000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.mat = self.vec.fit_transform(texts) if any(texts) else None
        self.tok_sets = [set(tokenize(t)) - EN_STOPWORDS for t in texts]
        self.vrefs = [r.get("vref", "") for r in self.records]

    def retrieve_with_scores(
        self,
        query_text: str,
        k: int = 6,
        exclude_vref: str | None = None,
        exclude_chapter: str | None = None,
        pool_size: int = 40,
    ) -> list[tuple[dict[str, Any], float]]:
        if self.mat is None or not self.records:
            return []
        q_norm = norm_nfc(query_text)
        qv = self.vec.transform([q_norm])
        sims = (self.mat @ qv.T).toarray().ravel()
        if len(sims) == 0:
            return []
        top_n = min(pool_size, len(sims))
        cand_idx = np.argpartition(-sims, top_n - 1)[:top_n]
        cand_idx = cand_idx[np.argsort(-sims[cand_idx])]

        q_toks = set(tokenize(q_norm)) - EN_STOPWORDS
        covered: set[str] = set()
        picked: list[tuple[int, float]] = []

        valid = []
        for idx in cand_idx:
            vr = self.vrefs[idx]
            if exclude_vref and vr == exclude_vref:
                continue
            if exclude_chapter and vr and vr.split(":")[0] == exclude_chapter:
                continue
            valid.append(int(idx))

        for _ in range(min(k, len(valid))):
            best_i = -1
            best_score = -1e9
            for idx in valid:
                if any(pi == idx for pi, _ in picked):
                    continue
                base_sim = float(sims[idx])
                new_cov = len((self.tok_sets[idx] & q_toks) - covered) / max(len(q_toks), 1) if q_toks else 0.0
                sc = base_sim + 0.35 * new_cov
                if sc > best_score:
                    best_score = sc
                    best_i = idx
            if best_i < 0:
                break
            picked.append((best_i, float(sims[best_i])))
            covered |= (self.tok_sets[best_i] & q_toks)

        return [(self.records[i], sim) for i, sim in picked]

    def retrieve(
        self,
        query_text: str,
        k: int = 6,
        exclude_vref: str | None = None,
        exclude_chapter: str | None = None,
        pool_size: int = 40,
    ) -> list[dict[str, Any]]:
        return [r for r, _ in self.retrieve_with_scores(query_text, k, exclude_vref, exclude_chapter, pool_size)]


class StatisticalSubwordIBM1:
    """Pure-statistical bidirectional Subword-IBM1 aligner & literal back-translator."""

    def __init__(self, n_iter: int = 4):
        self.n_iter = n_iter
        self.t_fwd: dict[str, dict[str, float]] = {}
        self.t_rev: dict[str, dict[str, float]] = {}
        self.src_df: Counter[str] = Counter()
        self.tgt_df: Counter[str] = Counter()
        self.n_docs: int = 0

    @staticmethod
    def _train_ibm1(src_sents: list[list[str]], tgt_sents: list[list[str]], n_iter: int) -> dict[str, dict[str, float]]:
        co: dict[str, set[str]] = defaultdict(set)
        for s_toks, t_toks in zip(src_sents, tgt_sents):
            s_aug = ["<NULL>"] + s_toks
            for sw in s_aug:
                co[sw].update(t_toks)
        t_prob: dict[str, dict[str, float]] = {
            sw: {tw: 1.0 / max(len(tws), 1) for tw in tws}
            for sw, tws in co.items()
        }
        for _ in range(n_iter):
            counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
            totals: dict[str, float] = defaultdict(float)
            for s_toks, t_toks in zip(src_sents, tgt_sents):
                s_aug = ["<NULL>"] + s_toks
                for tw in t_toks:
                    z = sum(t_prob.get(sw, {}).get(tw, 1e-7) for sw in s_aug)
                    if z <= 0.0:
                        continue
                    for sw in s_aug:
                        p = t_prob.get(sw, {}).get(tw, 1e-7) / z
                        counts[sw][tw] += p
                        totals[sw] += p
            new_t: dict[str, dict[str, float]] = {}
            for sw, tw_map in counts.items():
                tot = totals[sw] + 1e-9
                kept = {tw: c / tot for tw, c in tw_map.items() if (c / tot) >= 0.005}
                if kept:
                    s_k = sum(kept.values())
                    new_t[sw] = {tw: v / s_k for tw, v in kept.items()}
            t_prob = new_t
        return t_prob

    def fit(self, src_texts: Sequence[str], tgt_texts: Sequence[str]) -> "StatisticalSubwordIBM1":
        self.n_docs = len(src_texts)
        src_toks_list = [tokenize(s) for s in src_texts]
        tgt_toks_list = [tokenize(t) for t in tgt_texts]
        for s in src_toks_list:
            self.src_df.update(set(s))
        for t in tgt_toks_list:
            self.tgt_df.update(set(t))
        self.t_fwd = self._train_ibm1(src_toks_list, tgt_toks_list, self.n_iter)
        tgt_morph_list = [morph_views(t) for t in tgt_toks_list]
        self.t_rev = self._train_ibm1(tgt_morph_list, src_toks_list, self.n_iter)
        return self

    def glossary_hints(self, src_text: str, max_terms: int = 10) -> list[tuple[str, str]]:
        toks = tokenize(src_text)
        seen: set[str] = set()
        hints: list[tuple[float, str, str]] = []
        min_df = 1 if self.n_docs < 200 else 3
        for w in toks:
            if w in seen or w in EN_STOPWORDS or len(w) < 3:
                continue
            seen.add(w)
            df = self.src_df.get(w, 0)
            if df < min_df:
                continue
            cands = self.t_fwd.get(w)
            if not cands:
                continue
            best_t, prob = max(cands.items(), key=lambda kv: kv[1])
            if prob >= 0.18 and len(best_t) >= 3:
                idf = math.log((self.n_docs + 1.0) / (df + 1.0))
                hints.append((prob * idf, w, best_t))
        hints.sort(reverse=True)
        return [(w, t) for _, w, t in hints[:max_terms]]

    def literal_backtranslate(self, tgt_text: str) -> dict[str, Any]:
        toks = tokenize(tgt_text)
        glosses: list[str] = []
        aligned_count = 0
        conf_sum = 0.0
        for w in toks:
            views = morph_views([w])
            best_s = ""
            best_p = 0.0
            for v in views:
                cands = self.t_rev.get(v)
                if not cands:
                    continue
                sw, p = max(cands.items(), key=lambda kv: kv[1])
                weight = 1.0 if v == w else 0.72
                if p * weight > best_p:
                    best_p = p * weight
                    best_s = sw
            if best_s and best_p >= 0.08:
                glosses.append(best_s)
                aligned_count += 1
                conf_sum += best_p
            else:
                glosses.append(f"[{w}]")
        n = max(len(toks), 1)
        return {
            "literal_en": " ".join(glosses),
            "aligned_ratio": round(aligned_count / n, 4),
            "mean_conf": round(conf_sum / n, 4),
            "n_tokens": len(toks),
        }

    def score_pair(self, src_text: str, tgt_text: str) -> dict[str, float]:
        s_toks = [w for w in tokenize(src_text) if w not in EN_STOPWORDS and len(w) >= 3]
        t_toks = tokenize(tgt_text)
        t_views = morph_views(t_toks)
        min_df = 1 if self.n_docs < 200 else 2

        if not s_toks or not t_toks:
            return {
                "stat_src_recall": 0.0,
                "stat_tgt_precision": 0.0,
                "stat_ibm1_ll": -10.0,
                "stat_unaligned_rate": 1.0,
            }

        known_s = 0
        recalled_s = 0.0
        ll_sum = 0.0
        for sw in s_toks:
            if self.src_df.get(sw, 0) < min_df:
                continue
            known_s += 1
            best_rev = max((self.t_rev.get(tv, {}).get(sw, 0.0) for tv in t_views), default=0.0)
            best_fwd = max((self.t_fwd.get(sw, {}).get(tw, 0.0) for tw in t_toks), default=0.0)
            best = max(best_rev, best_fwd)
            if best >= 0.06:
                recalled_s += 1.0
            elif best >= 0.02:
                recalled_s += 0.5
            ll_sum += math.log(max(best, 1e-4))

        src_recall = recalled_s / max(known_s, 1) if known_s > 0 else 1.0
        ibm1_ll = ll_sum / max(known_s, 1) if known_s > 0 else -2.0

        s_all = set(tokenize(src_text))
        t_content = [tw for tw in t_toks if len(tw) >= 4 and self.tgt_df.get(tw, 0) >= min_df]
        if t_content:
            explained = 0
            for tw in t_content:
                tvs = morph_views([tw])
                hit = any(
                    any(self.t_rev.get(tv, {}).get(sw, 0.0) >= 0.05 for sw in s_all)
                    for tv in tvs
                ) or any(self.t_fwd.get(sw, {}).get(tw, 0.0) >= 0.05 for sw in s_all)
                if hit:
                    explained += 1
            tgt_prec = explained / len(t_content)
        else:
            tgt_prec = 1.0

        unknown_t = sum(
            1 for tw in t_toks
            if self.tgt_df.get(tw, 0) == 0
            and ("p:" + tw[:4]) not in self.t_rev
            and ("s:" + tw[-4:]) not in self.t_rev
        )
        unaligned_rate = unknown_t / max(len(t_toks), 1)

        return {
            "stat_src_recall": round(src_recall, 4),
            "stat_tgt_precision": round(tgt_prec, 4),
            "stat_ibm1_ll": round(ibm1_ll, 4),
            "stat_unaligned_rate": round(unaligned_rate, 4),
        }


def build_forward_prompt(
    en_text: str,
    sister_text: str,
    exemplars: Sequence[dict[str, Any]],
    glossary: Sequence[tuple[str, str]],
    target_name: str = "Makhuwa-Meetto",
    target_iso: str = "mgh",
    sister_name: str = "Swahili",
    sister_tag: str = "SWH",
    grammar_notes: str | None = None,
    repair_note: str | None = None,
) -> str:
    tgt_tag = target_iso.upper()
    sister_clause = f" and {sister_name}" if sister_text or sister_name else ""
    lines = [
        f"Translate faithfully and naturally from English{sister_clause} into {target_name} ({target_iso}). Output only the {target_name} verse inside <translation>...</translation>."
    ]
    if grammar_notes:
        lines.append(f"GRAMMAR & DIALECT NOTES:\n{grammar_notes.strip()}")
    if repair_note:
        lines.append(f"IMPORTANT QA GUIDANCE: {repair_note}")
    lines.append("")
    for ex in exemplars:
        lines.append(f"EN: {norm_nfc(ex.get('source_en', ''))}")
        if ex.get("source_sister"):
            lines.append(f"{sister_tag}: {norm_nfc(ex.get('source_sister', ''))}")
        lines.append(f"{tgt_tag}: <translation>{norm_nfc(ex.get('target', ''))}</translation>")
        lines.append("")
    if glossary:
        g_str = "; ".join(f"{s}={t}" for s, t in glossary)
        lines.append(f"GLOSSARY: {g_str}")
    lines.append(f"EN: {norm_nfc(en_text)}")
    if sister_text:
        lines.append(f"{sister_tag}: {norm_nfc(sister_text)}")
    lines.append(f"{tgt_tag}: <translation>")
    return "\n".join(lines)


def build_reverse_prompt(
    tgt_text: str,
    exemplars: Sequence[dict[str, Any]],
    target_name: str = "Makhuwa-Meetto",
    target_iso: str = "mgh",
) -> str:
    """Strictly BLIND reverse back-translation prompt (NO vref, NO book/chapter, NO sister pivot!)."""
    tgt_tag = target_iso.upper()
    lines = [
        f"Back-translate literally and faithfully from {target_name} ({target_iso}) into English. Translate only what is written in {target_name} without guessing omitted ideas. Output only English inside <english>...</english>.",
        "",
    ]
    for ex in exemplars:
        lines.append(f"{tgt_tag}: {norm_nfc(ex.get('target', ''))}")
        lines.append(f"EN: <english>{norm_nfc(ex.get('source_en', ''))}</english>")
        lines.append("")
    lines.append(f"{tgt_tag}: {norm_nfc(tgt_text)}")
    lines.append("EN: <english>")
    return "\n".join(lines)
