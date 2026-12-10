#!/usr/bin/env python3
"""Project Rosetta — Biblical Proper-Noun Transliteration Convention Engine (Onomasticon).

Automatically detects which of the 6 global biblical proper-noun convention systems
a low-resource language follows from even 15-30 observed seed spellings:
  1. islamic_arabic   (Ibrahim, Musa, Dawud, Isa, Maryam, Sulayman, Yusuf, Nuh, Fir'awn, Misr)
  2. semitic_hebraic  (Avraham, Moshe, David, Yeshua, Miryam, Shelomo, Yosef, Noach, Yerushalayim)
  3. anglicized       (Abraham, Moses, David, Jesus, Mary, Solomon, Joseph, Noah, Pharaoh, Egypt)
  4. lusophone_latin  (Abraao, Moises, Davi, Jesus, Maria, Salomao, Jose, Noe, Farao, Egito)
  5. swahili_bantu    (Ibrahimu, Musa, Daudi, Yesu, Mariamu, Sulemani, Yusufu, Nuhu, Farao, Misri)
  6. francophone      (Abraham, Moise, David, Jesus, Marie, Salomon, Joseph, Noe, Pharaon, Egypte)

Also learns empirical target-language phonotactic adaptation rules (e.g. Bantu noun-class
prefixes, final epenthetic vowels, consonant-cluster repair) and audits an entire 66-book
corpus for cross-book proper-noun spelling drift!
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# 30 diagnostic anchor names across the 6 canonical biblical donor convention systems
DONOR_SYSTEMS: dict[str, dict[str, str]] = {
    "anglicized": {
        "abraham": "abraham", "moses": "moses", "david": "david", "jesus": "jesus",
        "mary": "mary", "john": "john", "peter": "peter", "paul": "paul",
        "joseph": "joseph", "jacob": "jacob", "isaac": "isaac", "pharaoh": "pharaoh",
        "egypt": "egypt", "jerusalem": "jerusalem", "israel": "israel", "isaiah": "isaiah",
        "jeremiah": "jeremiah", "elijah": "elijah", "solomon": "solomon", "noah": "noah",
        "aaron": "aaron", "satan": "satan", "babylon": "babylon", "assyria": "assyria",
        "jordan": "jordan", "galilee": "galilee", "judah": "judah", "daniel": "daniel",
        "jonah": "jonah", "adam": "adam",
    },
    "islamic_arabic": {
        "abraham": "ibrahim", "moses": "musa", "david": "dawud", "jesus": "isa",
        "mary": "maryam", "john": "yahya", "peter": "butrus", "paul": "bulus",
        "joseph": "yusuf", "jacob": "yaqub", "isaac": "ishaq", "pharaoh": "firaun",
        "egypt": "misr", "jerusalem": "alquds", "israel": "israil", "isaiah": "shaya",
        "jeremiah": "armiya", "elijah": "ilyas", "solomon": "sulayman", "noah": "nuh",
        "aaron": "harun", "satan": "shaytan", "babylon": "babil", "assyria": "ashur",
        "jordan": "urdun", "galilee": "jalil", "judah": "yahuda", "daniel": "daniyal",
        "jonah": "yunus", "adam": "adam",
    },
    "semitic_hebraic": {
        "abraham": "avraham", "moses": "moshe", "david": "david", "jesus": "yeshua",
        "mary": "miryam", "john": "yochanan", "peter": "kefa", "paul": "shaul",
        "joseph": "yosef", "jacob": "yaakov", "isaac": "yitzchak", "pharaoh": "paroh",
        "egypt": "mitzrayim", "jerusalem": "yerushalayim", "israel": "yisrael", "isaiah": "yeshayahu",
        "jeremiah": "yirmeyahu", "elijah": "eliyahu", "solomon": "shelomo", "noah": "noach",
        "aaron": "aharon", "satan": "satan", "babylon": "bavel", "assyria": "ashur",
        "jordan": "yarden", "galilee": "galil", "judah": "yehudah", "daniel": "daniyel",
        "jonah": "yonah", "adam": "adam",
    },
    "lusophone_latin": {
        "abraham": "abraao", "moses": "moises", "david": "davi", "jesus": "jesus",
        "mary": "maria", "john": "joao", "peter": "pedro", "paul": "paulo",
        "joseph": "jose", "jacob": "jaco", "isaac": "isaque", "pharaoh": "farao",
        "egypt": "egito", "jerusalem": "jerusalem", "israel": "israel", "isaiah": "isaias",
        "jeremiah": "jeremias", "elijah": "elias", "solomon": "salomao", "noah": "noe",
        "aaron": "arao", "satan": "satanas", "babylon": "babilonia", "assyria": "assiria",
        "jordan": "jordao", "galilee": "galileia", "judah": "juda", "daniel": "daniel",
        "jonah": "jonas", "adam": "adao",
    },
    "swahili_bantu": {
        "abraham": "ibrahimu", "moses": "musa", "david": "daudi", "jesus": "yesu",
        "mary": "mariamu", "john": "yohana", "peter": "petro", "paul": "paulo",
        "joseph": "yusufu", "jacob": "yakobo", "isaac": "isaka", "pharaoh": "farao",
        "egypt": "misri", "jerusalem": "yerusalemu", "israel": "israeli", "isaiah": "isaya",
        "jeremiah": "yeremia", "elijah": "eliya", "solomon": "sulemani", "noah": "nuhu",
        "aaron": "haruni", "satan": "shetani", "babylon": "babeli", "assyria": "ashuru",
        "jordan": "yordani", "galilee": "galilaya", "judah": "yuda", "daniel": "danieli",
        "jonah": "yona", "adam": "adamu",
    },
    "francophone": {
        "abraham": "abraham", "moses": "moise", "david": "david", "jesus": "jesus",
        "mary": "marie", "john": "jean", "peter": "pierre", "paul": "paul",
        "joseph": "joseph", "jacob": "jacob", "isaac": "isaac", "pharaoh": "pharaon",
        "egypt": "egypte", "jerusalem": "jerusalem", "israel": "israel", "isaiah": "esaie",
        "jeremiah": "jeremie", "elijah": "elie", "solomon": "salomon", "noah": "noe",
        "aaron": "aaron", "satan": "satan", "babylon": "babylone", "assyria": "assyrie",
        "jordan": "jourdain", "galilee": "galilee", "judah": "juda", "daniel": "daniel",
        "jonah": "jonas", "adam": "adam",
    },
    "south_asian_hindustani": {
        "abraham": "ibrahim", "moses": "musa", "david": "daud", "jesus": "yisu",
        "mary": "mariyam", "john": "yahya", "peter": "patras", "paul": "paulus",
        "joseph": "yusuf", "jacob": "yaqub", "isaac": "ishaq", "pharaoh": "firaun",
        "egypt": "misr", "jerusalem": "yerushalem", "israel": "israil", "isaiah": "yasayah",
        "jeremiah": "yarmiyah", "elijah": "eliyas", "solomon": "sulaiman", "noah": "nuh",
        "aaron": "harun", "satan": "shaitan", "babylon": "babil", "assyria": "ashur",
        "jordan": "yordan", "galilee": "galil", "judah": "yahudah", "daniel": "daniyel",
        "jonah": "yunus", "adam": "adam", "god": "khuda",
    },
}


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def norm_sim(a: str, b: str) -> float:
    a, b = strip_accents(a), strip_accents(b)
    d = levenshtein(a, b)
    return 1.0 - (d / max(len(a), len(b), 1))


def extract_observed_names(rows: list[dict[str, Any]], src_key: str = "source_en", tgt_key: str = "target") -> dict[str, list[tuple[str, int]]]:
    """Co-occurrence proper-noun aligner: finds target-language spellings for all 30 diagnostic names."""
    anchors = list(DONOR_SYSTEMS["anglicized"].keys())
    tok_re = re.compile(r"[^\W\d_]+", re.UNICODE)

    # All known donor variants for rough phonetic filter so we never match random function words
    donor_variants: dict[str, list[str]] = defaultdict(list)
    for sys_map in DONOR_SYSTEMS.values():
        for k, v in sys_map.items():
            donor_variants[k].append(v)

    co_counts: dict[str, Counter[str]] = defaultdict(Counter)
    src_counts: Counter[str] = Counter()
    tgt_counts: Counter[str] = Counter()

    for r in rows:
        s_toks = set(tok_re.findall((r.get(src_key) or "").lower()))
        t_raw = tok_re.findall(r.get(tgt_key) or "")
        t_toks = {w.lower() for w in t_raw if len(w) >= 3}
        for t in t_toks:
            tgt_counts[t] += 1
        for a in anchors:
            if a in s_toks:
                src_counts[a] += 1
                for t in t_toks:
                    # Only count phonetically plausible target candidates (sim >= 0.35 to ANY donor variant)
                    if max(norm_sim(t, dv) for dv in donor_variants[a]) >= 0.38:
                        co_counts[a][t] += 1

    observed: dict[str, list[tuple[str, int]]] = {}
    for a, cnts in co_counts.items():
        if src_counts[a] < 2:
            continue
        # Rank by co-occurrence * phonetic closeness / sqrt(tgt_freq)
        ranked = []
        for tw, c in cnts.items():
            if c < 2:
                continue
            psim = max(norm_sim(tw, dv) for dv in donor_variants[a])
            score = (c / src_counts[a]) * (psim ** 1.5)
            ranked.append((score, tw, c))
        ranked.sort(reverse=True)
        if ranked:
            observed[a] = [(tw, c) for _, tw, c in ranked[:4]]
    return observed


def classify_convention_systems(observed: dict[str, list[tuple[str, int]]]) -> dict[str, Any]:
    """Score each of the 6 donor systems + infer target phonotactic adaptation rules."""
    sys_scores: dict[str, list[float]] = defaultdict(list)
    per_name_best: dict[str, dict[str, Any]] = {}

    # Detect Bantu/target phonotactic patterns
    final_vowel_hits = 0
    prefix_hits: Counter[str] = Counter()
    total_names = 0

    for anchor, cands in observed.items():
        top_form, top_cnt = cands[0]
        total_names += 1
        if top_form[-1] in "aeiou":
            final_vowel_hits += 1
        scores_here = {}
        for sys_name, sys_map in DONOR_SYSTEMS.items():
            donor = sys_map[anchor]
            # Strip 1-char Bantu noun-class prefix (a-/u-/w-/n-) when testing root similarity too
            sim_raw = norm_sim(top_form, donor)
            sim_nopref = norm_sim(top_form[1:], donor) if len(top_form) > 4 else sim_raw
            if sim_nopref > sim_raw + 0.08:
                prefix_hits[top_form[0] + "-"] += 1
            sim = max(sim_raw, 0.96 * sim_nopref)
            sys_scores[sys_name].append(sim)
            scores_here[sys_name] = round(sim, 3)

        best_sys = max(scores_here.items(), key=lambda kv: kv[1])[0]
        per_name_best[anchor] = {
            "observed_top": top_form,
            "count": top_cnt,
            "variants": cands,
            "best_donor": best_sys,
            "donor_sims": scores_here,
        }

    ranking = sorted(
        [(sys_name, round(sum(v) / max(len(v), 1), 4), len(v)) for sys_name, v in sys_scores.items()],
        key=lambda x: -x[1],
    )
    return {
        "anchors_matched": total_names,
        "system_ranking": [{"system": s, "mean_similarity": sc, "n": n} for s, sc, n in ranking],
        "primary_convention": ranking[0][0] if ranking else "unknown",
        "secondary_convention": ranking[1][0] if len(ranking) > 1 else "unknown",
        "phonotactics": {
            "final_open_vowel_rate": round(final_vowel_hits / max(total_names, 1), 3),
            "observed_noun_class_prefixes": prefix_hits.most_common(5),
        },
        "per_anchor": per_name_best,
    }


def _extract_target_for_fission(r: dict[str, Any]) -> str:
    if r.get("target"):
        return str(r["target"])
    if r.get("mgh"):
        return str(r["mgh"])
    for k, v in r.items():
        if len(k) == 3 and k not in ("iso", "src") and isinstance(v, str) and v.strip():
            return v
    return ""


def audit_corpus_name_fission(rows: list[dict[str, Any]], observed_human: dict[str, list[tuple[str, int]]]) -> list[dict[str, Any]]:
    """Detect cross-book proper-noun spelling fission (e.g. Sennacheribi vs Sennaceribee, Nluku vs Nlhuku)."""
    tok_re = re.compile(r"\b([A-Z][a-z]{3,})\b")
    cap_counts: Counter[str] = Counter()
    for r in rows:
        # Skip sentence-initial words to isolate true proper nouns
        txt = _extract_target_for_fission(r)
        for m in tok_re.finditer(txt):
            if m.start() > 2 and txt[m.start() - 2] not in ".!?\"“":
                cap_counts[m.group(1)] += 1

    # Cluster frequent capitalized nouns within Levenshtein <= 2 (classic spelling fission!)
    freq_nouns = [w for w, c in cap_counts.most_common(400) if c >= 3]
    visited: set[str] = set()
    fissions: list[dict[str, Any]] = []
    for i, w1 in enumerate(freq_nouns):
        if w1 in visited:
            continue
        cluster = [(w1, cap_counts[w1])]
        for w2 in freq_nouns[i + 1:]:
            if w2 in visited or w1[0] != w2[0]:
                continue
            d = levenshtein(w1.lower(), w2.lower())
            if d == 1 or (d == 2 and min(len(w1), len(w2)) >= 7):
                cluster.append((w2, cap_counts[w2]))
                visited.add(w2)
        if len(cluster) >= 2:
            visited.add(w1)
            cluster.sort(key=lambda x: -x[1])
            fissions.append({
                "canonical_candidate": cluster[0][0],
                "variants": cluster,
                "total_occurrences": sum(c for _, c in cluster),
            })
    fissions.sort(key=lambda x: -x["total_occurrences"])
    return fissions[:40]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", default="mgh")
    ap.add_argument("--audit-corpus", type=Path, default=None, help="Optional whole-bible JSONL to audit for spelling fission")
    args = ap.parse_args()

    seed_path = ROOT / "data" / "languages" / args.iso / "seed_scripture.jsonl"
    human_rows = [json.loads(l) for l in seed_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    observed = extract_observed_names(human_rows)
    profile = classify_convention_systems(observed)

    print(f"\n=== Rosetta Onomasticon Profile for `{args.iso}` ({profile['anchors_matched']}/30 anchors matched) ===")
    for rank in profile["system_ranking"]:
        print(f"  {rank['system']:18s}: mean_sim = {rank['mean_similarity']:.4f}")
    print(f"  Primary Convention:   {profile['primary_convention']}  (Secondary: {profile['secondary_convention']})")
    print(f"  Phonotactics:         {profile['phonotactics']}")
    print("  Sample Anchor Spellings:")
    for k in list(profile["per_anchor"].keys())[:10]:
        a = profile["per_anchor"][k]
        print(f"    {k:12s} -> {a['observed_top']:14s} (n={a['count']:3d}, best_donor={a['best_donor']})")

    if args.audit_corpus and args.audit_corpus.exists():
        wb_rows = [json.loads(l) for l in args.audit_corpus.read_text(encoding="utf-8").splitlines() if l.strip()]
        fissions = audit_corpus_name_fission(wb_rows, observed)
        profile["spelling_fissions"] = fissions
        print(f"\n=== Cross-Book Proper-Noun Spelling Fission Audit ({len(fissions)} clusters found) ===")
        for f in fissions[:12]:
            print(f"  {f['canonical_candidate']:16s} : {f['variants']}")

    out_path = ROOT / "data" / "languages" / args.iso / "onomasticon_profile.json"
    out_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
