#!/usr/bin/env python3
"""
Phase 1 License-Aware Harvester & Empirical BSB Etymology Auditor for Anglish.

Builds a Project Rosetta Seed Pack under `data/languages/anglish/` using
cloud/deterministic CPU tools only (no local Linux GPUs, no hub upload).

Two-Lane Licensing Separation (Guardrail #3):
  - Lane 1 (verified_open -> tracked `lexicon.tsv`):
      * `trosel/English-to-Anglish-Dictionary` (MIT)
      * `anglisc.miraheze.org/wiki/Anglish_Wordbook` (CC BY-SA 4.0)
  - Lane 2 (reference_synthesized / copyrighted -> `.gitignore`'d `reference_only/`):
      * `pure-english/dictionary` (AGPL-3.0; etymology lookup + atomic glossary only)
      * `anglishsayings.substack.com` (Copyrighted; notes + `cloning_guard_sentences.txt`)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html as html_lib
import json
import re
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
LANG_DIR = ROOT / "data" / "languages" / "anglish"
RAW_DIR = LANG_DIR / "raw"
REF_DIR = LANG_DIR / "reference_only"
BSB_VREF_PATH = ROOT / "data" / "pivots" / "bsb_vref_map.json"

UA = "ProjectRosetta-AnglishHarvester/0.1"

SOURCES = {
    "trosel_csv": "https://raw.githubusercontent.com/trosel/English-to-Anglish-Dictionary/master/English-to-Anglish-dictionary.csv",
    "miraheze_sheets_csv": "https://docs.google.com/spreadsheets/d/1y8_11RDvuCRyUK_MXj5K7ZjccgCUDapsPDI5PjaEkMw/export?format=csv",
    "miraheze_api": "https://anglisc.miraheze.org/w/api.php?action=query&titles=Anglish_Wordbook&prop=revisions&rvprop=content&format=json",
    "pure_english_etymologies": "https://raw.githubusercontent.com/pure-english/dictionary/master/etymologies.json",
    "pure_english_eng_to_ang": "https://raw.githubusercontent.com/pure-english/dictionary/master/english_to_anglish.json",
    "pure_english_eng_to_ger": "https://raw.githubusercontent.com/pure-english/dictionary/master/english_to_germanic.json",
    "substack_post": "https://anglishsayings.substack.com/p/where-do-you-learn-anglish",
    "substack_feed": "https://anglishsayings.substack.com/feed",
}

# Pre-1066 Old English loans from Latin/Greek (largely ecclesiastical/cultural).
# Kept separate from post-1066 Norman/Latinate loans so the project brief can
# choose between Literary Pre-1066 Anglish and Strict ("Deep") Germanic Anglish.
PRE_1066_CHRISTIAN_LOANS: dict[str, dict[str, str]] = {
    "angel": {"oe_form": "engel", "deep_calque": "errandghost / bode / heavenbode"},
    "apostle": {"oe_form": "apostol", "deep_calque": "sendling / errandsend"},
    "bishop": {"oe_form": "bisceop", "deep_calque": "overseer / flockwarden"},
    "church": {"oe_form": "cirice", "deep_calque": "gathering / Godhouse / folkhouse"},
    "devil": {"oe_form": "dēofol", "deep_calque": "fiend / foulghost / accuser"},
    "priest": {"oe_form": "prēost", "deep_calque": "elder / altarwarden / offerer"},
    "sabbath": {"oe_form": "sabat", "deep_calque": "restday / seventhday"},
    "temple": {"oe_form": "tempel", "deep_calque": "halidom / Godhouse / shrinehouse"},
    "psalm": {"oe_form": "psealm", "deep_calque": "harpsong / praisesong"},
    "alms": {"oe_form": "ælmesse", "deep_calque": "charitygift / freehand / ruthgift"},
    "altar": {"oe_form": "alter / wēofod", "deep_calque": "weved / offeringstone"},
    "ark": {"oe_form": "arc", "deep_calque": "chest / covenantchest / shipchest"},
    "candle": {"oe_form": "candel", "deep_calque": "waxlight / taper"},
    "chalice": {"oe_form": "calic", "deep_calque": "cup / hollowbowl"},
    "cross": {"oe_form": "crūc / rōd", "deep_calque": "rood / gallows / crossbeam"},
    "deacon": {"oe_form": "dīacon", "deep_calque": "helper / servant / boardwaiter"},
    "hymn": {"oe_form": "ymen", "deep_calque": "lovesong / Godsong"},
    "martyr": {"oe_form": "martyr", "deep_calque": "witness / bloodwitness"},
    "minster": {"oe_form": "mynster", "deep_calque": "cloisterhouse / brotherhood"},
    "monk": {"oe_form": "munuc", "deep_calque": "aloneman / cloisterbrother"},
    "offer": {"oe_form": "offrian", "deep_calque": "bring / lay before / giftgive"},
    "offering": {"oe_form": "offrung", "deep_calque": "gift / laid-gift / bloodgift"},
    "palm": {"oe_form": "palm", "deep_calque": "palm-bough / handbreadth"},
    "paradise": {"oe_form": "paradis", "deep_calque": "heavenfield / blissgarden"},
    "preach": {"oe_form": "prēdician (late OE)", "deep_calque": "bodian / foretell / speak out"},
    "shriven": {"oe_form": "scrīfan", "deep_calque": "confessed / shriven"},
    "shrine": {"oe_form": "scrīn", "deep_calque": "chest / holybox"},
    "synagogue": {"oe_form": "synagoga", "deep_calque": "meetinghouse / mootstead"},
    "wine": {"oe_form": "wīn", "deep_calque": "grapewater / must"},
}

STOPWORDS = {
    "the", "and", "of", "to", "in", "a", "that", "he", "for", "is", "it", "you",
    "not", "with", "his", "they", "be", "on", "as", "from", "have", "are", "was",
    "all", "will", "but", "i", "my", "by", "this", "who", "them", "their", "so",
    "your", "him", "we", "which", "if", "me", "when", "were", "or", "had", "what",
    "shall", "at", "her", "no", "our", "out", "up", "into", "then", "do", "has",
    "did", "one", "there", "them", "an", "she", "now", "upon", "let", "these",
    "those", "us", "how", "more", "than", "also", "been", "because", "even",
    "every", "such", "may", "can", "could", "would", "should", "must", "nor",
    "yet", "still", "only", "both", "any", "each", "own", "very", "before",
    "after", "over", "under", "through", "between", "against", "among", "about",
    "until", "while", "where", "why", "whom", "whose", "its", "thee", "thou",
    "thy", "ye", "unto", "o", "oh", "ah", "am", "does", "done", "doing", "having",
}

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_text(url: str, dest: Path, force: bool = False) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest.read_text(encoding="utf-8", errors="replace")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            raw = r.read().decode("utf-8", errors="replace")
        dest.write_text(raw, encoding="utf-8")
        return raw
    except Exception:
        subprocess.run(
            ["curl", "-fsSL", "-A", UA, "-o", str(dest), url],
            check=True,
            timeout=60,
        )
        return dest.read_text(encoding="utf-8", errors="replace")


class _SubstackParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.skip = False
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "svg"):
            self.skip = True
        if tag in ("p", "h1", "h2", "h3", "h4", "li", "br", "blockquote"):
            self.chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "svg"):
            self.skip = False

    def handle_data(self, data: str) -> None:
        if not self.skip:
            s = data.strip()
            if s:
                self.chunks.append(s + " ")


def extract_substack_reference(html_text: str, feed_text: str) -> tuple[str, list[str]]:
    """Extract notes and example sentences strictly for Lane 2 reference_only/."""
    idx = html_text.find("available-content")
    end = html_text.find("post-footer", idx) if idx != -1 else -1
    segment = html_text[idx:end] if idx != -1 and end != -1 else html_text
    parser = _SubstackParser()
    parser.feed(segment)
    cleaned = re.sub(r"\n\s*\n+", "\n\n", "".join(parser.chunks)).strip()

    # Extract example sentences / short sayings for cloning_guard_sentences.txt
    guard_sentences: list[str] = []
    seen: set[str] = set()
    for line in cleaned.splitlines():
        s = line.strip()
        if (
            len(s) >= 28
            and not s.startswith(("http", "Thanks for reading", "Subscribe"))
            and "Views" not in s
            and "Likes" not in s
            and "Repost" not in s
        ):
            if s not in seen:
                seen.add(s)
                guard_sentences.append(s)

    # Also collect RSS item titles/descriptions (short lines only) for non-cloning guard
    for m in re.finditer(r"<description><!\[CDATA\[(.*?)\]\]></description>", feed_text, re.S):
        txt = re.sub(r"<[^>]+>", " ", html_lib.unescape(m.group(1)))
        txt = re.sub(r"\s+", " ", txt).strip()
        for sent in re.split(r"(?<=[.!?])\s+", txt):
            sent = sent.strip()
            if 28 <= len(sent) <= 280 and sent not in seen:
                seen.add(sent)
                guard_sentences.append(sent)

    return cleaned, guard_sentences[:300]


def parse_trosel_csv(path: Path) -> list[tuple[str, str, str, str]]:
    """Parse MIT-licensed trosel/English-to-Anglish-Dictionary CSV."""
    rows: list[tuple[str, str, str, str]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return rows
        for rec in reader:
            if not rec:
                continue
            en_word = (rec[0] if len(rec) > 0 else "").strip()
            pos = (rec[1] if len(rec) > 1 else "").strip()
            attested = (rec[2] if len(rec) > 2 else "").strip()
            unattested = (rec[3] if len(rec) > 3 else "").strip()
            if not en_word:
                continue
            en_clean = re.sub(r"\s+", " ", en_word).strip()
            for kind, raw_tgt in (("attested", attested), ("unattested", unattested)):
                if not raw_tgt or raw_tgt in ("-", "—", "n/a"):
                    continue
                for part in re.split(r"[;\n]+", raw_tgt):
                    cand = re.sub(r"\s+", " ", part).strip(" ,")
                    if not cand or cand in ("-", "—"):
                        continue
                    note = f"pos={pos or '?'}; status={kind}"
                    rows.append((en_clean, cand, "trosel_mit", note))
    return rows


def parse_miraheze_sheets_csv(path: Path) -> tuple[list[tuple[str, str, str, str]], int]:
    """Parse CC BY-SA 4.0 Anglish Wordbook Google Sheets CSV."""
    rows: list[tuple[str, str, str, str]] = []
    total_wordbook_rows = 0
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for rec in reader:
            total_wordbook_rows += 1
            word = (rec.get("WORD") or "").strip()
            spelling = (rec.get("SPELLING") or "").strip()
            defn = (rec.get("DEFINITION ᛫ ᛭ ᛫") or "").strip()
            pos = (rec.get("CLASS") or "").strip()
            etym = (rec.get("ETYMOLOGY") or "").strip()
            origin = (rec.get("ORIGIN ‹×") or "").strip()
            if not word or not defn:
                continue
            # Definitions use ᛫ and ᛭ as separators
            glosses = re.split(r"[᛫᛭]+", defn)
            for g in glosses:
                g_clean = re.sub(r"\s+", " ", g).strip(" ,;.")
                # Skip meta-linguistic affix descriptions or empty fragments
                if not g_clean or len(g_clean) > 64:
                    continue
                if g_clean.startswith("(") and g_clean.endswith(")"):
                    continue
                # Strip leading "to " / "a " / "an " only as optional normalized alias? Keep concise gloss
                note_parts = [p for p in (
                    f"pos={pos}" if pos else "",
                    f"ang_spell={spelling}" if spelling else "",
                    f"origin={origin}" if origin else "",
                    f"etym={etym}" if etym else "",
                ) if p]
                rows.append((g_clean, word, "anglish_wordbook_cc_by_sa", "; ".join(note_parts)))
    return rows, total_wordbook_rows


def build_research_glossary(eng_to_ang_path: Path, eng_to_ger_path: Path, out_path: Path) -> int:
    """Lane 2 atomic concept -> Germanic/Anglish lookup (kept in reference_only/)."""
    entries: dict[str, set[str]] = defaultdict(set)

    if eng_to_ger_path.exists():
        data = json.loads(eng_to_ger_path.read_text(encoding="utf-8"))
        for en_word, pos_map in data.items():
            if not isinstance(pos_map, dict):
                continue
            for _pos, items in pos_map.items():
                if not isinstance(items, list):
                    continue
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    for key in ("germanic_like_alternatives", "alternatives"):
                        val = (it.get(key) or "").strip()
                        if val:
                            # Extract clean comma-separated atomic terms, drop [Definition ...] tags
                            cleaned = re.sub(r"\[[^\]]+\]", " ", val)
                            cleaned = re.sub(r"<[^>]+>", ", ", cleaned)
                            for tok in cleaned.split(","):
                                t = tok.strip(" .;:")
                                if t and 1 < len(t) <= 32:
                                    entries[en_word.lower()].add(t)

    if eng_to_ang_path.exists():
        data = json.loads(eng_to_ang_path.read_text(encoding="utf-8"))
        for defn_key, pos_map in data.items():
            if not isinstance(pos_map, dict):
                continue
            en_key = re.sub(r"\s+", " ", str(defn_key)).strip().lower()
            if not en_key or len(en_key) > 48:
                continue
            for _pos, items in pos_map.items():
                if not isinstance(items, list):
                    continue
                for it in items:
                    if isinstance(it, dict):
                        w = (it.get("anglish_word") or "").strip()
                        if w:
                            entries[en_key].add(w)

    lines = ["concept_en\tatomic_candidates"]
    for concept in sorted(entries.keys()):
        cands = " | ".join(sorted(entries[concept])[:10])
        if cands:
            lines.append(f"{concept}\t{cands}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines) - 1


def lookup_etymology(word: str, etym: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any] | None]:
    """Resolve a lowercase word against pure-english etymologies.json with simple inflection backoff."""
    if word in etym:
        return word, etym[word]
    candidates: list[str] = []
    if word.endswith("'s"):
        candidates.append(word[:-2])
    if word.endswith("ies") and len(word) > 4:
        candidates.append(word[:-3] + "y")
    if word.endswith("ied") and len(word) > 4:
        candidates.append(word[:-3] + "y")
    if word.endswith("es") and len(word) > 3:
        candidates.append(word[:-2])
    if word.endswith("s") and len(word) > 3:
        candidates.append(word[:-1])
    if word.endswith("ed") and len(word) > 4:
        candidates.append(word[:-2])
        candidates.append(word[:-1])
    if word.endswith("ing") and len(word) > 5:
        candidates.append(word[:-3])
        candidates.append(word[:-3] + "e")
    if word.endswith("ly") and len(word) > 4:
        candidates.append(word[:-2])
        candidates.append(word[:-2] + "le")
    if word.endswith("ness") and len(word) > 6:
        candidates.append(word[:-4])
    for c in candidates:
        if c in etym:
            return c, etym[c]
    return word, None


def classify_stratum(lemma: str, info: dict[str, Any] | None) -> str:
    if lemma in PRE_1066_CHRISTIAN_LOANS:
        return "pre_1066_christian_loan"
    if info is None:
        return "unlisted"
    origin = str(info.get("origin") or "Unknown")
    subs = set(info.get("sub_origins") or [])
    if origin in ("Germanic", "Old English", "Norse", "German"):
        return "germanic"
    if origin == "Mixed" and ("Old English" in subs or "Germanic" in subs or "Norse" in subs) and not ({"Latin", "French", "Greek"} & subs):
        return "germanic"
    if origin in ("Latin", "Romance", "French", "Greek", "Mixed"):
        return "non_germanic_post_1066"
    return "unlisted"


def run_bsb_audit(
    bsb_path: Path,
    etym_path: Path,
    lexicon_rows: list[tuple[str, str, str, str]],
) -> dict[str, Any]:
    bsb: dict[str, str] = json.loads(bsb_path.read_text(encoding="utf-8"))
    etym: dict[str, dict[str, Any]] = json.loads(etym_path.read_text(encoding="utf-8"))

    # Build Lane 1 lookup index: source_en (normalized) -> unique target words
    lane1_index: dict[str, list[str]] = defaultdict(list)
    lane1_seen: dict[str, set[str]] = defaultdict(set)
    for src_en, tgt, _tag, _notes in lexicon_rows:
        key = src_en.strip().lower()
        for prefix in ("to ", "a ", "an "):
            if key.startswith(prefix) and len(key) > len(prefix) + 1:
                alt = key[len(prefix):]
                if tgt not in lane1_seen[alt]:
                    lane1_seen[alt].add(tgt)
                    lane1_index[alt].append(tgt)
        if tgt not in lane1_seen[key]:
            lane1_seen[key].add(tgt)
            lane1_index[key].append(tgt)

    token_counts: Counter[str] = Counter()
    lower_counts: Counter[str] = Counter()
    cap_counts: Counter[str] = Counter()
    total_verses = len(bsb)
    total_tokens = 0

    for _vref, text in bsb.items():
        words = TOKEN_RE.findall(text)
        for i, w in enumerate(words):
            total_tokens += 1
            lw = w.lower()
            token_counts[lw] += 1
            if w[0].isupper() and i > 0:
                cap_counts[lw] += 1
            else:
                lower_counts[lw] += 1

    stratum_tokens: Counter[str] = Counter()
    stratum_types: Counter[str] = Counter()
    origin_tokens: Counter[str] = Counter()

    non_ger_items: list[dict[str, Any]] = []
    pre_1066_items: list[dict[str, Any]] = []

    for word, cnt in token_counts.items():
        # Skip likely proper nouns (predominantly capitalized mid-sentence and absent from etym)
        lemma, info = lookup_etymology(word, etym)
        is_likely_proper = (
            info is None
            and cap_counts[word] > lower_counts[word]
            and word not in PRE_1066_CHRISTIAN_LOANS
        )
        if is_likely_proper:
            stratum = "proper_noun_or_name"
        else:
            stratum = classify_stratum(lemma, info)

        stratum_tokens[stratum] += cnt
        stratum_types[stratum] += 1
        origin_label = info.get("origin", "Unlisted") if info else ("ProperName" if is_likely_proper else "Unlisted")
        origin_tokens[origin_label] += cnt

        if word in STOPWORDS:
            continue

        if stratum == "pre_1066_christian_loan":
            cands = lane1_index.get(word) or lane1_index.get(lemma) or []
            pre_1066_items.append({
                "word": word,
                "lemma": lemma,
                "count": cnt,
                "oe_form": PRE_1066_CHRISTIAN_LOANS[lemma]["oe_form"],
                "deep_calque": PRE_1066_CHRISTIAN_LOANS[lemma]["deep_calque"],
                "lane1_candidates": cands[:6],
            })
        elif stratum == "non_germanic_post_1066":
            cands = lane1_index.get(word) or lane1_index.get(lemma) or []
            non_ger_items.append({
                "word": word,
                "lemma": lemma,
                "count": cnt,
                "origin": info.get("origin") if info else "Unknown",
                "sub_origins": info.get("sub_origins", []) if info else [],
                "lane1_candidates": cands[:6],
            })

    non_ger_items.sort(key=lambda x: -x["count"])
    pre_1066_items.sort(key=lambda x: -x["count"])

    known_non_proper = (
        stratum_tokens["germanic"]
        + stratum_tokens["pre_1066_christian_loan"]
        + stratum_tokens["non_germanic_post_1066"]
    )
    germanic_share_known = round(100.0 * stratum_tokens["germanic"] / max(1, known_non_proper), 2)
    germanic_plus_pre1066_share = round(
        100.0 * (stratum_tokens["germanic"] + stratum_tokens["pre_1066_christian_loan"]) / max(1, known_non_proper),
        2,
    )

    return {
        "pivot_source": "data/pivots/bsb_vref_map.json",
        "generated_at": utc_now(),
        "totals": {
            "verses": total_verses,
            "tokens": total_tokens,
            "unique_word_forms": len(token_counts),
        },
        "stratum_tokens": dict(stratum_tokens),
        "stratum_types": dict(stratum_types),
        "origin_tokens": dict(origin_tokens),
        "shares_over_etymologized_common_tokens_pct": {
            "strict_germanic_pct": germanic_share_known,
            "germanic_plus_pre1066_christian_pct": germanic_plus_pre1066_share,
            "post_1066_non_germanic_pct": round(100.0 * stratum_tokens["non_germanic_post_1066"] / max(1, known_non_proper), 2),
        },
        "pre_1066_christian_loans": pre_1066_items,
        "top_150_non_germanic_biblical_words": non_ger_items[:150],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest open Anglish resources & audit BSB etymology strata")
    ap.add_argument("--force-download", action="store_true", help="Re-download remote sources even if cached")
    args = ap.parse_args()

    LANG_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)

    ledger_path = LANG_DIR / "harvest_ledger.jsonl"

    def log_event(step: str, status: str, message: str) -> None:
        rec = {"at": utc_now(), "step": step, "status": status, "message": message, "agent": "antigravity-anglish-harvester"}
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("[1/5] Downloading Lane 1 (MIT / CC BY-SA 4.0) & Lane 2 (AGPL-3.0 / Copyrighted) sources...")
    trosel_path = RAW_DIR / "trosel_English-to-Anglish-dictionary.csv"
    miraheze_csv_path = RAW_DIR / "anglisc_miraheze_wordbook.csv"
    miraheze_api_path = RAW_DIR / "anglisc_miraheze_api_meta.json"

    download_text(SOURCES["trosel_csv"], trosel_path, force=args.force_download)
    download_text(SOURCES["miraheze_sheets_csv"], miraheze_csv_path, force=args.force_download)
    download_text(SOURCES["miraheze_api"], miraheze_api_path, force=args.force_download)

    etym_path = REF_DIR / "pure_english_etymologies.json"
    eng_ang_path = REF_DIR / "pure_english_english_to_anglish.json"
    eng_ger_path = REF_DIR / "pure_english_english_to_germanic.json"
    substack_html_path = REF_DIR / "anglishsayings_where_to_learn.html"
    substack_feed_path = REF_DIR / "anglishsayings_feed.xml"

    download_text(SOURCES["pure_english_etymologies"], etym_path, force=args.force_download)
    download_text(SOURCES["pure_english_eng_to_ang"], eng_ang_path, force=args.force_download)
    download_text(SOURCES["pure_english_eng_to_ger"], eng_ger_path, force=args.force_download)
    substack_html = download_text(SOURCES["substack_post"], substack_html_path, force=args.force_download)
    substack_feed = download_text(SOURCES["substack_feed"], substack_feed_path, force=args.force_download)
    log_event("download", "ok", "Downloaded Lane 1 (trosel MIT, Miraheze CC BY-SA 4.0) and Lane 2 (pure-english AGPL-3.0, Substack) artifacts.")

    print("[2/5] Parsing Lane 1 dictionaries into data/languages/anglish/lexicon.tsv...")
    trosel_rows = parse_trosel_csv(trosel_path)
    miraheze_rows, wordbook_row_count = parse_miraheze_sheets_csv(miraheze_csv_path)

    dedup: dict[tuple[str, str], tuple[str, str, str, str]] = {}
    for row in trosel_rows + miraheze_rows:
        src_en, tgt, tag, note = row
        # Sanitize tabs/newlines so TSV stays well-formed
        src_en = re.sub(r"[\t\r\n]+", " ", src_en).strip()
        tgt = re.sub(r"[\t\r\n]+", " ", tgt).strip()
        note = re.sub(r"[\t\r\n]+", " ", note).strip()
        if not src_en or not tgt:
            continue
        key = (src_en.lower(), tgt.lower())
        if key not in dedup:
            dedup[key] = (src_en, tgt, tag, note)
        elif tag == "anglish_wordbook_cc_by_sa" and dedup[key][2] != tag:
            # Prefer richer Miraheze Wordbook metadata when both exist
            dedup[key] = (src_en, tgt, f"{dedup[key][2]}+{tag}", note)

    sorted_rows = sorted(dedup.values(), key=lambda r: (r[0].lower(), r[1].lower()))
    lexicon_path = LANG_DIR / "lexicon.tsv"
    with lexicon_path.open("w", encoding="utf-8") as f:
        f.write("source_en\ttarget\tsource_tag\tnotes\n")
        for r in sorted_rows:
            f.write("\t".join(r) + "\n")
    print(f"  -> Wrote {len(sorted_rows):,} deduplicated Lane 1 entries to {lexicon_path}")
    log_event("lexicon", "ok", f"Built Lane 1 lexicon.tsv with {len(sorted_rows)} entries (trosel={len(trosel_rows)}, wordbook={len(miraheze_rows)}).")

    print("[3/5] Building Lane 2 reference_only/research_glossary.tsv & cloning_guard_sentences.txt...")
    glossary_count = build_research_glossary(eng_ang_path, eng_ger_path, REF_DIR / "research_glossary.tsv")
    substack_notes, guard_sentences = extract_substack_reference(substack_html, substack_feed)
    (REF_DIR / "anglishsayings_notes.txt").write_text(substack_notes + "\n", encoding="utf-8")
    (REF_DIR / "cloning_guard_sentences.txt").write_text("\n".join(guard_sentences) + "\n", encoding="utf-8")
    print(f"  -> Lane 2: {glossary_count:,} research glossary entries; {len(guard_sentences)} non-cloning guard sentences.")
    log_event("lane2_reference", "ok", f"Extracted {glossary_count} Lane 2 research glossary concepts and {len(guard_sentences)} cloning guard sentences.")

    print("[4/5] Running empirical BSB 66-book etymology & loanword audit...")
    if not BSB_VREF_PATH.exists():
        raise FileNotFoundError(f"Missing BSB pivot at {BSB_VREF_PATH}")
    audit = run_bsb_audit(BSB_VREF_PATH, etym_path, sorted_rows)
    audit_path = LANG_DIR / "bsb_etymology_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shares = audit["shares_over_etymologized_common_tokens_pct"]
    print(
        f"  -> Audited {audit['totals']['verses']:,} BSB verses ({audit['totals']['tokens']:,} tokens): "
        f"strict_germanic={shares['strict_germanic_pct']}%, +pre1066={shares['germanic_plus_pre1066_christian_pct']}%, "
        f"post1066_non_germanic={shares['post_1066_non_germanic_pct']}%"
    )
    log_event("bsb_audit", "ok", f"Audited {audit['totals']['verses']} BSB verses; post-1066 non-Germanic share={shares['post_1066_non_germanic_pct']}%.")

    print("[5/5] Writing Project Rosetta Seed Pack metadata files...")
    sources_inv = {
        "iso3": "anglish",
        "updated_at": utc_now(),
        "sources": [
            {
                "id": "trosel_english_to_anglish",
                "title": "trosel/English-to-Anglish-Dictionary",
                "channel": "GitHub",
                "license": "MIT",
                "status": "verified_open",
                "dialect": "Anglish (Anglish Moot community scrape)",
                "script": "Latn",
                "modality": "lexicon",
                "url": "https://github.com/trosel/English-to-Anglish-Dictionary",
                "records": len(trosel_rows),
                "notes": "MIT-licensed structured CSV of attested and unattested Anglish equivalents; ingested into Lane 1 lexicon.tsv.",
            },
            {
                "id": "miraheze_anglish_wordbook",
                "title": "The Anglish Wordbook (anglisc.miraheze.org & linked Sheet)",
                "channel": "Miraheze / Google Sheets",
                "license": "CC BY-SA 4.0",
                "status": "verified_open",
                "dialect": "Anglish (Hurlebatte & community Wordbook)",
                "script": "Latn (Oxford English + optional Anglish spelling)",
                "modality": "lexicon + etymology",
                "url": "https://anglisc.miraheze.org/wiki/Anglish_Wordbook",
                "records": wordbook_row_count,
                "notes": f"CC BY-SA 4.0 live Anglish Wordbook ({wordbook_row_count} headword rows -> {len(miraheze_rows)} gloss pairs in Lane 1 lexicon.tsv).",
            },
            {
                "id": "pure_english_dictionary",
                "title": "pure-english/dictionary (etymologies.json, english_to_germanic.json)",
                "channel": "GitHub",
                "license": "AGPL-3.0",
                "status": "reference_synthesized",
                "dialect": "Anglish / Modern English Etymology",
                "script": "Latn",
                "modality": "etymology + atomic glossary",
                "url": "https://github.com/pure-english/dictionary",
                "records": 81839,
                "notes": "AGPL-3.0 strong copyleft license; stored strictly in .gitignore'd reference_only/ for etymology auditing and atomic research_glossary.tsv lookups, excluded from Lane 1 lexicon.tsv.",
            },
            {
                "id": "anglishsayings_substack",
                "title": "The Anglish Book of Sayings — Where do you learn Anglish?",
                "channel": "Substack + X",
                "license": "Copyright © The Anglish Book of Sayings",
                "status": "reference_synthesized",
                "dialect": "Literary Meta-Anglish",
                "script": "Latn",
                "modality": "pedagogy + literary sayings",
                "url": "https://anglishsayings.substack.com/p/where-do-you-learn-anglish",
                "records": len(guard_sentences),
                "notes": "Copyrighted prose kept strictly in .gitignore'd reference_only/ and cloning_guard_sentences.txt for Char-4gram Jaccard <= 0.35 non-cloning checks; used only for high-level methodology synthesis.",
            },
            {
                "id": "bosworth_toller",
                "title": "Bosworth-Toller Anglo-Saxon Dictionary",
                "channel": "Online Dictionary",
                "license": "Public Domain (1898/1921) / Digital Edition",
                "status": "cataloged",
                "dialect": "Old English (ang)",
                "script": "Latn",
                "modality": "historical dictionary",
                "url": "https://bosworthtoller.com",
                "notes": "Primary Old English lexical authority recommended by anglishsayings; cataloged for targeted theological root verification.",
            },
            {
                "id": "wiktionary_en",
                "title": "Wiktionary (English Etymology)",
                "channel": "Wikimedia",
                "license": "CC BY-SA 4.0",
                "status": "cataloged",
                "dialect": "English / Germanic cognates",
                "script": "Latn",
                "modality": "etymology + cognates",
                "url": "https://en.wiktionary.org",
                "notes": "Recommended by anglishsayings for tracing Germanic vs. Romance/Latinate roots.",
            },
            {
                "id": "oed_online",
                "title": "Oxford English Dictionary",
                "channel": "Reference",
                "license": "Proprietary / Copyrighted",
                "status": "cataloged",
                "dialect": "English historical attestation",
                "script": "Latn",
                "modality": "dictionary",
                "url": "https://oed.com",
                "notes": "Recommended reference for attested historical usage; never scraped or ingested.",
            },
            {
                "id": "literary_anglish_anchors",
                "title": "Uncleftish Beholding (Poul Anderson) & The Wake (Paul Kingsnorth)",
                "channel": "Literature",
                "license": "Copyrighted",
                "status": "cataloged",
                "dialect": "Scientific / Literary Anglish",
                "script": "Latn",
                "modality": "prose",
                "url": "https://en.wikipedia.org/wiki/Uncleftish_Beholding",
                "notes": "Canonical literary exemplars cited in anglishsayings; never ingested into training corpora.",
            },
        ],
    }
    (LANG_DIR / "sources_inventory.json").write_text(
        json.dumps(sources_inv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    playbook = {
        "schema_version": 1,
        "iso3": "anglish",
        "name": "Anglish",
        "aliases": ["Anglish", "Anglisc", "Roots English", "Pure English"],
        "homonym_blocklist": ["old english (ang) archaic morphology"],
        "dialects": ["literary_pre_1066", "strict_germanic_deep"],
        "scripts": ["Latn"],
        "accepted_loanwords": ["pending_aquilla_inspection"],
        "onomasticon_convention": "pending_aquilla_inspection",
        "register_status": "pending_aquilla_inspection",
        "pivots": ["eng-bsb", "eng-engULB"],
        "execution_backend": "cloud_agent_models_no_linux_gpu",
        "publish_to_rosetta_hub": False,
        "models": {
            "draft_model": "cloud-agent-model",
            "qa_verifier": "deterministic_etymology_plus_agent",
            "qlora_base_snap": None,
        },
        "strategy": {
            "use_local_linux_gpu": False,
            "use_qlora": False,
            "enable_shunt_audit": True,
            "enable_etymology_purity_gate": True,
        },
        "updated_at": utc_now(),
    }
    (LANG_DIR / "playbook.json").write_text(
        json.dumps(playbook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    orthography = {
        "schema_version": 1,
        "iso3": "anglish",
        "script": "Latn",
        "status": "pending_aquilla_inspection",
        "default_convention": "modern_english_orthography_pending_aquilla",
        "optional_anglish_spelling_notes": {
            "cw_for_qu": "e.g. cween/queen, cwoth/quoth (Hurlebatte Wordbook option)",
            "thorn_eth_policy": "Modern 'th' by default unless Aquilla project uses þ/ð",
            "k_c_policy": "Modern spelling by default unless Aquilla uses Anglish Spelling rules",
        },
        "punctuation_profile": "Standard modern English Biblical punctuation (matching BSB quotation/verse norms)",
        "updated_at": utc_now(),
    }
    (LANG_DIR / "orthography_profile.json").write_text(
        json.dumps(orthography, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    onomasticon = {
        "schema_version": 1,
        "iso3": "anglish",
        "status": "pending_aquilla_inspection",
        "primary_convention": "pending_aquilla_inspection",
        "options": {
            "personal_and_place_names": [
                "Keep standard English Biblical proper names (Jesus, Moses, Abraham, Jerusalem, Israel)",
                "Historical/Anglicized proper names (Joshua/Yeshua, John/Yohanan, etc.)",
            ],
            "theological_titles_and_groups": {
                "Christ / Messiah": ["Christ", "Anointed", "Smeared One"],
                "Savior": ["Savior", "Healer", "Halend (<OE Hǣlend)"],
                "Gentiles": ["Gentiles", "Outlanders", "Heathens", "Folks"],
                "Pharisees / Sadducees": ["Keep transliterated", "Calqued"],
                "Israel / Judah": ["Keep transliterated", "Calqued"],
            },
        },
        "anchors_matched": 0,
        "updated_at": utc_now(),
    }
    (LANG_DIR / "onomasticon_profile.json").write_text(
        json.dumps(onomasticon, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Note: grammar_dossier.md is written/updated separately or checked here for manifest hashing
    dossier_path = LANG_DIR / "grammar_dossier.md"
    tracked_files = [
        lexicon_path,
        audit_path,
        LANG_DIR / "sources_inventory.json",
        LANG_DIR / "playbook.json",
        LANG_DIR / "orthography_profile.json",
        LANG_DIR / "onomasticon_profile.json",
    ]
    if dossier_path.exists():
        tracked_files.append(dossier_path)

    manifest = {
        "iso3": "anglish",
        "name": "Anglish",
        "tier": "custom_aquilla_cloud_pipeline",
        "publish_to_rosetta_hub": False,
        "execution_backend": "cloud_agent_models_no_linux_gpu",
        "counts": {
            "lane1_lexicon_entries": len(sorted_rows),
            "trosel_raw_rows": len(trosel_rows),
            "miraheze_wordbook_rows": wordbook_row_count,
            "miraheze_gloss_pairs": len(miraheze_rows),
            "lane2_research_glossary_entries": glossary_count,
            "lane2_cloning_guard_sentences": len(guard_sentences),
            "bsb_verses_audited": audit["totals"]["verses"],
            "bsb_tokens_audited": audit["totals"]["tokens"],
            "pre_1066_christian_loan_types": len(audit["pre_1066_christian_loans"]),
            "top_non_germanic_audited": len(audit["top_150_non_germanic_biblical_words"]),
        },
        "files_sha256": {p.name: sha256_file(p) for p in tracked_files if p.exists()},
        "updated_at": utc_now(),
    }
    (LANG_DIR / "seed_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    log_event("manifest", "ok", "Wrote sources_inventory.json, playbook.json, orthography_profile.json, onomasticon_profile.json, and seed_manifest.json.")
    print("[DONE] Anglish Phase 1 Seed Pack ready at:", LANG_DIR)


if __name__ == "__main__":
    main()
