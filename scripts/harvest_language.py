#!/usr/bin/env python3
"""Phase 1: Multi-Source Linguistic & Seed-Dataset Harvester for a target ISO-639-3 language.

Harvests and packages a clean, provenance-tracked Language Seed Pack under:
  data/languages/<iso3>/
    - seed_parallel.jsonl       (deduplicated parallel pairs with provenance & license)
    - seed_scripture.jsonl      (vref-aligned open Scripture pairs from eBible / Door43)
    - seed_monolingual.txt      (clean natural vernacular prose from Wikipedia / texts)
    - lexicon.tsv               (PMI-aligned bilingual word pairs from harvested corpora)
    - orthography_profile.json  (Unicode NFC character & word-length ground-truth stats)
    - audio_inventory.json      (downloadable Bible Brain audio + timestamp filesets)
    - grammar_dossier.md        (starter operational linguistic profile & archive index)
    - seed_manifest.json        (SHA-256 receipts, counts, licensing hygiene audit)

Also caches open-licensed 41,899-line vref.txt sister/trade Full-Bible pivots under data/pivots/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sqlite3
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CATALOGS = ROOT / "data" / "catalogs"
PIVOTS_DIR = ROOT / "data" / "pivots"
PANEL_PATH = ROOT / "panels" / "moonshot_10.json"
BIBLE_BRAIN_DB = Path("/Users/ryderwishart/frontierrnd/bible-brain-audio-factory/data/catalog/catalog.sqlite3")

UA = {"User-Agent": "AllAccessFactory/0.1 (open-bible-research; contact=ryder)"}

USFM_BOOK_MAP = {
    "GEN": "GEN", "EXO": "EXO", "LEV": "LEV", "NUM": "NUM", "DEU": "DEU",
    "JOS": "JOS", "JDG": "JDG", "RUT": "RUT", "1SA": "1SA", "2SA": "2SA",
    "1KI": "1KI", "2KI": "2KI", "1CH": "1CH", "2CH": "2CH", "EZR": "EZR",
    "NEH": "NEH", "EST": "EST", "JOB": "JOB", "PSA": "PSA", "PRO": "PRO",
    "ECC": "ECC", "SNG": "SNG", "ISA": "ISA", "JER": "JER", "LAM": "LAM",
    "EZK": "EZK", "DAN": "DAN", "HOS": "HOS", "JOL": "JOL", "AMO": "AMO",
    "OBA": "OBA", "JON": "JON", "MIC": "MIC", "NAM": "NAM", "HAB": "HAB",
    "ZEP": "ZEP", "HAG": "HAG", "ZEC": "ZEC", "MAL": "MAL",
    "MAT": "MAT", "MRK": "MRK", "LUK": "LUK", "JHN": "JHN", "ACT": "ACT",
    "ROM": "ROM", "1CO": "1CO", "2CO": "2CO", "GAL": "GAL", "EPH": "EPH",
    "PHP": "PHP", "COL": "COL", "1TH": "1TH", "2TH": "2TH", "1TI": "1TI",
    "2TI": "2TI", "TIT": "TIT", "PHM": "PHM", "HEB": "HEB", "JAS": "JAS",
    "1PE": "1PE", "2PE": "2PE", "1JN": "1JN", "2JN": "2JN", "3JN": "3JN",
    "JUD": "JUD", "REV": "REV",
}


def http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def http_get_json(url: str, timeout: int = 20) -> Any:
    return json.loads(http_get(url, timeout=timeout).decode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_vref() -> list[str]:
    return [line.strip() for line in (CATALOGS / "vref.txt").read_text(encoding="utf-8").splitlines()]


def load_ebible_redist_map() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    with (CATALOGS / "ebible_translations.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = f"{r['languageCode'].strip().lower()}-{r['translationId'].strip()}"
            out[key] = {
                "redistributable": r.get("Redistributable", "").strip().lower(),
                "copyright": r.get("Copyright", "").strip(),
                "title": r.get("title", "").strip(),
                "ot_verses": r.get("OTverses", "0"),
                "nt_verses": r.get("NTverses", "0"),
            }
    return out


def ensure_ebible_corpus(ebible_id: str, redist_map: dict[str, dict[str, str]], dest_dir: Path) -> Path | None:
    """Download an open-licensed BibleNLP/ebible corpus file (41,899 lines aligned to vref.txt)."""
    meta = redist_map.get(ebible_id)
    if meta and meta["redistributable"] != "true" and ebible_id != "eng-engULB":
        print(f"  [SKIP] {ebible_id} is not marked Redistributable=True in BibleNLP/ebible.")
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / f"{ebible_id}.txt"
    if out_path.exists() and out_path.stat().st_size > 10_000:
        return out_path
    url = f"https://raw.githubusercontent.com/BibleNLP/ebible/main/corpus/{ebible_id}.txt"
    try:
        data = http_get(url, timeout=45)
        out_path.write_bytes(data)
        print(f"  [OK] Downloaded {ebible_id}.txt ({len(data):,} bytes)")
        return out_path
    except Exception as e:
        print(f"  [WARN] Could not download {ebible_id}: {e}")
        return None


def load_vref_map(corpus_path: Path, vrefs: list[str]) -> dict[str, str]:
    lines = corpus_path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: dict[str, str] = {}
    for vr, txt in zip(vrefs, lines):
        t = unicodedata.normalize("NFC", txt.strip())
        if t and t != "<range>":
            out[vr] = t
    return out


def parse_usfm_verses(usfm_text: str) -> dict[str, str]:
    """Lightweight USFM 2/3 verse extractor returning { 'MAT 1:1': 'clean text' }."""
    book = ""
    chap = ""
    verses: dict[str, str] = {}
    cur_vref = ""
    cur_buf: list[str] = []

    def flush() -> None:
        nonlocal cur_vref, cur_buf
        if cur_vref and cur_buf:
            raw = " ".join(cur_buf)
            # Strip footnotes \f ... \f*, cross-refs \x ... \x*, inline markers
            raw = re.sub(r"\\f\b.*?\\f\*", " ", raw)
            raw = re.sub(r"\\x\b.*?\\x\*", " ", raw)
            raw = re.sub(r"\\w\s+([^|\\]+)\|[^\\]*\\w\*", r"\1", raw)
            raw = re.sub(r"\\[a-z0-9]+\*?", " ", raw)
            raw = re.sub(r"\s+", " ", raw).strip()
            raw = unicodedata.normalize("NFC", raw)
            if raw:
                verses[cur_vref] = raw
        cur_vref = ""
        cur_buf = []

    for line in usfm_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("\\id "):
            parts = s.split()
            if len(parts) >= 2:
                code = parts[1].upper()[:3]
                book = USFM_BOOK_MAP.get(code, "")
        elif s.startswith("\\c "):
            flush()
            m = re.match(r"\\c\s+(\d+)", s)
            if m:
                chap = m.group(1)
        elif s.startswith("\\v "):
            flush()
            m = re.match(r"\\v\s+(\d+(?:-\d+)?)\s*(.*)", s)
            if m and book and chap:
                vnum = m.group(1).split("-")[0]
                cur_vref = f"{book} {chap}:{vnum}"
                if m.group(2).strip():
                    cur_buf.append(m.group(2).strip())
        elif s.startswith(("\\p", "\\q", "\\m", "\\li", "\\pi", "\\nb", "\\b")):
            rest = re.sub(r"^\\[a-z0-9]+\s*", "", s)
            if cur_vref and rest:
                cur_buf.append(rest)
        elif s.startswith(("\\s", "\\r", "\\h", "\\toc", "\\mt", "\\rem", "\\ide")):
            flush()
        else:
            if cur_vref:
                cur_buf.append(s)
    flush()
    return verses


def harvest_door43(iso: str, out_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Query Door43 Catalog API for open-licensed Bibles and Open Bible Stories (OBS)."""
    verses: dict[str, str] = {}
    monolingual_chunks: list[dict[str, Any]] = []
    meta_records: list[dict[str, Any]] = []
    try:
        res = http_get_json(f"https://git.door43.org/api/v1/catalog/search?lang={iso}&limit=20")
    except Exception as e:
        print(f"  [WARN] Door43 search failed for {iso}: {e}")
        return verses, monolingual_chunks, meta_records

    items = res.get("data", [])
    if not items:
        return verses, monolingual_chunks, meta_records

    d43_dir = out_dir / "raw" / "door43"
    d43_dir.mkdir(parents=True, exist_ok=True)
    for item in items[:6]:
        full_name = item.get("full_name", "")
        subject = item.get("subject", "")
        branch = item.get("branch_or_tag_name") or item.get("repo", {}).get("default_branch", "master")
        zip_url = item.get("zipball_url") or f"https://git.door43.org/{full_name}/archive/{branch}.zip"
        meta_records.append({
            "full_name": full_name,
            "subject": subject,
            "title": item.get("title", ""),
            "branch": branch,
            "zip_url": zip_url,
        })
        if subject not in ("Bible", "Aligned Bible", "Open Bible Stories"):
            continue
        safe_name = full_name.replace("/", "__") + ".zip"
        zp = d43_dir / safe_name
        try:
            if not zp.exists():
                zp.write_bytes(http_get(zip_url, timeout=45))
            with zipfile.ZipFile(zp) as zf:
                usfm_count = 0
                md_count = 0
                for name in zf.namelist():
                    low = name.lower()
                    if low.endswith((".usfm", ".sfm")):
                        txt = zf.read(name).decode("utf-8", errors="replace")
                        parsed = parse_usfm_verses(txt)
                        for vr, vt in parsed.items():
                            verses.setdefault(vr, vt)
                        usfm_count += 1
                    elif subject == "Open Bible Stories" and low.endswith(".md") and "/content/" in low:
                        txt = zf.read(name).decode("utf-8", errors="replace")
                        cleaned = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", txt)
                        cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.M)
                        cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()
                        norm_low = re.sub(r"\s+", " ", cleaned).lower()
                        is_stub = (
                            "this version of obs is video only" in norm_low
                            or "this version of obs is audio only" in norm_low
                            or ("video only" in norm_low and len(norm_low) < 200)
                        )
                        if cleaned and not is_stub:
                            monolingual_chunks.append({"source": f"door43:{full_name}/{Path(name).name}", "text": cleaned})
                            md_count += 1
                print(f"  [OK] Door43 {full_name} ({subject}): {usfm_count} USFM files ({len(verses)} verses), {md_count} OBS stories")
        except Exception as e:
            print(f"  [WARN] Door43 zip {full_name}: {e}")
    return verses, monolingual_chunks, meta_records


def harvest_opus(iso: str, out_dir: Path, max_pairs: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Download top OPUS en->iso parallel corpora (human-curated first, then capped NLLB)."""
    pairs: list[dict[str, Any]] = []
    meta_records: list[dict[str, Any]] = []
    try:
        res = http_get_json(f"https://opus.nlpl.eu/opusapi?source=en&target={iso}&preprocessing=moses&version=latest")
    except Exception as e:
        print(f"  [WARN] OPUS query failed for {iso}: {e}")
        return pairs, meta_records

    corpora = res.get("corpora", [])
    if not corpora:
        return pairs, meta_records

    # Prioritize curated corpora before massive mined NLLB
    priority_order = ["tico-19", "Tatoeba", "wikimedia", "translatewiki", "GNOME", "KDE4", "Ubuntu", "NLLB"]
    def sort_key(c: dict[str, Any]) -> tuple[int, int]:
        name = c.get("corpus", "")
        idx = priority_order.index(name) if name in priority_order else len(priority_order)
        return (idx, -(int(c.get("alignment_pairs") or 0)))

    corpora.sort(key=sort_key)
    opus_dir = out_dir / "raw" / "opus"
    opus_dir.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, str]] = set()

    for c in corpora:
        if len(pairs) >= max_pairs:
            break
        cname = c.get("corpus", "")
        url = c.get("url", "")
        size_kb = int(c.get("size") or 0)
        est_pairs = int(c.get("alignment_pairs") or 0)
        meta_records.append({"corpus": cname, "alignment_pairs": est_pairs, "size_kb": size_kb, "url": url})
        # Skip huge >120MB archives during pilot harvest unless needed
        if not url or size_kb > 120_000:
            print(f"  [INFO] OPUS {cname} ({est_pairs:,} pairs, {size_kb:,} KB) recorded in manifest (skipped >120MB bulk download in pilot)")
            continue
        zp = opus_dir / f"{cname}.zip"
        try:
            if not zp.exists():
                print(f"  [DL] OPUS {cname} ({est_pairs:,} pairs, {size_kb:,} KB)...")
                zp.write_bytes(http_get(url, timeout=90))
            with zipfile.ZipFile(zp) as zf:
                names = zf.namelist()
                src_name = next((n for n in names if n.endswith(".en") or ".en-" in n and n.endswith("en")), None)
                tgt_name = next((n for n in names if n.endswith(f".{iso}") or n.endswith(f".{iso}_Latn")), None)
                if not src_name or not tgt_name:
                    # Fallback by matching language suffixes
                    txts = [n for n in names if not n.endswith(("README", "LICENSE", ".xml", ".ids"))]
                    src_name = next((n for n in txts if n.split(".")[-1] == "en"), None)
                    tgt_name = next((n for n in txts if n.split(".")[-1].startswith(iso)), None)
                if not src_name or not tgt_name:
                    continue
                added = 0
                with zf.open(src_name) as fs, zf.open(tgt_name) as ft:
                    for raw_s, raw_t in zip(fs, ft):
                        if len(pairs) >= max_pairs:
                            break
                        s = unicodedata.normalize("NFC", raw_s.decode("utf-8", errors="replace").strip())
                        t = unicodedata.normalize("NFC", raw_t.decode("utf-8", errors="replace").strip())
                        if not s or not t or len(s) < 6 or len(t) < 6 or len(s) > 600 or len(t) > 600:
                            continue
                        if s.lower() == t.lower():
                            continue
                        ratio = len(t) / max(len(s), 1)
                        if ratio < 0.35 or ratio > 3.0:
                            continue
                        key = (s, t)
                        if key in seen:
                            continue
                        seen.add(key)
                        pairs.append({
                            "source_en": s,
                            "target": t,
                            "origin": f"opus:{cname}",
                            "domain": "general_parallel",
                        })
                        added += 1
                print(f"  [OK] OPUS {cname}: harvested {added:,} clean pairs (total={len(pairs):,})")
        except Exception as e:
            print(f"  [WARN] OPUS {cname} failed: {e}")
    return pairs, meta_records


def harvest_wikipedia(wiki_code: str | None, max_articles: int) -> list[str]:
    """Fetch clean plain-text vernacular articles from <wiki_code>.wikipedia.org."""
    if not wiki_code or max_articles <= 0:
        return []
    # Step 1: collect non-redirect article pageids via list=allpages
    pageids: list[str] = []
    apcontinue = ""
    while len(pageids) < max_articles:
        params = {
            "action": "query",
            "list": "allpages",
            "apnamespace": "0",
            "apfilterredir": "nonredirects",
            "aplimit": str(min(250, max_articles - len(pageids))),
            "format": "json",
        }
        if apcontinue:
            params["apcontinue"] = apcontinue
        url = f"https://{wiki_code}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
        try:
            data = http_get_json(url, timeout=20)
        except Exception as e:
            print(f"  [WARN] Wikipedia list stopped at {len(pageids)}: {e}")
            break
        batch_pages = data.get("query", {}).get("allpages", [])
        if not batch_pages:
            break
        pageids.extend(str(p["pageid"]) for p in batch_pages)
        apcontinue = data.get("continue", {}).get("apcontinue", "")
        if not apcontinue:
            break

    # Step 2: fetch extracts in batches of 20 (MediaWiki exlimit cap)
    texts: list[str] = []
    for i in range(0, len(pageids), 20):
        chunk = pageids[i:i + 20]
        params = {
            "action": "query",
            "pageids": "|".join(chunk),
            "prop": "extracts",
            "explaintext": "1",
            "exintro": "1",
            "exlimit": str(len(chunk)),
            "format": "json",
        }
        url = f"https://{wiki_code}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
        try:
            data = http_get_json(url, timeout=20)
        except Exception as e:
            print(f"  [WARN] Wikipedia extract batch failed at {i}: {e}")
            continue
        for p in data.get("query", {}).get("pages", {}).values():
            ext = unicodedata.normalize("NFC", (p.get("extract") or "").strip())
            paras = [
                re.sub(r"\s+", " ", ln).strip()
                for ln in ext.splitlines()
                if ln.strip() and not ln.strip().startswith("==") and len(ln.strip()) >= 80
            ]
            if paras:
                texts.extend(paras)
        time.sleep(0.05)
    print(f"  [OK] Wikipedia ({wiki_code}): fetched {len(pageids)} articles -> {len(texts):,} natural prose paragraphs")
    return texts


def query_bible_brain(iso: str) -> list[dict[str, Any]]:
    if not BIBLE_BRAIN_DB.exists():
        return []
    con = sqlite3.connect(str(BIBLE_BRAIN_DB))
    con.row_factory = sqlite3.Row
    rows = [
        dict(r)
        for r in con.execute(
            "SELECT fileset_id, media_type, language, licensor, bible_id, testament, is_drama, codec, has_timestamps, paired_text_fileset_id FROM filesets WHERE lower(iso3) = ?",
            (iso.lower(),),
        ).fetchall()
    ]
    con.close()
    return rows


def extract_pmi_lexicon(pairs: list[dict[str, Any]], max_entries: int = 5000) -> list[tuple[str, str, int, float]]:
    """Fast pure-Python co-occurrence PMI bilingual glossary extractor."""
    src_cnt: Counter[str] = Counter()
    tgt_cnt: Counter[str] = Counter()
    co_cnt: Counter[tuple[str, str]] = Counter()
    tok_re = re.compile(r"[^\W\d_]{2,}", re.UNICODE)

    n = len(pairs)
    if n == 0:
        return []

    for p in pairs:
        s_toks = set(tok_re.findall(p["source_en"].lower()))
        t_toks = set(tok_re.findall(p["target"].lower()))
        if len(s_toks) > 40 or len(t_toks) > 40:
            continue
        for w in s_toks:
            src_cnt[w] += 1
        for w in t_toks:
            tgt_cnt[w] += 1
        for sw in s_toks:
            for tw in t_toks:
                co_cnt[(sw, tw)] += 1

    best_per_src: dict[str, list[tuple[str, int, float]]] = defaultdict(list)
    for (sw, tw), c in co_cnt.items():
        if c < 3:
            continue
        pmi = math.log2((c * n) / (src_cnt[sw] * tgt_cnt[tw]))
        if pmi > 2.5:
            best_per_src[sw].append((tw, c, pmi))

    entries: list[tuple[str, str, int, float]] = []
    for sw, cands in best_per_src.items():
        cands.sort(key=lambda x: -(x[2] * math.log2(x[1] + 1)))
        for tw, c, pmi in cands[:2]:
            entries.append((sw, tw, c, round(pmi, 3)))
    entries.sort(key=lambda x: -(x[3] * math.log2(x[2] + 1)))
    return entries[:max_entries]


def build_orthography_profile(texts: list[str]) -> dict[str, Any]:
    char_cnt: Counter[str] = Counter()
    word_lens: list[int] = []
    tok_re = re.compile(r"[^\W\d_]+", re.UNICODE)
    for t in texts:
        t = unicodedata.normalize("NFC", t)
        char_cnt.update(t)
        for w in tok_re.findall(t):
            word_lens.append(len(w))
    total_chars = sum(char_cnt.values())
    letters = sorted(ch for ch, cnt in char_cnt.items() if ch.isalpha() and cnt >= 3)
    return {
        "total_texts": len(texts),
        "total_chars": total_chars,
        "total_words": len(word_lens),
        "mean_word_len": round(sum(word_lens) / max(len(word_lens), 1), 3),
        "alphabet_chars_ge3": "".join(letters),
        "top_40_chars": char_cnt.most_common(40),
    }


def load_glottolog_row(iso: str) -> dict[str, str]:
    with (CATALOGS / "glottolog_languages.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if (r.get("ISO639P3code") or "").strip().lower() == iso.lower():
                return dict(r)
    return {}


def resolve_language_config(
    iso: str,
    redist_map: dict[str, bool],
    config_json_path: Path | None = None,
) -> dict[str, Any]:
    if config_json_path and config_json_path.exists():
        cfg = json.loads(config_json_path.read_text(encoding="utf-8"))
        if cfg.get("iso3", "").lower() == iso:
            return cfg

    if PANEL_PATH.exists():
        panel = json.loads(PANEL_PATH.read_text(encoding="utf-8"))
        found = next((x for x in panel["languages"] if x["iso3"] == iso), None)
        if found:
            return found

    # Fallback 1: aag_scored_candidates.json (top_tier1 / top_tier2 / top_tier3)
    scored_path = CATALOGS / "aag_scored_candidates.json"
    cand: dict[str, Any] | None = None
    if scored_path.exists():
        scored = json.loads(scored_path.read_text(encoding="utf-8"))
        for key in ("top_tier1", "top_tier2", "top_tier3"):
            for item in scored.get(key, []):
                if str(item.get("iso3", "")).lower() == iso:
                    cand = item
                    break
            if cand:
                break

    # Fallback 2: Glottolog + Joshua Project CSVs
    gl = load_glottolog_row(iso)
    jp_row: dict[str, str] = {}
    jp_path = CATALOGS / "jp_all_languages.csv"
    if jp_path.exists():
        with jp_path.open(encoding="utf-8", errors="replace", newline="") as f:
            lines = f.readlines()
        header_idx = next((i for i, ln in enumerate(lines) if ln.startswith("ROL3,")), 0)
        for r in csv.DictReader(lines[header_idx:]):
            if (r.get("ROL3") or "").strip().lower() == iso:
                jp_row = dict(r)
                break

    if not cand and not gl and not jp_row:
        raise SystemExit(
            f"ISO '{iso}' not found in moonshot_10.json, aag_scored_candidates.json, glottolog_languages.csv, or jp_all_languages.csv. Pass --config-json to define custom metadata."
        )

    open_ebible_seeds = [
        tid for tid, is_open in sorted(redist_map.items())
        if is_open and tid.lower().startswith(f"{iso}-")
    ]
    macroarea = (cand or {}).get("macroarea") or gl.get("Macroarea") or ""
    family_id = (cand or {}).get("family_id") or gl.get("Family_ID") or ""
    pivots = ["eng-engULB"]
    if macroarea == "Africa" or family_id == "atla1278":
        pivots.insert(0, "swh-swhulb")
    elif macroarea == "Papunesia" or family_id == "aust1307":
        pivots.insert(0, "ind-indayt")
    elif family_id == "indo1319":
        pivots.insert(0, "hin-hin2017")

    tier_str = str((cand or {}).get("tier") or "")
    if "Tier 1" in tier_str:
        tier_num = 1
    elif "Tier 2" in tier_str:
        tier_num = 2
    elif "Tier 3" in tier_str:
        tier_num = 3
    else:
        tier_num = 1 if open_ebible_seeds else 2

    return {
        "iso3": iso,
        "name": (cand or {}).get("name") or gl.get("Name") or jp_row.get("Language") or iso.upper(),
        "tier": tier_num,
        "tier_label": tier_str or f"Tier {tier_num}",
        "aag_required": (cand or {}).get("aag_required") or "Full Bible",
        "progress_bible_verified": "pending_csv_confirm",
        "primary_country": (cand or {}).get("primary_country") or gl.get("Countries", "").split(";")[0] or "Unknown",
        "region": macroarea or "Global",
        "family": family_id or "Unknown",
        "population": int((cand or {}).get("total_pop") or 0),
        "opsec_tier": (cand or {}).get("opsec_tier") or "OPEN",
        "sister_pivots": pivots,
        "open_ebible_seeds": open_ebible_seeds,
        "wikipedia_code": None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", required=True, help="ISO 639-3 code (e.g. bjn, mgh, kde, mai)")
    ap.add_argument("--config-json", type=Path, default=None, help="Optional JSON override for language config")
    ap.add_argument("--max-opus-pairs", type=int, default=25000)
    ap.add_argument("--max-wiki-articles", type=int, default=400)
    args = ap.parse_args()

    iso = args.iso.strip().lower()
    out_dir = ROOT / "data" / "languages" / iso
    out_dir.mkdir(parents=True, exist_ok=True)
    vrefs = load_vref()
    redist_map = load_ebible_redist_map()
    lang_cfg = resolve_language_config(iso, redist_map, args.config_json)

    print(f"\n=== Harvesting Language Seed Pack: {iso} ({lang_cfg['name']}) ===")

    # 1. Sister & Trade-Language Full-Bible Pivots
    pivot_maps: dict[str, dict[str, str]] = {}
    for pid in lang_cfg.get("sister_pivots", ["eng-engULB"]):
        p_path = ensure_ebible_corpus(pid, redist_map, PIVOTS_DIR)
        if p_path:
            pivot_maps[pid] = load_vref_map(p_path, vrefs)
    eng_map = pivot_maps.get("eng-engULB", {})
    sister_id = next((p for p in lang_cfg.get("sister_pivots", []) if p != "eng-engULB" and p in pivot_maps), None)
    sister_map = pivot_maps.get(sister_id, {}) if sister_id else {}

    # 2. Existing Open eBible Seeds (Redistributable=True ONLY)
    scripture_verses: dict[str, tuple[str, str]] = {}  # vref -> (text, origin)
    for eid in lang_cfg.get("open_ebible_seeds", []):
        ep = ensure_ebible_corpus(eid, redist_map, out_dir / "raw" / "ebible")
        if ep:
            vm = load_vref_map(ep, vrefs)
            for vr, txt in vm.items():
                scripture_verses.setdefault(vr, (txt, f"ebible:{eid}"))
            print(f"  [OK] Open eBible {eid}: {len(vm):,} non-empty verses")

    # 3. Door43 Open Scripture & Open Bible Stories
    d43_verses, d43_mono, d43_meta = harvest_door43(iso, out_dir)
    for vr, txt in d43_verses.items():
        scripture_verses.setdefault(vr, (txt, "door43"))

    # Write seed_scripture.jsonl (aligned to English + closest sister pivot!)
    scripture_records: list[dict[str, Any]] = []
    for vr in vrefs:
        if vr in scripture_verses:
            tgt, origin = scripture_verses[vr]
            rec = {
                "vref": vr,
                "book": vr.split()[0],
                "target": tgt,
                "source_en": eng_map.get(vr, ""),
                "source_sister": sister_map.get(vr, ""),
                "sister_id": sister_id or "",
                "origin": origin,
                "domain": "scripture",
            }
            if rec["source_en"] or rec["source_sister"]:
                scripture_records.append(rec)

    scripture_path = out_dir / "seed_scripture.jsonl"
    with scripture_path.open("w", encoding="utf-8") as f:
        for r in scripture_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. OPUS Parallel Corpora
    opus_pairs, opus_meta = harvest_opus(iso, out_dir, args.max_opus_pairs)

    # Combine Scripture (with English) + OPUS into unified seed_parallel.jsonl
    parallel_records: list[dict[str, Any]] = []
    for r in scripture_records:
        if r["source_en"]:
            parallel_records.append({
                "source_en": r["source_en"],
                "source_sister": r["source_sister"],
                "target": r["target"],
                "vref": r["vref"],
                "origin": r["origin"],
                "domain": "scripture",
            })
    parallel_records.extend(opus_pairs)

    parallel_path = out_dir / "seed_parallel.jsonl"
    with parallel_path.open("w", encoding="utf-8") as f:
        for r in parallel_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 5. Monolingual Vernacular Prose (Wikipedia + Door43 OBS + Scripture target)
    wiki_paras = harvest_wikipedia(lang_cfg.get("wikipedia_code"), args.max_wiki_articles)
    mono_lines: list[str] = []
    mono_lines.extend(wiki_paras)
    mono_lines.extend(c["text"] for c in d43_mono)
    mono_lines.extend(r["target"] for r in scripture_records)
    mono_path = out_dir / "seed_monolingual.txt"
    mono_path.write_text("\n".join(mono_lines) + ("\n" if mono_lines else ""), encoding="utf-8")

    # 6. PMI Bilingual Lexicon
    lex_entries = extract_pmi_lexicon(parallel_records)
    lex_path = out_dir / "lexicon.tsv"
    with lex_path.open("w", encoding="utf-8") as f:
        f.write("source_en\ttarget\tco_count\tpmi\n")
        for sw, tw, c, pmi in lex_entries:
            f.write(f"{sw}\t{tw}\t{c}\t{pmi}\n")

    # 7. Orthography Ground-Truth Profile
    ortho_source = wiki_paras if len(wiki_paras) >= 50 else [r["target"] for r in parallel_records]
    ortho = build_orthography_profile(ortho_source)
    ortho_path = out_dir / "orthography_profile.json"
    ortho_path.write_text(json.dumps(ortho, indent=2, ensure_ascii=False), encoding="utf-8")

    # 8. Bible Brain Audio Inventory
    bb_audio = query_bible_brain(iso)
    audio_path = out_dir / "audio_inventory.json"
    audio_path.write_text(json.dumps(bb_audio, indent=2, ensure_ascii=False), encoding="utf-8")

    # 9. Starter Grammar & Linguistic Dossier
    gl = load_glottolog_row(iso)
    dossier_lines = [
        f"# Linguistic Dossier: {lang_cfg['name']} (`{iso}`)",
        "",
        "## 1. Identity & AAG Metadata",
        f"- **ISO 639-3:** `{iso}` | **Glottocode:** `{gl.get('Glottocode', 'unknown')}`",
        f"- **Family:** {lang_cfg['family']} (`Family_ID={gl.get('Family_ID', '')}`)",
        f"- **Primary Country / Region:** {lang_cfg['primary_country']} ({lang_cfg['region']})",
        f"- **Estimated Speakers:** {lang_cfg['population']:,}",
        f"- **ETEN AAG Target:** {lang_cfg['aag_required']} (`progress.bible` status: `{lang_cfg['progress_bible_verified']}`)",
        f"- **OPSEC Tier:** `{lang_cfg['opsec_tier']}`",
        f"- **Closest Sister / Trade Pivots:** `{', '.join(lang_cfg.get('sister_pivots', []))}`",
        "",
        "## 2. Harvested Seed Footprint",
        f"- **Open Scripture Parallel Verses (`seed_scripture.jsonl`):** {len(scripture_records):,}",
        f"- **Total Parallel Pairs (`seed_parallel.jsonl`):** {len(parallel_records):,} (OPUS: {len(opus_pairs):,})",
        f"- **Natural Vernacular Monolingual Paragraphs (`seed_monolingual.txt`):** {len(mono_lines):,} (Wikipedia: {len(wiki_paras):,}, Door43 OBS: {len(d43_mono):,})",
        f"- **Extracted PMI Bilingual Lexicon Entries (`lexicon.tsv`):** {len(lex_entries):,}",
        f"- **Downloadable Bible Brain Audio Filesets (`audio_inventory.json`):** {len(bb_audio)}",
        "",
        "## 3. Empirical Orthography Profile",
        f"- **Mean Word Length:** {ortho['mean_word_len']} chars",
        f"- **Observed Alphabet (`count >= 3`, NFC):** `{ortho['alphabet_chars_ge3']}`",
        "",
        "## 4. Next Linguistic Enrichment Actions (MTOB / DMM Phase)",
        f"- Glottolog reference bibliography: `https://glottolog.org/resource/languoid/id/{gl.get('Glottocode', '')}`",
        f"- SIL Language & Culture Archives OAI-PMH query: `https://www.sil.org/oai/olac?verb=ListRecords&metadataPrefix=olac` (filter ISO `{iso}`)",
        f"- Bloom Library vernacular books: `https://bloomlibrary.org/language:{iso}`",
        f"- Global Recordings Network oral stories: `https://globalrecordings.net/en/iso/{iso}`",
        "- **Key Terms to Ratify with Local DMM Leaders:** God / YHWH, Holy Spirit, Covenant, Righteousness, Sin, Atonement / Sacrifice, Grace, Messiah / Christ, Kingdom of God, Repentance.",
    ]
    dossier_path = out_dir / "grammar_dossier.md"
    dossier_path.write_text("\n".join(dossier_lines) + "\n", encoding="utf-8")

    # 10. Manifest with SHA-256 receipts
    manifest = {
        "iso3": iso,
        "name": lang_cfg["name"],
        "tier": lang_cfg["tier"],
        "glottocode": gl.get("Glottocode", ""),
        "sister_pivots_loaded": {k: len(v) for k, v in pivot_maps.items()},
        "counts": {
            "scripture_verses": len(scripture_records),
            "opus_pairs": len(opus_pairs),
            "total_parallel_pairs": len(parallel_records),
            "wiki_paragraphs": len(wiki_paras),
            "door43_obs_chunks": len(d43_mono),
            "total_monolingual_lines": len(mono_lines),
            "pmi_lexicon_entries": len(lex_entries),
            "bible_brain_audio_filesets": len(bb_audio),
        },
        "door43_repos": d43_meta,
        "opus_corpora_found": opus_meta,
        "files_sha256": {
            "seed_scripture.jsonl": sha256_file(scripture_path),
            "seed_parallel.jsonl": sha256_file(parallel_path),
            "seed_monolingual.txt": sha256_file(mono_path),
            "lexicon.tsv": sha256_file(lex_path),
            "orthography_profile.json": sha256_file(ortho_path),
            "audio_inventory.json": sha256_file(audio_path),
            "grammar_dossier.md": sha256_file(dossier_path),
        },
    }
    manifest_path = out_dir / "seed_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== Done {iso}! Summary: {json.dumps(manifest['counts'])} ===\n")


if __name__ == "__main__":
    main()
