#!/usr/bin/env python3
"""
Reusable Creative Multi-Channel Harvester for Project Rosetta (any ISO 639-3).

Generalizes the 5 empirical patterns discovered during Gojri (gju) harvesting:
  1. Alias, autonym & homonym-blocklist expansion
  2. Hugging Face Datasets search + automated License & Dialect Quarantine Gate
  3. Wikimedia Commons open audio/video discovery (+ optional 16kHz MP3 prep)
  4. Door43 OBS4All video-playlist indexing + canonical English OBS frame fetch
  5. Archive.org pre-1928 Public Domain catalog discovery (page-scan ready) & GRN check

Streams timestamped progress to `data/languages/<iso>/harvest_ledger.jsonl` and
non-destructively merges discovered sources into `data/languages/<iso>/sources_inventory.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CATALOGS = ROOT / "data" / "catalogs"
PANEL_PATH = ROOT / "panels" / "moonshot_10.json"

UA = {"User-Agent": "ProjectRosetta/1.1 (https://ai.frontierrnd.com; open-bible-research)"}

BUILTIN_ALIASES: dict[str, list[str]] = {
    "gju": ["Gujari", "Gojri", "Gujri", "Gujuri", "Gojiri"],
    "mai": ["Maithili", "Maithil", "Tirhuti"],
    "bjn": ["Banjar", "Banjarese"],
    "mgh": ["Makhuwa-Meetto", "Makhuwa", "Makua"],
    "kde": ["Makonde", "Kimakonde"],
    "taj": ["Eastern Tamang", "Tamang"],
    "fuv": ["Nigerian Fulfulde", "Fulfulde", "Fula"],
}

BUILTIN_HOMONYM_BLOCKLIST: dict[str, list[str]] = {
    "gju": ["khandeshi", "ahirani", "dhed gujari", "gujarati"],
    "bjn": ["minangkabau"],
}

OPEN_LICENSE_PREFIXES = ("cc-by-sa", "cc-by-nc-sa", "cc-by-nc", "cc-by-", "cc0", "mit", "apache-2.0", "public-domain", "unlicense")
NON_OPEN_HINTS = ("copyright remains", "all rights reserved", "isbn:", "isbn ")
AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".amr", ".ogg", ".flac", ".webm", ".ogv")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def http_get_bytes(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def http_get_text(url: str, timeout: int = 20) -> str:
    return http_get_bytes(url, timeout=timeout).decode("utf-8", errors="replace")


def http_get_json(url: str, timeout: int = 20) -> Any:
    return json.loads(http_get_text(url, timeout=timeout))


def log_ledger(
    ledger_path: Path,
    step: str,
    status: str,
    message: str,
    delta: str | None = None,
    agent: str = "creative-harvester",
) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {
        "at": utc_now(),
        "step": step,
        "status": status,
        "message": message,
        "agent": agent,
    }
    if delta:
        rec["delta"] = delta
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{step}] ({status}) {message}" + (f" [{delta}]" if delta else ""), flush=True)


def resolve_aliases(iso: str, extra_aliases: list[str]) -> tuple[str, list[str], list[str]]:
    """Resolve primary language name, search aliases, and dialect homonym blocklist."""
    iso = iso.strip().lower()
    primary_name = iso.upper()
    aliases: list[str] = []

    if PANEL_PATH.exists():
        panel = json.loads(PANEL_PATH.read_text(encoding="utf-8"))
        row = next((x for x in panel.get("languages", []) if str(x.get("iso3", "")).lower() == iso), None)
        if row and row.get("name"):
            primary_name = str(row["name"])
            aliases.append(primary_name)

    scored_path = CATALOGS / "aag_scored_candidates.json"
    if scored_path.exists() and primary_name == iso.upper():
        scored = json.loads(scored_path.read_text(encoding="utf-8"))
        for key in ("top_tier1", "top_tier2", "top_tier3"):
            for item in scored.get(key, []):
                if str(item.get("iso3", "")).lower() == iso and item.get("name"):
                    primary_name = str(item["name"])
                    aliases.append(primary_name)
                    break

    gl_path = CATALOGS / "glottolog_languages.csv"
    if gl_path.exists():
        with gl_path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if (r.get("ISO639P3code") or "").strip().lower() == iso and r.get("Name"):
                    if primary_name == iso.upper():
                        primary_name = r["Name"].strip()
                    aliases.append(r["Name"].strip())
                    break

    jp_path = CATALOGS / "jp_all_languages.csv"
    if jp_path.exists():
        with jp_path.open(encoding="utf-8", errors="replace", newline="") as f:
            lines = f.readlines()
        hidx = next((i for i, ln in enumerate(lines) if ln.startswith("ROL3,")), 0)
        for r in csv.DictReader(lines[hidx:]):
            if (r.get("ROL3") or "").strip().lower() == iso:
                for col in ("Language", "PrimaryName", "AltNames"):
                    val = (r.get(col) or "").strip()
                    if val:
                        for part in re.split(r"[,;/]", val):
                            p = part.strip()
                            if len(p) >= 3:
                                aliases.append(p)
                break

    aliases.extend(BUILTIN_ALIASES.get(iso, []))
    aliases.extend(a.strip() for a in extra_aliases if a.strip())

    blocklist = list(BUILTIN_HOMONYM_BLOCKLIST.get(iso, []))
    alias_file = ROOT / "data" / "languages" / iso / "aliases.json"
    if alias_file.exists():
        try:
            custom = json.loads(alias_file.read_text(encoding="utf-8"))
            aliases.extend(str(a).strip() for a in custom.get("aliases", []) if str(a).strip())
            blocklist.extend(str(b).strip().lower() for b in custom.get("homonym_blocklist", []) if str(b).strip())
        except Exception:
            pass

    # Strip parenthetical subtitles into extra short aliases while keeping order & uniqueness
    expanded: list[str] = []
    for a in aliases:
        if a and a not in expanded:
            expanded.append(a)
        no_paren = re.sub(r"\s*\([^)]*\)", "", a).strip()
        if no_paren and len(no_paren) >= 3 and no_paren not in expanded:
            expanded.append(no_paren)

    return primary_name, expanded[:6], list(dict.fromkeys(blocklist))


def convert_to_mp3(src: Path, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", str(dest)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:
        return False


def classify_hf_dataset(
    repo_id: str,
    tags: list[str],
    blocklist: list[str],
) -> tuple[str, str, str, list[str]]:
    """Return (status, license_label, notes, sibling_files)."""
    low_id = repo_id.lower()
    for term in blocklist:
        if term in low_id:
            return (
                "rejected_dialect",
                "Dialect Mismatch",
                f"Matches homonym/wrong-dialect blocklist term '{term}'.",
                [],
            )

    lic_tags = [t.split(":", 1)[1].lower() for t in tags if t.startswith("license:")]
    lic_label = ", ".join(lic_tags) if lic_tags else "unspecified"

    siblings: list[str] = []
    readme_head = ""
    try:
        meta = http_get_json(f"https://huggingface.co/api/datasets/{repo_id}", timeout=12)
        siblings = [str(s.get("rfilename", "")) for s in meta.get("siblings", [])]
        for cand in ("LICENSE.md", "LICENSE", "README.md"):
            if cand in siblings:
                txt = http_get_text(f"https://huggingface.co/datasets/{repo_id}/raw/main/{cand}", timeout=10)
                readme_head += "\n" + txt[:1500]
    except Exception:
        pass

    low_body = (readme_head + " " + lic_label).lower()
    for term in blocklist:
        if term in low_body and term not in low_id:
            return (
                "rejected_dialect",
                lic_label,
                f"Dataset text/README references blocked dialect '{term}'.",
                siblings,
            )

    if any(h in low_body for h in NON_OPEN_HINTS):
        return (
            "reference_research",
            "Copyrighted Source",
            "Lane 2 transformative research source: synthesize local atomic concepts + Char-4gram guard into reference_only/; never redistributed.",
            siblings,
        )

    if any(any(lt.startswith(pref) for pref in OPEN_LICENSE_PREFIXES) for lt in lic_tags):
        return (
            "verified_open",
            lic_tags[0].upper(),
            "Open/NC license verified via Hugging Face dataset metadata (permitted for non-commercial Bible translation).",
            siblings,
        )

    return (
        "queued",
        lic_label,
        "License unverified (`license:other` or missing); queued for manual check.",
        siblings,
    )


def discover_huggingface(
    iso: str,
    aliases: list[str],
    blocklist: list[str],
    download_media: bool,
    max_clips: int,
    raw_dir: Path,
) -> list[dict[str, Any]]:
    seen_ids: set[str] = set()
    results: list[dict[str, Any]] = []

    queries = list(dict.fromkeys([*aliases[:4], iso]))
    for q in queries:
        try:
            url = "https://huggingface.co/api/datasets?" + urllib.parse.urlencode({"search": q, "limit": "8"})
            hits = http_get_json(url, timeout=15)
        except Exception:
            continue
        if not isinstance(hits, list):
            continue
        for item in hits:
            repo_id = str(item.get("id") or "")
            if not repo_id or repo_id in seen_ids or item.get("gated"):
                continue
            # Ensure relevance to aliases or iso
            low_id = repo_id.lower()
            if not any(a.lower() in low_id for a in aliases) and iso not in low_id:
                continue
            seen_ids.add(repo_id)
            tags = [str(t) for t in item.get("tags", [])]
            status, lic_label, notes, siblings = classify_hf_dataset(repo_id, tags, blocklist)
            audio_files = [s for s in siblings if s.lower().endswith(AUDIO_EXTS)]
            data_files = [s for s in siblings if s.lower().endswith((".jsonl", ".tsv", ".csv", ".parquet", ".txt"))]
            modality = "audio" if audio_files else ("text" if data_files else "dataset")
            dl_count = 0
            if download_media and status == "verified_open" and audio_files:
                hf_dir = raw_dir / "hf_audio"
                mp3_dir = raw_dir / "audio_mp3"
                hf_dir.mkdir(parents=True, exist_ok=True)
                for fname in audio_files[:max_clips]:
                    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(fname).stem)
                    raw_p = hf_dir / Path(fname).name
                    mp3_p = mp3_dir / f"hf_{safe_stem}.mp3"
                    dl_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(fname)}"
                    try:
                        if not raw_p.exists():
                            raw_p.write_bytes(http_get_bytes(dl_url, timeout=45))
                        if convert_to_mp3(raw_p, mp3_p):
                            dl_count += 1
                    except Exception:
                        pass
            results.append({
                "id": "hf_" + re.sub(r"[^a-z0-9]+", "_", repo_id.lower()).strip("_"),
                "title": repo_id,
                "channel": "Hugging Face",
                "license": lic_label,
                "status": "transcribing" if dl_count > 0 else status,
                "modality": modality,
                "records": dl_count if dl_count > 0 else 0,
                "url": f"https://huggingface.co/datasets/{repo_id}",
                "notes": notes + (f" ({len(audio_files)} audio files, {dl_count} converted to MP3)." if audio_files else ""),
            })
    return results


def discover_commons(
    iso: str,
    aliases: list[str],
    download_media: bool,
    max_clips: int,
    raw_dir: Path,
) -> list[dict[str, Any]]:
    titles: list[str] = []
    for q in aliases[:3]:
        try:
            url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
                "action": "query",
                "list": "search",
                "srnamespace": "6",
                "srsearch": f"{q} filetype:video|audio",
                "srlimit": "8",
                "format": "json",
            })
            data = http_get_json(url, timeout=15)
            for hit in data.get("query", {}).get("search", []):
                t = str(hit.get("title", ""))
                if t and t not in titles:
                    titles.append(t)
        except Exception:
            continue

    if not titles:
        return []

    open_clips: list[tuple[str, str, str]] = []
    try:
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
            "action": "query",
            "titles": "|".join(titles[:10]),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "format": "json",
        })
        data = http_get_json(url, timeout=15)
        for page in data.get("query", {}).get("pages", {}).values():
            ii = (page.get("imageinfo") or [{}])[0]
            file_url = str(ii.get("url") or "")
            lic = str(ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value") or "")
            title = str(page.get("title") or "")
            if file_url and re.search(r"cc\s*by|cc0|public domain", lic, re.I):
                open_clips.append((title, file_url, lic))
    except Exception:
        pass

    if not open_clips:
        return []

    dl_count = 0
    timedtext_hits = 0
    c_dir = raw_dir / "commons"
    if download_media:
        mp3_dir = raw_dir / "audio_mp3"
        c_dir.mkdir(parents=True, exist_ok=True)
        for title, file_url, _lic in open_clips[:max_clips]:
            fname = title.replace("File:", "").replace(" ", "_")
            raw_p = c_dir / fname
            mp3_p = mp3_dir / f"{Path(fname).stem}.mp3"
            try:
                if not raw_p.exists():
                    raw_p.write_bytes(http_get_bytes(file_url, timeout=60))
                if convert_to_mp3(raw_p, mp3_p):
                    dl_count += 1
            except Exception:
                pass

    # Check Commons TimedText subtitle pages for discovered clips
    for title, _file_url, _lic in open_clips[:max_clips]:
        prefix = title.replace("File:", "").replace(" ", "_")
        try:
            tt_url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
                "action": "query",
                "list": "allpages",
                "apnamespace": "710",
                "apprefix": prefix,
                "aplimit": "10",
                "format": "json",
            })
            tt_data = http_get_json(tt_url, timeout=10)
            timedtext_hits += len(tt_data.get("query", {}).get("allpages", []))
        except Exception:
            pass

    results: list[dict[str, Any]] = [{
        "id": "commons_openspeaks",
        "title": f"Wikimedia Commons Open Media ({len(open_clips)} clips)",
        "channel": "Wikimedia Commons",
        "license": open_clips[0][2] or "CC BY-SA 4.0",
        "status": "transcribing" if dl_count > 0 else "queued",
        "modality": "video+audio",
        "records": dl_count if dl_count > 0 else len(open_clips),
        "url": f"https://commons.wikimedia.org/w/index.php?search={urllib.parse.quote(aliases[0])}",
        "notes": "; ".join(t.replace("File:", "") for t, _, _ in open_clips[:5]),
    }]
    if timedtext_hits > 0:
        results.append({
            "id": "commons_timedtext_en",
            "title": f"Wikimedia Commons TimedText Subtitles ({timedtext_hits} tracks)",
            "channel": "Wikimedia Commons",
            "license": "CC BY-SA 4.0",
            "status": "queued",
            "modality": "subtitles",
            "records": timedtext_hits,
            "url": f"https://commons.wikimedia.org/wiki/Special:PrefixIndex/TimedText:{urllib.parse.quote(open_clips[0][0].replace('File:', ''))}",
            "notes": f"Found {timedtext_hits} TimedText subtitle tracks for Commons video clips.",
        })
    return results


def discover_wiktionary(iso: str, aliases: list[str]) -> list[dict[str, Any]]:
    """Discover CC BY-SA 4.0 Wiktionary lemma categories for target language aliases."""
    total_found = 0
    matched_cats: list[str] = []
    for name in aliases[:4]:
        clean = re.sub(r"\s+", "_", name.strip())
        if not clean:
            continue
        cat = f"Category:{clean}_lemmas"
        try:
            url = "https://en.wiktionary.org/w/api.php?" + urllib.parse.urlencode({
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmlimit": "200",
                "format": "json",
            })
            data = http_get_json(url, timeout=12)
            mems = data.get("query", {}).get("categorymembers", [])
            if mems:
                total_found += len(mems)
                matched_cats.append(cat)
        except Exception:
            continue
    if not total_found:
        return []
    return [{
        "id": f"wiktionary_{iso}_lemmas",
        "title": f"English Wiktionary ({', '.join(matched_cats)})",
        "channel": "Wiktionary",
        "license": "CC BY-SA 4.0",
        "status": "queued",
        "modality": "lexicon",
        "records": total_found,
        "url": f"https://en.wiktionary.org/wiki/{urllib.parse.quote(matched_cats[0])}",
        "notes": f"Found {total_found} CC BY-SA 4.0 lemma pages across {len(matched_cats)} category match(es).",
    }]


def discover_obs_playlist(iso: str, raw_dir: Path) -> list[dict[str, Any]]:
    d43_dir = raw_dir / "door43"
    if not d43_dir.exists():
        return []
    playlist_url = ""
    for zp in d43_dir.glob("*obs*.zip"):
        try:
            with zipfile.ZipFile(zp) as zf:
                for n in zf.namelist():
                    if n.lower().endswith("readme.md"):
                        txt = zf.read(n).decode("utf-8", errors="replace")
                        m = re.search(r"https://www\.youtube\.com/playlist\?list=[A-Za-z0-9_-]+", txt)
                        if m:
                            playlist_url = m.group(0)
                            break
        except Exception:
            pass
    if not playlist_url:
        return []

    en_obs_dir = raw_dir / "en_obs"
    en_obs_dir.mkdir(parents=True, exist_ok=True)
    for num in ("01", "02", "03"):
        p = en_obs_dir / f"{num}.md"
        if not p.exists():
            try:
                p.write_bytes(http_get_bytes(f"https://git.door43.org/unfoldingWord/en_obs/raw/branch/master/content/{num}.md", timeout=15))
            except Exception:
                pass

    count = 50
    try:
        dump = subprocess.check_output(["yt-dlp", "--flat-playlist", "--dump-single-json", playlist_url], text=True, timeout=30)
        pl_data = json.loads(dump)
        entries = pl_data.get("entries", []) or []
        if entries:
            count = len(entries)
        (raw_dir / "obs_playlist_inventory.json").write_text(json.dumps(pl_data, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

    return [{
        "id": "obs4all_playlist",
        "title": f"Door43 OBS4All ({count} Open Bible Stories)",
        "channel": "Door43 / YouTube",
        "license": "CC BY-SA 4.0",
        "status": "queued",
        "modality": "video->audio",
        "records": count,
        "url": playlist_url,
        "notes": "Video-only OBS playlist paired with unfoldingWord/en_obs English frames.",
    }]


def discover_archive_org(aliases: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for alias in aliases[:3]:
        try:
            q = f'"{alias}" AND ("Linguistic Survey of India" OR grammar OR vocabulary OR specimens)'
            url = "https://archive.org/advancedsearch.php?" + urllib.parse.urlencode({
                "q": q,
                "fl[]": "identifier,title,year",
                "rows": "6",
                "output": "json",
            })
            data = http_get_json(url, timeout=15)
            for doc in data.get("response", {}).get("docs", []):
                ident = str(doc.get("identifier") or "")
                year_raw = str(doc.get("year") or "")
                m_yr = re.search(r"\d{4}", year_raw)
                yr = int(m_yr.group(0)) if m_yr else 9999
                if not ident or ident in seen or yr > 1928:
                    continue
                seen.add(ident)
                out.append({
                    "id": "archive_" + re.sub(r"[^a-z0-9]+", "_", ident.lower()).strip("_")[:36],
                    "title": f"{doc.get('title', ident)} ({yr})",
                    "channel": "Archive.org",
                    "license": f"Public Domain ({yr})",
                    "status": "queued",
                    "modality": "page_scans + text",
                    "records": 1,
                    "url": f"https://archive.org/details/{ident}",
                    "notes": f"Pre-1928 Public Domain candidate; prefer /page/n<leaf>_w1000.jpg vision extraction over _djvu.txt OCR.",
                })
        except Exception:
            continue
    return out[:4]


def discover_grn(iso: str) -> dict[str, Any]:
    grn_titles: list[str] = []
    note = "GRN ISO page indexed for oral story alignment"
    try:
        html = http_get_text(f"https://globalrecordings.net/en/iso/{iso}", timeout=15)
        for m in re.finditer(r'href="/en/program/(\d+)"[^>]*>([^<]+)<', html):
            grn_titles.append(f"#{m.group(1)} {m.group(2).strip()}")
        grn_titles = list(dict.fromkeys(grn_titles))
        if grn_titles:
            note = "Indexed GRN programs: " + ", ".join(grn_titles[:5])
    except urllib.error.HTTPError as e:
        note = f"GRN returned HTTP {e.code} to automated client; check via browser/partner feed."
    except Exception:
        note = "GRN lookup timed out or unavailable."

    return {
        "id": "grn_oral_programs",
        "title": f"Global Recordings Network ({iso})",
        "channel": "GRN",
        "license": "GRN Oral Audio (Partner/Check)",
        "status": "queued",
        "modality": "audio",
        "records": len(grn_titles),
        "url": f"https://globalrecordings.net/en/iso/{iso}",
        "notes": note,
    }


def merge_sources(existing: list[dict[str, Any]], discovered: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge non-destructively so already-verified/extracted records are never wiped."""
    by_id: dict[str, dict[str, Any]] = {}
    for item in existing:
        if item.get("id"):
            by_id[str(item["id"])] = dict(item)

    for item in discovered:
        sid = str(item["id"])
        prev = by_id.get(sid)
        if not prev:
            # Also check matching URL so differently-keyed custom items aren't duplicated
            url = item.get("url")
            prev_by_url = next((v for v in by_id.values() if url and v.get("url") == url), None)
            if prev_by_url:
                prev = prev_by_url
                sid = str(prev["id"])
        if prev and prev.get("status") == "verified_open" and int(prev.get("records") or 0) > 0:
            # Preserve verified extracted state
            continue
        by_id[sid] = {**(prev or {}), **item, "id": sid}

    return list(by_id.values())


def main() -> None:
    ap = argparse.ArgumentParser(description="Reusable creative multi-channel harvester for Project Rosetta.")
    ap.add_argument("--iso", required=True, help="ISO 639-3 code (e.g. gju, mai, taj)")
    ap.add_argument("--aliases", default="", help="Comma-separated extra autonyms/spellings")
    ap.add_argument("--discover-only", action="store_true", help="Index & classify sources without downloading media")
    ap.add_argument("--download-media", action="store_true", help="Download & convert open audio/video clips to 16kHz MP3")
    ap.add_argument("--max-clips", type=int, default=6, help="Max open media clips to download per source")
    ap.add_argument("--job-file", type=Path, default=None, help="Optional launcher job JSON file")
    ap.add_argument("--sync-hub", action="store_true", help="Sync harvested corpus & provenance index to R2 via ai.frontierrnd.com")
    args = ap.parse_args()

    iso = args.iso.strip().lower()
    extra = [x.strip() for x in args.aliases.split(",") if x.strip()]
    do_download = bool(args.download_media and not args.discover_only)

    lang_dir = ROOT / "data" / "languages" / iso
    raw_dir = lang_dir / "raw"
    ledger_path = lang_dir / "harvest_ledger.jsonl"
    inv_path = lang_dir / "sources_inventory.json"
    agent = os.environ.get("ROSETTA_AGENT", "creative-harvester")

    primary_name, aliases, blocklist = resolve_aliases(iso, extra)
    log_ledger(
        ledger_path,
        "creative_init",
        "running",
        f"Creative harvest ({'media' if do_download else 'discovery'}) for {primary_name} ({iso}) with aliases={aliases}",
        agent=agent,
    )

    discovered: list[dict[str, Any]] = []

    hf_hits = discover_huggingface(iso, aliases, blocklist, do_download, args.max_clips, raw_dir)
    discovered.extend(hf_hits)
    ref_count = sum(1 for h in hf_hits if h["status"] in ("reference_research", "reference_synthesized"))
    rej_count = sum(1 for h in hf_hits if h["status"] in ("rejected_dialect", "quarantined_dialect"))
    open_hf = sum(1 for h in hf_hits if h["status"] in ("verified_open", "transcribing"))
    log_ledger(
        ledger_path,
        "huggingface",
        "ok" if (open_hf or ref_count) else "warn",
        f"Hugging Face scan: {len(hf_hits)} dataset(s) matched ({open_hf} open, {ref_count} reference_research, {rej_count} rejected_dialect)",
        delta=f"+{len(hf_hits)} HF" if hf_hits else None,
        agent=agent,
    )

    wikt_hits = discover_wiktionary(iso, aliases)
    discovered.extend(wikt_hits)
    if wikt_hits:
        log_ledger(
            ledger_path,
            "wiktionary",
            "ok",
            wikt_hits[0]["notes"],
            delta=f"+{wikt_hits[0]['records']} lemmas",
            agent=agent,
        )

    commons_hits = discover_commons(iso, aliases, do_download, args.max_clips, raw_dir)
    discovered.extend(commons_hits)
    log_ledger(
        ledger_path,
        "commons",
        "ok" if commons_hits else "warn",
        f"Wikimedia Commons scan: {len(commons_hits)} open media collection(s) found",
        delta=f"+{commons_hits[0]['records']} clips" if commons_hits else None,
        agent=agent,
    )

    obs_hits = discover_obs_playlist(iso, raw_dir)
    discovered.extend(obs_hits)
    if obs_hits:
        log_ledger(
            ledger_path,
            "obs4all",
            "ok",
            f"Indexed Door43 OBS4All video playlist ({obs_hits[0]['records']} stories)",
            delta=f"{obs_hits[0]['records']} videos",
            agent=agent,
        )

    arch_hits = discover_archive_org(aliases)
    discovered.extend(arch_hits)
    log_ledger(
        ledger_path,
        "archive_org",
        "ok" if arch_hits else "warn",
        f"Archive.org pre-1928 Public Domain scan: {len(arch_hits)} candidate volume(s)",
        delta=f"+{len(arch_hits)} PD" if arch_hits else None,
        agent=agent,
    )

    grn_hit = discover_grn(iso)
    discovered.append(grn_hit)
    log_ledger(ledger_path, "grn", "ok" if grn_hit["records"] else "warn", grn_hit["notes"], agent=agent)

    existing_sources: list[dict[str, Any]] = []
    if inv_path.exists():
        try:
            prev = json.loads(inv_path.read_text(encoding="utf-8"))
            existing_sources = prev if isinstance(prev, list) else prev.get("sources", [])
        except Exception:
            existing_sources = []

    merged = merge_sources(existing_sources, discovered)
    inv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = inv_path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"iso3": iso, "aliases": aliases, "updated_at": utc_now(), "sources": merged}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp.replace(inv_path)

    log_ledger(
        ledger_path,
        "creative_complete",
        "ok",
        f"Creative discovery complete for {primary_name} ({iso}): {len(merged)} total sources cataloged in sources_inventory.json",
        delta=f"{len(merged)} sources",
        agent=agent,
    )
    if args.sync_hub:
        try:
            import sys as _sys
            if str(Path(__file__).resolve().parent) not in _sys.path:
                _sys.path.insert(0, str(Path(__file__).resolve().parent))
            from sync_corpus_to_r2 import sync_language as sync_corpus_language
            sync_corpus_language(iso, register_resources=True, agent_id=agent)
        except Exception as exc:
            print(f"[creative-warn] R2 corpus sync failed for {iso}: {exc}", flush=True)


if __name__ == "__main__":
    main()
