#!/usr/bin/env python3
"""Fetch the complete 66-book Berean Standard Bible (BSB — Public Domain)
from the Free Use Bible API (https://bible.helloao.org/api/BSB/) and emit:
  1. 66 clean USFM 3.0 books (`data/pivots/bsb_usfm/01_GEN.usfm` .. `67_REV.usfm`)
  2. `data/pivots/bsb_66_books_usfm.zip` (ready for Aquilla virtual-source import!)
  3. `data/pivots/bsb_vref_map.json` (`{"GEN 1:1": "In the beginning...", ...}`)
"""
from __future__ import annotations

import json
import re
import unicodedata
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "pivots" / "bsb_usfm"
OUT_ZIP = ROOT / "data" / "pivots" / "bsb_66_books_usfm.zip"
OUT_JSON = ROOT / "data" / "pivots" / "bsb_vref_map.json"
UA = {"User-Agent": "ProjectRosetta/0.1 (BSB-FreeUseBible-Fetcher)"}

BOOK_NUM_MAP = {
    "GEN": "01", "EXO": "02", "LEV": "03", "NUM": "04", "DEU": "05",
    "JOS": "06", "JDG": "07", "RUT": "08", "1SA": "09", "2SA": "10",
    "1KI": "11", "2KI": "12", "1CH": "13", "2CH": "14", "EZR": "15",
    "NEH": "16", "EST": "17", "JOB": "18", "PSA": "19", "PRO": "20",
    "ECC": "21", "SNG": "22", "ISA": "23", "JER": "24", "LAM": "25",
    "EZK": "26", "DAN": "27", "HOS": "28", "JOL": "29", "AMO": "30",
    "OBA": "31", "JON": "32", "MIC": "33", "NAM": "34", "HAB": "35",
    "ZEP": "36", "HAG": "37", "ZEC": "38", "MAL": "39",
    "MAT": "41", "MRK": "42", "LUK": "43", "JHN": "44", "ACT": "45",
    "ROM": "46", "1CO": "47", "2CO": "48", "GAL": "49", "EPH": "50",
    "PHP": "51", "COL": "52", "1TH": "53", "2TH": "54", "1TI": "55",
    "2TI": "56", "TIT": "57", "PHM": "58", "HEB": "59", "JAS": "60",
    "1PE": "61", "2PE": "62", "1JN": "63", "2JN": "64", "3JN": "65",
    "JUD": "66", "REV": "67",
}


def get_json(url: str) -> Any:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8"))


def flatten_verse_content(items: list[Any]) -> str:
    parts: list[str] = []
    for item in items:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            if "text" in item and isinstance(item["text"], str):
                parts.append(item["text"])
            elif "lineBreak" in item:
                parts.append(" ")
            elif "heading" in item or "noteId" in item:
                continue
    txt = " ".join(" ".join(parts).split())
    return unicodedata.normalize("NFC", txt).strip()


def fetch_book(book: dict[str, Any]) -> tuple[str, str, list[tuple[int, int, str]]]:
    code = book["id"].upper()
    name = book["commonName"]
    n_chaps = int(book["numberOfChapters"])
    verses: list[tuple[int, int, str]] = []
    for ch in range(1, n_chaps + 1):
        data = get_json(f"https://bible.helloao.org/api/BSB/{code}/{ch}.json")
        content = data.get("chapter", {}).get("content", [])
        for block in content:
            if isinstance(block, dict) and block.get("type") == "verse":
                vnum = int(block["number"])
                txt = flatten_verse_content(block.get("content", []))
                if txt:
                    verses.append((ch, vnum, txt))
    return code, name, verses


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = get_json("https://bible.helloao.org/api/BSB/books.json")
    books = meta["books"]
    print(f"Fetching {len(books)} books of Berean Standard Bible (BSB) from bible.helloao.org...")

    results: dict[str, tuple[str, list[tuple[int, int, str]]]] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {pool.submit(fetch_book, b): b["id"] for b in books}
        done = 0
        for f in as_completed(futs):
            code, name, vs = f.result()
            results[code] = (name, vs)
            done += 1
            if done % 15 == 0 or done == len(books):
                print(f"  Fetched {done}/{len(books)} books...", flush=True)

    vref_map: dict[str, str] = {}
    written_files: list[Path] = []
    for code, num in BOOK_NUM_MAP.items():
        if code not in results:
            continue
        name, vs = results[code]
        lines = [
            f"\\id {code} Berean Standard Bible (BSB, Public Domain via Free Use Bible API bible.helloao.org)",
            f"\\h {name}",
            f"\\toc1 {name}",
            f"\\toc2 {name}",
            f"\\toc3 {code}",
            f"\\mt1 {name}",
        ]
        cur_ch = -1
        for ch, vn, txt in vs:
            if ch != cur_ch:
                cur_ch = ch
                lines.append(f"\\c {ch}")
                lines.append("\\p")
            lines.append(f"\\v {vn} {txt}")
            vref_map[f"{code} {ch}:{vn}"] = txt
        p = OUT_DIR / f"{num}_{code}.usfm"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written_files.append(p)

    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(written_files):
            zf.write(p, arcname=p.name)

    OUT_JSON.write_text(json.dumps(vref_map, ensure_ascii=False), encoding="utf-8")
    print(f"DONE: {len(written_files)} BSB USFM books, {len(vref_map):,} verses -> {OUT_ZIP} ({OUT_ZIP.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
