#!/usr/bin/env python3
"""Project Rosetta — Universal Public, Government & NGO Parallel-Document Harvester.

Discovers and harvests non-Bible parallel documents whose exact source text is globally known
so low-resource languages gain rich legal, civic, health, agricultural, and everyday vocabulary
BEFORE translating a single verse of Scripture:

  1. UN OHCHR Universal Declaration of Human Rights (UDHR — 530+ languages, public XML!)
  2. Unicode CLDR (calendar, numbers, territories, kinship/time terms across 500+ locales)
  3. CLEAR Global / Translators Without Borders (TICO-19 health & disaster corpora via OPUS)
  4. Wikipedia & Wiktionary multilingual article/lexicon pairs
  5. Open Government & Civic Registry catalog (Mozambique, Tanzania, Indonesia, Nepal, Nigeria, Philippines)

Usage:
  python3 scripts/rosetta_public_docs.py --iso mgh
  python3 scripts/rosetta_public_docs.py --scan-panel
"""
from __future__ import annotations

import argparse
import json
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = ROOT / "panels" / "moonshot_10.json"
UDHR_INDEX_URL = "https://raw.githubusercontent.com/unicode-org/udhr/main/data/udhr/index.xml"
UA = {"User-Agent": "ProjectRosetta/0.1 (open-language-research)"}

# Curated open government, civic, and NGO parallel-document registries per target country
GOV_CIVIC_REGISTRIES: dict[str, list[dict[str, str]]] = {
    "Mozambique": [
        {"name": "UDHR Emakhuwa / Makhuwa (UN OHCHR)", "domain": "legal_human_rights", "url": "https://www.ohchr.org/en/universal-declaration-of-human-rights"},
        {"name": "Mozambique Constitution & Electoral Civic Guides (CNE / INDE)", "domain": "civic_government", "url": "https://www.cne.org.mz/"},
        {"name": "CLEAR Global / TWB Mozambique Health & Cyclone Guides (Makhuwa)", "domain": "health_disaster", "url": "https://clearglobal.org/"},
    ],
    "Tanzania": [
        {"name": "Tanzania Civic / Health Extension Guides (MoH / Swahili + Regional)", "domain": "health_civic", "url": "https://www.moh.go.tz/"},
        {"name": "African Storybook & Bloom Library Tanzania", "domain": "literacy_narrative", "url": "https://bloomlibrary.org/"},
    ],
    "Indonesia": [
        {"name": "Badan Bahasa Kemendikbudristek Regional Dictionaries & Folklore (Banjar/Musi/Batak)", "domain": "lexicon_folklore", "url": "https://badanbahasa.kemdikbud.go.id/"},
        {"name": "UDHR Indonesian Regional Editions (Banjar, Minangkabau, Javanese, Bugis)", "domain": "legal_human_rights", "url": "https://github.com/unicode-org/udhr"},
        {"name": "BPS / Regional Government Public-Health Pamphlets", "domain": "civic_health", "url": "https://www.bps.go.id/"},
    ],
    "Nepal": [
        {"name": "Nepal Law Commission & Local Government Acts (Maithili, Tamang, Nepali)", "domain": "legal_government", "url": "https://lawcommission.gov.np/"},
        {"name": "UDHR Maithili & Tamang (UN OHCHR)", "domain": "legal_human_rights", "url": "https://github.com/unicode-org/udhr"},
        {"name": "Nepal Ministry of Education Mother-Tongue Textbooks (CDC)", "domain": "education_literacy", "url": "https://moecdc.gov.np/"},
    ],
    "Nigeria": [
        {"name": "NCDC / WHO / TICO-19 Nigerian Fulfulde Health & Civic Corpora", "domain": "health_disaster", "url": "https://tico-19.github.io/"},
        {"name": "UDHR Fulfulde / Hausa / Igbo / Yoruba (UN OHCHR)", "domain": "legal_human_rights", "url": "https://github.com/unicode-org/udhr"},
        {"name": "INEC Voter & Civic Education Guides", "domain": "civic_government", "url": "https://www.inecnigeria.org/"},
    ],
    "Philippines": [
        {"name": "DepEd MTB-MLE Mother-Tongue Textbooks (Visayan / Capiznon / Hiligaynon)", "domain": "education_literacy", "url": "https://www.deped.gov.ph/"},
        {"name": "UDHR Philippine Languages (UN OHCHR)", "domain": "legal_human_rights", "url": "https://github.com/unicode-org/udhr"},
    ],
}


def fetch_udhr_index() -> list[dict[str, str]]:
    cache = ROOT / "data" / "catalogs" / "udhr_index.xml"
    if not cache.exists():
        req = urllib.request.Request(UDHR_INDEX_URL, headers=UA)
        data = urllib.request.urlopen(req, timeout=20).read()
        cache.write_bytes(data)
    root = ET.fromstring(cache.read_bytes())
    entries = []
    for el in root.findall("udhr"):
        entries.append({
            "key": el.attrib.get("f", ""),
            "iso3": el.attrib.get("iso639-3", "").lower(),
            "bcp47": el.attrib.get("bcp47", "").lower(),
            "name": el.attrib.get("n", ""),
            "stage": el.attrib.get("stage", ""),
        })
    return entries


def harvest_udhr_parallel(udhr_key: str, out_path: Path) -> list[dict[str, str]]:
    """Download UDHR XML in target language + English and align article-by-article."""
    def get_paras(key: str) -> dict[str, str]:
        url = f"https://raw.githubusercontent.com/unicode-org/udhr/main/data/udhr/udhr_{key}.xml"
        req = urllib.request.Request(url, headers=UA)
        xml_bytes = urllib.request.urlopen(req, timeout=20).read()
        tree = ET.fromstring(xml_bytes)
        out: dict[str, str] = {}
        # Strip XML namespace
        for art in tree.iter():
            tag = art.tag.split("}")[-1]
            if tag == "article":
                num = art.attrib.get("number", "")
                paras = [
                    " ".join("".join(p.itertext()).split())
                    for p in art
                    if p.tag.split("}")[-1] == "para"
                ]
                for pi, txt in enumerate(paras, 1):
                    if txt:
                        out[f"UDHR_Art{num}_p{pi}"] = txt
        return out

    en_map = get_paras("eng")
    tgt_map = get_paras(udhr_key)
    pairs = []
    for k, en_txt in en_map.items():
        if k in tgt_map:
            pairs.append({
                "id": k,
                "source_en": en_txt,
                "target": tgt_map[k],
                "origin": f"udhr:{udhr_key}",
                "domain": "legal_human_rights",
            })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-panel", action="store_true", help="Scan UDHR + Gov/Civic registries for all 10 Moonshot languages")
    ap.add_argument("--harvest-udhr", default=None, help="Harvest aligned UDHR XML for a given ISO 639-3 code")
    args = ap.parse_args()

    udhr = fetch_udhr_index()
    by_iso: dict[str, list[dict[str, str]]] = {}
    for e in udhr:
        by_iso.setdefault(e["iso3"], []).append(e)
    print(f"Loaded UN OHCHR UDHR catalog: {len(udhr)} editions across {len(by_iso)} ISO-639-3 languages.")

    if args.scan_panel:
        panel = json.loads(PANEL_PATH.read_text(encoding="utf-8"))
        print("\n=== PROJECT ROSETTA PUBLIC-DOCUMENT SCAN (10-LANGUAGE PORTFOLIO) ===")
        for lang in panel["languages"]:
            iso = lang["iso3"]
            ctry = lang["primary_country"]
            u_hits = by_iso.get(iso, [])
            # Also check close sister ISO (e.g. vmw Makhuwa for mgh Makhuwa-Meetto!)
            sister_hits = by_iso.get("vmw", []) if iso == "mgh" else []
            gov_hits = GOV_CIVIC_REGISTRIES.get(ctry, [])
            print(
                f"  {iso} ({lang['name']:22s}, {ctry:11s}) | "
                f"UDHR direct={[h['key'] for h in u_hits]} "
                f"{'| UDHR sister=' + str([h['key'] for h in sister_hits]) if sister_hits else ''} | "
                f"Gov/NGO sources={len(gov_hits)}"
            )

    if args.harvest_udhr:
        iso = args.harvest_udhr.lower()
        hits = by_iso.get(iso, [])
        if not hits:
            print(f"No direct UDHR edition for {iso}.")
            return
        key = hits[0]["key"]
        out_p = ROOT / "data" / "languages" / iso / f"rosetta_udhr_{key}.jsonl"
        pairs = harvest_udhr_parallel(key, out_p)
        print(f"Harvested {len(pairs)} aligned UN UDHR legal/civic parallel clauses for {iso} ({key}) -> {out_p}")
        if pairs:
            print("  Sample:", pairs[0]["id"], "| EN:", pairs[0]["source_en"][:75], "| TGT:", pairs[0]["target"][:75])


if __name__ == "__main__":
    main()
