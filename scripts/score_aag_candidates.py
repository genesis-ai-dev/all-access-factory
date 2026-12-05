#!/usr/bin/env python3
"""Phase 0: Score all living languages against ETEN All-Access Goals (AAG)
by cross-joining Joshua Project, Glottolog CLDF, BibleNLP/eBible,
Bible Brain downloadable catalog, Door43, and OPUS.

Also supports ingesting an optional official ProgressBible CSV export
via `--progress-bible-csv <path>` to override/confirm AAG status directly.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CATALOGS = ROOT / "data" / "catalogs"
BIBLE_BRAIN_DB = Path("/Users/ryderwishart/frontierrnd/bible-brain-audio-factory/data/catalog/catalog.sqlite3")

# Conservative OPSEC classification by primary country (for safe open-source planning)
RESTRICTED_COUNTRIES = {
    "North Korea", "Afghanistan", "Somalia", "Yemen", "Eritrea", "Libya",
    "Iran", "Sudan", "Syria", "Saudi Arabia", "Maldives", "Mauritania",
}
SENSITIVE_COUNTRIES = {
    "Pakistan", "Iraq", "Algeria", "Morocco", "Tunisia", "Egypt", "Uzbekistan",
    "Turkmenistan", "Tajikistan", "China", "Myanmar (Burma)", "Laos", "Vietnam",
    "Bangladesh", "Turkey", "Türkiye (Turkey)", "Oman", "Jordan", "Mali", "Niger", "Chad",
    "Burkina Faso", "Djibouti", "Comoros", "Azerbaijan", "Kazakhstan", "Kyrgyzstan",
}


def load_jp_languages(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        for row in r:
            if row and row[0] == "ROL3":
                headers = row
                break
        else:
            raise ValueError("ROL3 header not found in jp_all_languages.csv")
        for row in r:
            if not row or not row[0].strip():
                continue
            d = dict(zip(headers, row))
            iso = d["ROL3"].strip().lower()
            out[iso] = {
                "iso3": iso,
                "name": d.get("Language", "").strip(),
                "status": d.get("Status", "").strip(),
                "bible_status": int(d["BibleStatus"]) if d.get("BibleStatus", "").strip().isdigit() else 0,
                "bible_year": d.get("BibleYear", "").strip(),
                "nt_year": d.get("NTYear", "").strip(),
                "portions_year": d.get("PortionsYear", "").strip(),
                "has_jesus_film": d.get("JF", "").strip().upper() == "Y",
                "has_audio_recordings": d.get("AudioRecordings", "").strip().upper() == "Y",
                "youversion_id": d.get("YouVersion_ID", "").strip(),
            }
    return out


def load_jp_pgic(path: Path) -> dict[str, dict[str, Any]]:
    agg: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        for row in r:
            if row and row[0] == "ROG3":
                headers = row
                break
        else:
            raise ValueError("ROG3 header not found in jp_pgic.csv")
        for row in r:
            if not row or len(row) < 12:
                continue
            d = dict(zip(headers, row))
            iso = d.get("ROL3", "").strip().lower()
            if not iso:
                continue
            try:
                pop = int(float(d.get("Population", "0") or 0))
            except ValueError:
                pop = 0
            ctry = d.get("Ctry", "").strip()
            rel = d.get("PrimaryReligion", "").strip()
            try:
                pct_chr = float(d.get("PercentAdherents", "0") or 0)
            except ValueError:
                pct_chr = 0.0
            try:
                pct_ev = float(d.get("PercentEvangelical", "0") or 0)
            except ValueError:
                pct_ev = 0.0
            lr = d.get("LeastReached", "").strip().upper() == "Y"
            fr = d.get("Frontier", "").strip().upper() == "Y"

            rec = agg.setdefault(iso, {
                "total_pop": 0,
                "country_pops": defaultdict(int),
                "religion_pops": defaultdict(int),
                "weighted_chr": 0.0,
                "weighted_ev": 0.0,
                "least_reached_pop": 0,
                "frontier_pop": 0,
                "pgic_count": 0,
            })
            rec["total_pop"] += pop
            rec["country_pops"][ctry] += pop
            if rel:
                rec["religion_pops"][rel] += pop
            rec["weighted_chr"] += pop * pct_chr
            rec["weighted_ev"] += pop * pct_ev
            if lr:
                rec["least_reached_pop"] += pop
            if fr:
                rec["frontier_pop"] += pop
            rec["pgic_count"] += 1

    final: dict[str, dict[str, Any]] = {}
    for iso, rec in agg.items():
        pop = rec["total_pop"]
        top_ctry = max(rec["country_pops"].items(), key=lambda kv: kv[1])[0] if rec["country_pops"] else ""
        top_rel = max(rec["religion_pops"].items(), key=lambda kv: kv[1])[0] if rec["religion_pops"] else ""
        countries_sorted = [c for c, _ in sorted(rec["country_pops"].items(), key=lambda kv: -kv[1])[:5]]
        opsec = "OPEN"
        if top_ctry in RESTRICTED_COUNTRIES:
            opsec = "RESTRICTED"
        elif top_ctry in SENSITIVE_COUNTRIES:
            opsec = "SENSITIVE"
        final[iso] = {
            "total_pop": pop,
            "primary_country": top_ctry,
            "countries": countries_sorted,
            "primary_religion": top_rel,
            "pct_christian": round(rec["weighted_chr"] / pop, 2) if pop > 0 else 0.0,
            "pct_evangelical": round(rec["weighted_ev"] / pop, 2) if pop > 0 else 0.0,
            "least_reached": (rec["least_reached_pop"] / pop) >= 0.5 if pop > 0 else False,
            "frontier": (rec["frontier_pop"] / pop) >= 0.5 if pop > 0 else False,
            "opsec_tier": opsec,
            "pgic_count": rec["pgic_count"],
        }
    return final


def load_glottolog(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    by_iso: dict[str, dict[str, Any]] = {}
    family_members: dict[str, list[str]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            iso = (row.get("ISO639P3code") or "").strip().lower()
            if not iso:
                continue
            level = (row.get("Level") or "").strip()
            # Prefer language-level row over dialect
            if iso in by_iso and by_iso[iso]["level"] == "language" and level != "language":
                continue
            fam = (row.get("Family_ID") or "").strip()
            by_iso[iso] = {
                "glottocode": (row.get("Glottocode") or "").strip(),
                "glottolog_name": (row.get("Name") or "").strip(),
                "macroarea": (row.get("Macroarea") or "").strip(),
                "family_id": fam,
                "level": level,
                "is_isolate": (row.get("Is_Isolate") or "").strip().lower() == "true",
                "first_doc_year": (row.get("First_Year_Of_Documentation") or "").strip(),
                "last_doc_year": (row.get("Last_Year_Of_Documentation") or "").strip(),
                "lat": (row.get("Latitude") or "").strip(),
                "lon": (row.get("Longitude") or "").strip(),
            }
            if fam:
                family_members[fam].append(iso)
    return by_iso, family_members


def load_ebible(trans_path: Path, counts_path: Path) -> dict[str, dict[str, Any]]:
    by_iso: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "ebible_count": 0,
        "max_ot_verses": 0,
        "max_nt_verses": 0,
        "max_total_verses": 0,
        "has_open_ebible": False,
        "ebible_ids": [],
    })
    counts_by_file: dict[str, tuple[int, int, int]] = {}
    with counts_path.open(encoding="utf-8") as f:
        hdr = f.readline().strip().split("\t")
        idx_ot = hdr.index("OT")
        idx_nt = hdr.index("NT")
        idx_tot = hdr.index("Total")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(idx_ot, idx_nt, idx_tot):
                continue
            fn = parts[0]
            counts_by_file[fn] = (int(parts[idx_tot]), int(parts[idx_ot]), int(parts[idx_nt]))

    with trans_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            iso = (row.get("languageCode") or "").strip().lower()
            tid = (row.get("translationId") or "").strip()
            if not iso:
                continue
            ot_v = int(row["OTverses"]) if (row.get("OTverses") or "").isdigit() else 0
            nt_v = int(row["NTverses"]) if (row.get("NTverses") or "").isdigit() else 0
            tot_v = ot_v + nt_v
            fn = f"{iso}-{tid}.txt"
            if fn in counts_by_file:
                tot_v, ot_v, nt_v = counts_by_file[fn]
            rec = by_iso[iso]
            rec["ebible_count"] += 1
            rec["max_ot_verses"] = max(rec["max_ot_verses"], ot_v)
            rec["max_nt_verses"] = max(rec["max_nt_verses"], nt_v)
            rec["max_total_verses"] = max(rec["max_total_verses"], tot_v)
            if (row.get("Redistributable") or "").strip().lower() == "true":
                rec["has_open_ebible"] = True
            if len(rec["ebible_ids"]) < 5:
                rec["ebible_ids"].append(f"{iso}-{tid}({ot_v}OT/{nt_v}NT)")
    # Also incorporate any corpus files in verse_counts.tsv not listed in translations.csv
    for fn, (tot_v, ot_v, nt_v) in counts_by_file.items():
        iso = fn.split("-")[0].strip().lower()
        if len(iso) == 3:
            rec = by_iso[iso]
            rec["max_ot_verses"] = max(rec["max_ot_verses"], ot_v)
            rec["max_nt_verses"] = max(rec["max_nt_verses"], nt_v)
            rec["max_total_verses"] = max(rec["max_total_verses"], tot_v)
            tag = fn.replace(".txt", "") + f"({ot_v}OT/{nt_v}NT)"
            if tag not in rec["ebible_ids"] and len(rec["ebible_ids"]) < 5:
                rec["ebible_ids"].append(tag)
                rec["ebible_count"] += 1
    return dict(by_iso)


def load_bible_brain(db_path: Path) -> dict[str, dict[str, Any]]:
    if not db_path.exists():
        return {}
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    out: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "bb_filesets": 0,
        "bb_has_ot": False,
        "bb_has_nt": False,
        "bb_has_portion": False,
        "bb_has_clean_audio": False,
        "bb_has_timestamps": False,
        "bb_has_paired_text": False,
    })
    for row in cur.execute(
        "SELECT lower(iso3), testament, is_drama, has_timestamps, paired_text_fileset_id FROM filesets WHERE iso3 IS NOT NULL"
    ):
        iso, test, is_drama, has_ts, paired_txt = row
        if not iso:
            continue
        rec = out[iso]
        rec["bb_filesets"] += 1
        t = (test or "").upper()
        if "OT" in t or t in ("C", "COMPLETE", "FULL"):
            rec["bb_has_ot"] = True
        if "NT" in t or t in ("C", "COMPLETE", "FULL"):
            rec["bb_has_nt"] = True
        if "P" in t or "STORY" in t:
            rec["bb_has_portion"] = True
        if is_drama == 0:
            rec["bb_has_clean_audio"] = True
        if has_ts:
            rec["bb_has_timestamps"] = True
        if paired_txt:
            rec["bb_has_paired_text"] = True
    con.close()
    return dict(out)


def load_door43(path: Path) -> set[str]:
    if not path.exists():
        return set()
    d = json.loads(path.read_text(encoding="utf-8"))
    items = d.get("data", d) if isinstance(d, dict) else d
    isos = set()
    for item in items:
        if isinstance(item, dict):
            code = (item.get("lc") or item.get("code") or item.get("identifier") or "").strip().lower()
            if code:
                isos.add(code)
        elif isinstance(item, str):
            isos.add(item.strip().lower())
    return isos


def load_opus(path: Path) -> set[str]:
    if not path.exists():
        return set()
    d = json.loads(path.read_text(encoding="utf-8"))
    langs = d.get("languages", []) if isinstance(d, dict) else []
    return {str(x).strip().lower() for x in langs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--progress-bible-csv", type=Path, default=None, help="Optional official ProgressBible CSV export")
    parser.add_argument("--out-json", type=Path, default=ROOT / "data" / "catalogs" / "aag_scored_candidates.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "docs" / "aag_candidate_shortlist.md")
    args = parser.parse_args()

    jp_lang = load_jp_languages(CATALOGS / "jp_all_languages.csv")
    jp_pgic = load_jp_pgic(CATALOGS / "jp_pgic.csv")
    glotto, family_members = load_glottolog(CATALOGS / "glottolog_languages.csv")
    ebible = load_ebible(CATALOGS / "ebible_translations.csv", CATALOGS / "ebible_verse_counts.tsv")
    bb = load_bible_brain(BIBLE_BRAIN_DB)
    d43 = load_door43(CATALOGS / "door43_languages.json")
    opus = load_opus(CATALOGS / "opus_languages.json")

    # Identify all languages that ALREADY have a Full Bible in eBible (OT >= 20000 and NT >= 7000)
    full_bible_ebible_isos = {
        iso for iso, rec in ebible.items()
        if rec["max_ot_verses"] >= 20000 and rec["max_nt_verses"] >= 7000
    }
    family_full_bibles: dict[str, list[str]] = defaultdict(list)
    for fam, members in family_members.items():
        for m in members:
            if m in full_bible_ebible_isos:
                family_full_bibles[fam].append(m)

    candidates: list[dict[str, Any]] = []
    tier_counts = defaultdict(int)

    for iso, lang in jp_lang.items():
        if lang["status"] != "L":
            continue
        pg = jp_pgic.get(iso, {})
        pop = pg.get("total_pop", 0)
        if pop < 5_000:
            continue

        eb = ebible.get(iso, {})
        bbr = bb.get(iso, {})
        gl = glotto.get(iso, {})

        has_full_bible = (
            lang["bible_status"] == 5
            or bool(lang["bible_year"])
            or (eb.get("max_ot_verses", 0) >= 20000 and eb.get("max_nt_verses", 0) >= 7000)
            or (bbr.get("bb_has_ot", False) and bbr.get("bb_has_nt", False))
        )
        has_nt = (
            has_full_bible
            or lang["bible_status"] == 4
            or bool(lang["nt_year"])
            or eb.get("max_nt_verses", 0) >= 6500
            or bbr.get("bb_has_nt", False)
        )
        has_portions = (
            has_nt
            or lang["bible_status"] == 3
            or bool(lang["portions_year"])
            or eb.get("max_total_verses", 0) > 0
            or bbr.get("bb_has_portion", False)
            or (iso in d43)
        )

        # Determine ETEN All-Access Goal (2033) status
        if pop >= 500_000:
            aag_required = "Full Bible"
            aag_met = has_full_bible
        else:
            aag_required = "New Testament"
            aag_met = has_nt

        if aag_met:
            continue

        # Assign Portfolio Tier
        if pop >= 500_000 and has_nt and not has_full_bible:
            tier = "Tier 1: 500k+ OT Gap (NT Exists)"
        elif has_portions and not has_nt:
            tier = "Tier 2: Portions-Only Gap"
        elif not has_portions:
            tier = "Tier 3: Zero-Scripture Frontier"
        else:
            continue

        fam = gl.get("family_id", "")
        sisters = sorted(set(family_full_bibles.get(fam, [])) - {iso})

        # Compute transparent composite score (0-100)
        pop_score = min(20.0, 20.0 * (math.log10(max(pop, 5000)) - 3.7) / 3.3)

        # Seed & linguistic harvestability score (0-35)
        seed_score = 0.0
        if eb.get("max_nt_verses", 0) >= 6500:
            seed_score += 14.0
            if eb.get("has_open_ebible"):
                seed_score += 4.0
        elif eb.get("max_total_verses", 0) > 0:
            seed_score += min(10.0, 4.0 + 6.0 * (eb["max_total_verses"] / 3000.0))
        if bbr.get("bb_filesets", 0) > 0:
            seed_score += 5.0
            if bbr.get("bb_has_timestamps"):
                seed_score += 2.0
            if bbr.get("bb_has_paired_text"):
                seed_score += 2.0
        if iso in d43:
            seed_score += 5.0
        if iso in opus:
            seed_score += 4.0
        if lang["has_audio_recordings"]:
            seed_score += 2.0
        if lang["has_jesus_film"]:
            seed_score += 2.0
        if gl.get("first_doc_year"):
            seed_score += 3.0
        seed_score = min(35.0, seed_score)

        # Sister-language Full-Bible bridge score (0-20)
        sister_score = min(20.0, len(sisters) * 4.0) if sisters else 0.0

        # DMM / community engagement & reachability score (0-15)
        # Prefer regions with active Christian/DMM bridge potential + high unreached need
        dmm_score = 5.0
        if pg.get("least_reached"):
            dmm_score += 4.0
        if pg.get("pct_christian", 0.0) >= 0.5:
            dmm_score += 4.0  # existing indigenous believer foothold for DMM ownership
        if lang["has_jesus_film"] or lang["has_audio_recordings"]:
            dmm_score += 2.0
        dmm_score = min(15.0, dmm_score)

        # OPSEC feasibility score (0-10)
        opsec = pg.get("opsec_tier", "OPEN")
        opsec_score = 10.0 if opsec == "OPEN" else (5.0 if opsec == "SENSITIVE" else 0.0)

        total_score = round(pop_score + seed_score + sister_score + dmm_score + opsec_score, 2)
        tier_counts[tier] += 1

        candidates.append({
            "iso3": iso,
            "name": lang["name"],
            "glottocode": gl.get("glottocode", ""),
            "macroarea": gl.get("macroarea", ""),
            "family_id": fam,
            "primary_country": pg.get("primary_country", ""),
            "countries": pg.get("countries", []),
            "primary_religion": pg.get("primary_religion", ""),
            "total_pop": pop,
            "pct_christian": pg.get("pct_christian", 0.0),
            "pct_evangelical": pg.get("pct_evangelical", 0.0),
            "least_reached": pg.get("least_reached", False),
            "frontier": pg.get("frontier", False),
            "opsec_tier": opsec,
            "jp_bible_status": lang["bible_status"],
            "nt_year": lang["nt_year"],
            "portions_year": lang["portions_year"],
            "aag_required": aag_required,
            "tier": tier,
            "ebible_nt_verses": eb.get("max_nt_verses", 0),
            "ebible_ot_verses": eb.get("max_ot_verses", 0),
            "ebible_open": eb.get("has_open_ebible", False),
            "ebible_ids": eb.get("ebible_ids", []),
            "bb_filesets": bbr.get("bb_filesets", 0),
            "bb_timestamps": bbr.get("bb_has_timestamps", False),
            "bb_paired_text": bbr.get("bb_has_paired_text", False),
            "in_door43": iso in d43,
            "in_opus": iso in opus,
            "has_jesus_film": lang["has_jesus_film"],
            "has_audio_recordings": lang["has_audio_recordings"],
            "doc_years": f"{gl.get('first_doc_year', '')}-{gl.get('last_doc_year', '')}".strip("-"),
            "sister_full_bible_count": len(sisters),
            "sister_full_bible_sample": sisters[:6],
            "score": total_score,
        })

    candidates.sort(key=lambda x: (-x["score"], -x["total_pop"]))

    summary = {
        "total_unmet_aag_candidates_pop_5k_plus": len(candidates),
        "tier_counts": dict(tier_counts),
        "top_tier1": [c for c in candidates if c["tier"].startswith("Tier 1")][:25],
        "top_tier2": [c for c in candidates if c["tier"].startswith("Tier 2")][:25],
        "top_tier3": [c for c in candidates if c["tier"].startswith("Tier 3")][:25],
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean human-readable shortlist report
    lines = [
        "# Phase 0: Global Unmet ETEN All-Access Goal (AAG) Candidate Shortlist",
        "",
        f"Total living languages (`pop >= 5,000`) estimated unmet against ETEN 2033 AAG across Joshua Project × Glottolog × BibleNLP/eBible × Bible Brain × Door43 × OPUS: **{len(candidates):,}**",
        "",
        "| Portfolio Tier | Unmet Languages (`pop >= 5k`) |",
        "| :--- | ---: |",
    ]
    for t, cnt in sorted(tier_counts.items()):
        lines.append(f"| {t} | {cnt:,} |")
    lines.append("")
    lines.append("> **Verification Note:** Statuses below are derived from Joshua Project + eBible + Bible Brain and should be cross-verified against your official `progress.bible` login/export (some recently published Full Bibles may not yet be reflected in Joshua Project).")
    lines.append("")

    for label, key in [
        ("## Tier 1 — 500k+ Speakers, NT Exists, Full Bible (OT) Unmet (Top 20)", "top_tier1"),
        ("## Tier 2 — Portions-Only AAG Gaps (Top 20)", "top_tier2"),
        ("## Tier 3 — Zero-Scripture Frontier Candidates with Linguistic / Sister-Bible Bridges (Top 20)", "top_tier3"),
    ]:
        lines.append(label)
        lines.append("")
        lines.append("| Rank | ISO | Language | Country | Pop | OPSEC | eBible (OT/NT) | BB Audio | Door43 | OPUS | JF/Aud | Doc Yrs | Sister Full Bibles | Score |")
        lines.append("|---:|:---|:---|:---|---:|:---|:---|---:|:---:|:---:|:---:|:---|---:|---:|")
        for idx, c in enumerate(summary[key][:20], 1):
            eb_s = f"{c['ebible_ot_verses']}/{c['ebible_nt_verses']}" + ("*" if c["ebible_open"] else "")
            jf_a = ("JF" if c["has_jesus_film"] else "-") + "/" + ("A" if c["has_audio_recordings"] else "-")
            lines.append(
                f"| {idx} | `{c['iso3']}` | {c['name']} | {c['primary_country']} | {c['total_pop']:,} | {c['opsec_tier']} | {eb_s} | {c['bb_filesets']} | {'Y' if c['in_door43'] else '-'} | {'Y' if c['in_opus'] else '-'} | {jf_a} | {c['doc_years'] or '-'} | {c['sister_full_bible_count']} | **{c['score']:.1f}** |"
            )
        lines.append("")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.out_json} and {args.out_md}")
    print("Tier counts:", dict(tier_counts))
    for k in ("top_tier1", "top_tier2", "top_tier3"):
        print(f"\n=== {k} (top 8) ===")
        for c in summary[k][:8]:
            print(
                f"  {c['iso3']} {c['name']:24s} | {c['primary_country']:15s} | pop={c['total_pop']:>10,} | "
                f"eb={c['ebible_ot_verses']}/{c['ebible_nt_verses']} | bb={c['bb_filesets']:2d} | "
                f"d43={int(c['in_door43'])} opus={int(c['in_opus'])} | sis={c['sister_full_bible_count']:3d} | "
                f"{c['opsec_tier']:9s} | score={c['score']}"
            )


if __name__ == "__main__":
    main()
