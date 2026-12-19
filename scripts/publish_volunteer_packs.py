#!/usr/bin/env python3
"""
Publish zero-leakage open language packs to R2 and seed starter Project Rosetta
Compute missions on https://ai.frontierrnd.com.

Safety guardrails:
  - Only languages with opsec_tier == "OPEN" are published.
  - A sources inventory marked SENSITIVE or RESTRICTED is also withheld,
    even when the language row itself is OPEN.
  - NEVER reads splits/test.jsonl, reference_only/, or copyrighted texts.
  - All drafted outputs must be framed as Open AI First-Draft Starter Kits (CC0 1.0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from rosetta_playbook import compute_seed_pack_hash, load_or_init_playbook
DEFAULT_TOKEN_FILE = Path.home() / ".config" / "project-rosetta" / "admin.token"

STARTER_CHUNKS = [
    ("MRK_1", "MRK", 1, 1, 15),
    ("GEN_1", "GEN", 1, 1, 15),
    ("RUT_1", "RUT", 1, 1, 15),
    ("JON_1", "JON", 1, 1, 15),
    ("JHN_1", "JHN", 1, 1, 15),
]


def load_token(token_arg: str | None) -> str:
    if token_arg:
        return token_arg.strip()
    for env_key in ("ROSETTA_ADMIN_TOKEN", "PUBLISH_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    if DEFAULT_TOKEN_FILE.exists():
        return DEFAULT_TOKEN_FILE.read_text(encoding="utf-8").strip()
    raise SystemExit(
        f"No admin token found. Set ROSETTA_ADMIN_TOKEN or write {DEFAULT_TOKEN_FILE}."
    )


def put_blob_json(api_base: str, token: str, key: str, obj: object) -> tuple[str, str, int]:
    raw = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    rel = key[len("rosetta/") :] if key.startswith("rosetta/") else key
    url = f"{api_base.rstrip('/')}/api/rosetta/blob/{rel}"
    req = urllib.request.Request(
        url,
        data=raw,
        method="PUT",
        headers={
            "Authorization": f"Bearer {token}",
            "X-Content-SHA256": sha,
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "project-rosetta-pack-publisher/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        resp.read()
    return key, sha, len(raw)


def post_json(api_base: str, token: str, path: str, payload: dict) -> dict:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    url = f"{api_base.rstrip('/')}{path}"
    req = urllib.request.Request(
        url,
        data=raw,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "project-rosetta-pack-publisher/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "project-rosetta-pack-publisher/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_vref_and_pivots() -> tuple[dict[str, int], dict[str, str], dict[str, list[str]]]:
    vref_path = ROOT / "data" / "catalogs" / "vref.txt"
    vref_lines = vref_path.read_text(encoding="utf-8").splitlines()
    vref_to_idx = {v.strip(): i for i, v in enumerate(vref_lines) if v.strip()}

    bsb_path = ROOT / "data" / "pivots" / "bsb_vref_map.json"
    bsb_map: dict[str, str] = json.loads(bsb_path.read_text(encoding="utf-8"))

    pivots: dict[str, list[str]] = {}
    for p in sorted((ROOT / "data" / "pivots").glob("*.txt")):
        pid = p.stem
        pivots[pid] = p.read_text(encoding="utf-8").splitlines()

    return vref_to_idx, bsb_map, pivots


BLOCKED_SOURCE_TIERS = {"RESTRICTED", "SENSITIVE"}


def sources_inventory_blocks_public(sources_inv: object) -> bool:
    """True when a published sources inventory is not cleared for public compute."""
    if not isinstance(sources_inv, dict):
        return False
    tier = str(sources_inv.get("opsec_tier") or "").strip().upper()
    return tier in BLOCKED_SOURCE_TIERS


def safe_read_json(path: Path) -> object | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_lexicon_sample(path: Path, limit: int = 80) -> list[dict[str, str]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return []
    headers = [h.strip() for h in lines[0].split("\t")]
    out = []
    for line in lines[1 : 1 + limit]:
        parts = line.split("\t")
        if len(parts) >= 2:
            row = {headers[i] if i < len(headers) else f"col_{i}": parts[i].strip() for i in range(len(parts))}
            out.append(row)
    return out


def read_train_samples(lang_dir: Path, limit: int = 12) -> list[dict]:
    # STRICT ZERO-LEAKAGE: only read splits/train.jsonl, NEVER splits/test.jsonl or dev.jsonl
    train_path = lang_dir / "splits" / "train.jsonl"
    if not train_path.exists():
        return []
    samples = []
    with train_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                samples.append(
                    {
                        "vref": rec.get("vref"),
                        "source": rec.get("source") or rec.get("en") or rec.get("pivot"),
                        "target": rec.get("target") or rec.get("text"),
                        "origin": rec.get("origin") or rec.get("source_layer"),
                    }
                )
            except Exception:
                continue
            if len(samples) >= limit:
                break
    return samples


def build_chunk_payload(
    iso3: str,
    lang_name: str,
    sister_pivots: list[str],
    chunk_id: str,
    book: str,
    chapter: int,
    start_v: int,
    end_v: int,
    vref_to_idx: dict[str, int],
    bsb_map: dict[str, str],
    pivots: dict[str, list[str]],
) -> dict:
    verses = []
    for v in range(start_v, end_v + 1):
        vref = f"{book} {chapter}:{v}"
        idx = vref_to_idx.get(vref)
        bsb_text = bsb_map.get(vref, "")
        sis_map = {}
        if idx is not None:
            for pid in sister_pivots:
                if pid in pivots and idx < len(pivots[pid]):
                    val = pivots[pid][idx].strip()
                    if val:
                        sis_map[pid] = val
        if bsb_text:
            verses.append(
                {
                    "vref": vref,
                    "bsb_english": bsb_text,
                    "sister_pivots": sis_map,
                }
            )
    return {
        "schema": "project-rosetta-pack-chunk/v1",
        "iso3": iso3,
        "language_name": lang_name,
        "chunk_id": chunk_id,
        "book": book,
        "chapter": chapter,
        "verse_range": f"{start_v}-{end_v}",
        "license_notice": "BSB (CC0 / Public Domain) + open sister pivots. Draft outputs must be dedicated CC0 1.0 (Public Domain) as Open AI First-Draft Starter Kits.",
        "verses": verses,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="https://ai.frontierrnd.com")
    parser.add_argument("--token", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    token = load_token(args.token)
    live_langs = get_json(f"{args.api.rstrip('/')}/api/rosetta/languages").get("languages", [])
    panel_data = safe_read_json(ROOT / "panels" / "moonshot_10.json") or {}
    panel_by_iso = {
        l["iso3"].lower(): l
        for l in (panel_data.get("languages", []) if isinstance(panel_data, dict) else [])
        if isinstance(l, dict) and l.get("iso3")
    }

    vref_to_idx, bsb_map, pivots = load_vref_and_pivots()

    open_langs = [l for l in live_langs if str(l.get("opsec_tier", "")).upper() == "OPEN"]
    print(f"Found {len(open_langs)} OPEN languages on {args.api}")

    uploaded_count = 0
    withheld_isos: set[str] = set()
    for lang in open_langs:
        iso3 = str(lang["iso3"]).lower()
        name = str(lang.get("name") or iso3.upper())
        lang_dir = ROOT / "data" / "languages" / iso3
        panel_entry = panel_by_iso.get(iso3, {})
        sources_inv = safe_read_json(lang_dir / "sources_inventory.json")
        if sources_inventory_blocks_public(sources_inv):
            withheld_isos.add(iso3)
            print(f"  [skip] {iso3} ({name}): sources inventory is not OPEN")
            continue

        sister_pivots: list[str] = []
        if isinstance(lang.get("sister_pivots_json"), str) and lang["sister_pivots_json"]:
            try:
                sister_pivots = json.loads(lang["sister_pivots_json"])
            except Exception:
                sister_pivots = []
        if not sister_pivots and isinstance(panel_entry.get("sister_pivots"), list):
            sister_pivots = panel_entry["sister_pivots"]
        if not sister_pivots:
            sister_pivots = ["eng-engULB"]

        manifest = safe_read_json(lang_dir / "seed_manifest.json")
        ortho = safe_read_json(lang_dir / "orthography_profile.json")
        ono = safe_read_json(lang_dir / "onomasticon_profile.json")
        lexicon_sample = read_lexicon_sample(lang_dir / "lexicon.tsv", limit=80)
        train_samples = read_train_samples(lang_dir, limit=12)

        grammar_excerpt = None
        gpath = lang_dir / "grammar_dossier.md"
        if gpath.exists():
            grammar_excerpt = gpath.read_text(encoding="utf-8")[:6000]

        chunk_keys = {}
        for chunk_id, book, chap, sv, ev in STARTER_CHUNKS:
            chunk_obj = build_chunk_payload(
                iso3, name, sister_pivots, chunk_id, book, chap, sv, ev, vref_to_idx, bsb_map, pivots
            )
            chunk_key = f"rosetta/packs/{iso3}/chunks/{chunk_id}.json"
            chunk_keys[chunk_id] = chunk_key
            if not args.dry_run:
                put_blob_json(args.api, token, chunk_key, chunk_obj)
                uploaded_count += 1

        playbook = load_or_init_playbook(iso3, save=True)
        pack_hash = compute_seed_pack_hash(iso3)
        pack_summary = {
            "schema": "project-rosetta-pack-summary/v1",
            "iso3": iso3,
            "name": name,
            "opsec_tier": "OPEN",
            "tier": lang.get("tier"),
            "primary_country": lang.get("primary_country"),
            "family": lang.get("family"),
            "population": lang.get("population"),
            "trade_language": lang.get("trade_language"),
            "sister_pivots": sister_pivots,
            "seed_pack_hash": pack_hash["seed_pack_hash"],
            "playbook": playbook,
            "seed_manifest": manifest,
            "orthography_profile": ortho,
            "onomasticon_summary": {
                "primary_convention": ono.get("primary_convention") if isinstance(ono, dict) else None,
                "secondary_convention": ono.get("secondary_convention") if isinstance(ono, dict) else None,
                "anchors_matched": ono.get("anchors_matched") if isinstance(ono, dict) else None,
            }
            if isinstance(ono, dict)
            else None,
            "sources_inventory": sources_inv,
            "lexicon_sample_count": len(lexicon_sample),
            "lexicon_sample": lexicon_sample,
            "train_sample_count": len(train_samples),
            "train_samples_zero_leakage": train_samples,
            "grammar_excerpt": grammar_excerpt,
            "available_chunks": chunk_keys,
            "zero_leakage_attestation": "Excludes splits/test.jsonl, human CAPTCHA honeypots, sealed Golden-Path verses, and non-redistributable texts.",
        }

        summary_key = f"rosetta/packs/{iso3}/pack_summary.json"
        if not args.dry_run:
            put_blob_json(args.api, token, summary_key, pack_summary)
            uploaded_count += 1
        print(f"  [pack] {iso3} ({name}): {len(chunk_keys)} chunks + summary")

    # Seed balanced starter missions across frontier_orchestrator and worker_fallback
    missions = [
        # --- Frontier Orchestrator Missions ---
        {
            "mission_id": "msn_bjn_brief_mrk_1",
            "iso3": "bjn",
            "kind": "orchestrate_chapter_brief",
            "required_tier": "frontier_orchestrator",
            "priority": 95,
            "title": "Banjar (bjn) — Orchestrate Mark 1:1–15 Translation Brief",
            "instructions": (
                "Inspect the Banjar seed pack, Malay/Indonesian sister pivot (ind-indayt), and living grammar. "
                "Produce a structured `execution_brief` (theological key terms, Banjarese vs Indonesian/Minangkabau lexical distinctions, "
                "orthography/affix rules, and verse-by-verse notes for MRK 1:1-15) plus `chunk_key` so smaller fallback models can draft accurately."
            ),
            "payload_json": json.dumps({"chunk_key": "rosetta/packs/bjn/chunks/MRK_1.json", "book": "MRK", "chapter": 1, "verses": "1-15"}),
        },
        {
            "mission_id": "msn_gju_brief_mrk_1",
            "iso3": "gju",
            "kind": "orchestrate_chapter_brief",
            "required_tier": "frontier_orchestrator",
            "priority": 95,
            "title": "Gujari (gju) — Orchestrate Mark 1:1–15 Translation Brief",
            "instructions": (
                "Inspect the Gujari seed pack, Hindi/Urdu/Punjabi contact patterns, and living grammar. "
                "Produce an `execution_brief` with key theological terms, Gujari morphosyntax constraints, and verse notes for MRK 1:1-15 "
                "so fallback workers can generate clean Open AI First-Draft Starter Kit verses."
            ),
            "payload_json": json.dumps({"chunk_key": "rosetta/packs/gju/chunks/MRK_1.json", "book": "MRK", "chapter": 1, "verses": "1-15"}),
        },
        {
            "mission_id": "msn_gju_brief_gen_1",
            "iso3": "gju",
            "kind": "orchestrate_chapter_brief",
            "required_tier": "frontier_orchestrator",
            "priority": 90,
            "title": "Gujari (gju) — Orchestrate Genesis 1:1–15 Translation Brief",
            "instructions": (
                "Create a structured `execution_brief` for Genesis 1:1-15 in Gujari using hin-hin2017 and BSB source, locking creation terminology and script conventions."
            ),
            "payload_json": json.dumps({"chunk_key": "rosetta/packs/gju/chunks/GEN_1.json", "book": "GEN", "chapter": 1, "verses": "1-15"}),
        },
        {
            "mission_id": "msn_cps_brief_mrk_1",
            "iso3": "cps",
            "kind": "orchestrate_chapter_brief",
            "required_tier": "frontier_orchestrator",
            "priority": 88,
            "title": "Capiznon (cps) — Orchestrate Mark 1:1–15 Translation Brief",
            "instructions": (
                "Using Cebuano (ceb-cebulb) and Tagalog (tgl-tglulb) sister pivots, build an `execution_brief` highlighting Visayan/Capiznon lexical distinctions (e.g. l/y morphophonemics) for Mark 1:1-15."
            ),
            "payload_json": json.dumps({"chunk_key": "rosetta/packs/cps/chunks/MRK_1.json", "book": "MRK", "chapter": 1, "verses": "1-15"}),
        },
        {
            "mission_id": "msn_fuv_brief_mrk_1",
            "iso3": "fuv",
            "kind": "orchestrate_chapter_brief",
            "required_tier": "frontier_orchestrator",
            "priority": 86,
            "title": "Nigerian Fulfulde (fuv) — Orchestrate Mark 1:1–15 Translation Brief",
            "instructions": (
                "Build an `execution_brief` for Mark 1:1-15 in Nigerian Fulfulde (Ajami/Latin orthography notes, noun class concord, key terms) for 21.2M speakers."
            ),
            "payload_json": json.dumps({"chunk_key": "rosetta/packs/fuv/chunks/MRK_1.json", "book": "MRK", "chapter": 1, "verses": "1-15"}),
        },
        {
            "mission_id": "msn_mui_brief_mrk_1",
            "iso3": "mui",
            "kind": "orchestrate_chapter_brief",
            "required_tier": "frontier_orchestrator",
            "priority": 84,
            "title": "Musi / Palembang Malay (mui) — Orchestrate Mark 1:1–15 Brief",
            "instructions": (
                "Using ind-indayt as sister pivot, craft an `execution_brief` distinguishing Palembang Malay (e.g. final -o vowel shifts and vocabulary) from standard Indonesian for Mark 1:1-15."
            ),
            "payload_json": json.dumps({"chunk_key": "rosetta/packs/mui/chunks/MRK_1.json", "book": "MRK", "chapter": 1, "verses": "1-15"}),
        },
        {
            "mission_id": "msn_gju_grammar_v1",
            "iso3": "gju",
            "kind": "orchestrate_grammar",
            "required_tier": "frontier_orchestrator",
            "priority": 85,
            "title": "Gujari (gju) — Synthesize Executable Grammar & Orthography Rules",
            "instructions": (
                "Review the Gujari seed pack, lexicon sample, and existing grammar dossier. Propose concrete testable grammar rules, pronoun/case tables, and dialect-guardrail patterns."
            ),
            "payload_json": json.dumps({"focus": "case_marking_ergativity_orthography"}),
        },
        {
            "mission_id": "msn_cps_grammar_v1",
            "iso3": "cps",
            "kind": "orchestrate_grammar",
            "required_tier": "frontier_orchestrator",
            "priority": 82,
            "title": "Capiznon (cps) — Synthesize Visayan Comparative Grammar Profile",
            "instructions": (
                "Draft a comparative Capiznon grammar profile noting voice/focus affixes, pronouns, and differences from Hiligaynon/Cebuano."
            ),
            "payload_json": json.dumps({"focus": "visayan_voice_focus_distinctions"}),
        },
        {
            "mission_id": "msn_khc_grammar_v1",
            "iso3": "khc",
            "kind": "orchestrate_grammar",
            "required_tier": "frontier_orchestrator",
            "priority": 80,
            "title": "Tukang Besi North (khc) — Synthesize MTOB Grammar & Onomasticon Notes",
            "instructions": (
                "Synthesize key morphosyntactic rules (ergative/absolutive case markers, applicatives, verb agreement) and biblical proper-noun conventions for Tukang Besi North."
            ),
            "payload_json": json.dumps({"focus": "mtob_grammar_onomasticon"}),
        },
        {
            "mission_id": "msn_mgh_qa_rut_1",
            "iso3": "mgh",
            "kind": "qa_audit",
            "required_tier": "frontier_orchestrator",
            "priority": 83,
            "title": "Makhuwa-Meetto (mgh) — Zero-Reference Linguistic QA Audit (Ruth 1)",
            "instructions": (
                "Inspect the Makhuwa-Meetto living grammar, onomasticon, and sample verses; check naturalness, Bantu noun-class agreement, and biblical proper-noun consistency."
            ),
            "payload_json": json.dumps({"chunk_key": "rosetta/packs/mgh/chunks/RUT_1.json"}),
        },
        {
            "mission_id": "msn_taj_qa_mrk_1",
            "iso3": "taj",
            "kind": "qa_audit",
            "required_tier": "frontier_orchestrator",
            "priority": 78,
            "title": "Eastern Tamang (taj) — Key-Term & Devanagari Orthography Audit",
            "instructions": (
                "Inspect Eastern Tamang resources and grammar notes; propose key-term consistency rules and Devanagari/tone marking checks for Mark 1."
            ),
            "payload_json": json.dumps({"chunk_key": "rosetta/packs/taj/chunks/MRK_1.json"}),
        },

        # --- Worker Fallback Missions (pre-orchestrated briefs + harvest hunting) ---
        {
            "mission_id": "msn_bjn_pred_rut_1",
            "iso3": "bjn",
            "kind": "orchestrated_predict",
            "required_tier": "worker_fallback",
            "priority": 80,
            "title": "Banjar (bjn) — Draft Ruth 1:1–15 Following Starter Orchestration Brief",
            "instructions": (
                "Translate Ruth 1:1-15 into Banjarese as an Open AI First-Draft Starter Kit (CC0 1.0) using the attached execution_brief, "
                "chunk_data (BSB + ind-indayt), and Banjar lexicon. Include verse-by-verse draft + brief notes."
            ),
            "payload_json": json.dumps({
                "chunk_key": "rosetta/packs/bjn/chunks/RUT_1.json",
                "execution_brief": {
                    "register": "Natural Banjarese narrative (avoid pure Jakarta/Standard Indonesian calques where native Banjar equivalents exist, e.g., pian/ikam pronouns, lawan/wan, bulik).",
                    "proper_nouns": "Keep Hebrew/Indonesian-familiar names consistent with ind-indayt (Elimelekh, Naomi, Mahlon, Kilyon, Orpa, Rut, Betlehem).",
                    "framing": "Open AI First-Draft Starter Kit (CC0 1.0) for local community review.",
                },
            }),
        },
        {
            "mission_id": "msn_gju_pred_jon_1",
            "iso3": "gju",
            "kind": "orchestrated_predict",
            "required_tier": "worker_fallback",
            "priority": 79,
            "title": "Gujari (gju) — Draft Jonah 1:1–15 Following Starter Orchestration Brief",
            "instructions": (
                "Translate Jonah 1:1-15 into Gujari (Latin/Perso-Arabic or Devanagari clearly noted; prefer consistent Gujari lexicon from pack) "
                "following the execution_brief and BSB + hin-hin2017 sources. Label as Open AI First-Draft Starter Kit (CC0 1.0)."
            ),
            "payload_json": json.dumps({
                "chunk_key": "rosetta/packs/gju/chunks/JON_1.json",
                "execution_brief": {
                    "register": "Clear oral-friendly Gujari narrative; verify ergative 'ne' / postpositions and natural motion verbs.",
                    "proper_nouns": "Yona / Yunus, Nineve / Nīnve, Tarshish, Yoppa / Yaffa — state chosen convention consistently.",
                    "framing": "Open AI First-Draft Starter Kit (CC0 1.0) for local community review.",
                },
            }),
        },
        {
            "mission_id": "msn_gju_harvest_1",
            "iso3": "gju",
            "kind": "harvest_hunt",
            "required_tier": "worker_fallback",
            "priority": 75,
            "title": "Gujari (gju) — Discover Open-Licensed Dictionaries, Folktales & Health PDFs",
            "instructions": (
                "Search public web archives (SIL, Webonary, Bloom Library, Wikimedia Commons, OLAC, gov/education portals) for open-licensed Gujari/Gojri texts, "
                "wordlists, or parallel corpora. Return verified URLs, license evidence, and dialect notes (Jammu/Kashmir vs Himachal vs Pakistan Gojri)."
            ),
            "payload_json": json.dumps({"target_sources": ["sil.org", "webonary.org", "bloomlibrary.org", "archive.org", "commons.wikimedia.org"]}),
        },
        {
            "mission_id": "msn_cps_harvest_1",
            "iso3": "cps",
            "kind": "harvest_hunt",
            "required_tier": "worker_fallback",
            "priority": 74,
            "title": "Capiznon (cps) — Harvest Public DepEd Mother-Tongue & Civic Texts",
            "instructions": (
                "Find open-licensed Capiznon educational materials, DepEd MTB-MLE readers, local gov notices, or dictionaries. "
                "Return verified URLs, license status, and notes separating true Capiznon from Hiligaynon."
            ),
            "payload_json": json.dumps({"target_sources": ["deped.gov.ph", "bloomlibrary.org", "sil.org", "olac.ldc.upenn.edu"]}),
        },
        {
            "mission_id": "msn_khc_harvest_1",
            "iso3": "khc",
            "kind": "harvest_hunt",
            "required_tier": "worker_fallback",
            "priority": 73,
            "title": "Tukang Besi North (khc) — Locate Open Linguistic Glosses & Grammar Examples",
            "instructions": (
                "Locate public open-access linguistic papers, OLAC records, or Indonesian Kemdikbud/regional open texts for Tukang Besi North (khc) to enrich our MTOB grammar."
            ),
            "payload_json": json.dumps({"target_sources": ["olac.ldc.upenn.edu", "langsci-press.org", "scholarspace.manoa.hawaii.edu", "kemdikbud.go.id"]}),
        },
        {
            "mission_id": "msn_fuv_harvest_1",
            "iso3": "fuv",
            "kind": "harvest_hunt",
            "required_tier": "worker_fallback",
            "priority": 72,
            "title": "Nigerian Fulfulde (fuv) — Verify Open Fulfulde Corpora & Lexicons",
            "instructions": (
                "Search for open-licensed Adamawa/Nigerian Fulfulde (fuv) health/literacy booklets, Webonary entries, Wikimedia/Wikipedia pages, and Bloom readers. "
                "Flag dialect boundaries (fuv vs ff/fub/fuh) carefully."
            ),
            "payload_json": json.dumps({"target_sources": ["webonary.org", "bloomlibrary.org", "sil.org", "ff.wikipedia.org"]}),
        },
        {
            "mission_id": "msn_mui_harvest_1",
            "iso3": "mui",
            "kind": "harvest_hunt",
            "required_tier": "worker_fallback",
            "priority": 70,
            "title": "Musi / Palembang Malay (mui) — Find Public Corpora & Dialect Contamination Checks",
            "instructions": (
                "Locate open-licensed Palembang Malay / Musi texts, Kemdikbud cultural glossaries, or open parallel data, and note contamination risks vs Standard Indonesian."
            ),
            "payload_json": json.dumps({"target_sources": ["kemdikbud.go.id", "wikimedia.org", "bloomlibrary.org", "sil.org"]}),
        },
        {
            "mission_id": "msn_btm_harvest_1",
            "iso3": "btm",
            "kind": "harvest_hunt",
            "required_tier": "worker_fallback",
            "priority": 69,
            "title": "Batak Mandailing (btm) — Harvest Open Wikipedia & Regional Cultural Texts",
            "instructions": (
                "Catalog high-signal open Batak Mandailing texts (btm.wikipedia.org, open folktales, dictionaries) and verify orthography/lexicon differences vs Batak Toba (bbc)."
            ),
            "payload_json": json.dumps({"target_sources": ["btm.wikipedia.org", "kemdikbud.go.id", "sil.org"]}),
        },
    ]

    missions = [m for m in missions if str(m.get("iso3") or "").lower() not in withheld_isos]

    if args.dry_run:
        print(
            f"[dry-run] Would upload packs for {len(open_langs) - len(withheld_isos)} languages "
            f"and seed {len(missions)} missions. Withheld {len(withheld_isos)} languages."
        )
        return

    res = post_json(args.api, token, "/api/rosetta/admin/missions/seed", {"missions": missions})
    print(f"Done! Uploaded {uploaded_count} R2 pack files and seeded missions: {res}")


if __name__ == "__main__":
    main()
