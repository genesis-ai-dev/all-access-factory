#!/usr/bin/env python3
"""
Sync real Project Rosetta artifacts (Moonshot 10 panel, Makhuwa-Meetto & Banjar seed packs,
mgh 66-book pilot QA/CAPTCHA/onomasticon/logs, and audit traces) into https://ai.frontierrnd.com
(SQLite Durable Object + R2 bucket).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOKEN_FILE = Path.home() / ".config" / "project-rosetta" / "admin.token"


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


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def upload_blob(api_base: str, token: str, key: str, path: Path) -> tuple[str, str, int]:
    data = path.read_bytes()
    sha = sha256_bytes(data)
    rel = key[len("rosetta/"):] if key.startswith("rosetta/") else key
    url = f"{api_base.rstrip('/')}/api/rosetta/blob/{rel}"
    req = urllib.request.Request(
        url,
        data=data,
        method="PUT",
        headers={
            "Authorization": f"Bearer {token}",
            "X-Content-SHA256": sha,
            "Content-Type": "application/octet-stream",
            "User-Agent": "project-rosetta-sync/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        resp.read()
    return key, sha, len(data)


def post_json(api_base: str, token: str, path: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    url = f"{api_base.rstrip('/')}{path}"
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "project-rosetta-sync/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_seed_payload(uploaded_blobs: dict[str, tuple[str, str, int]]) -> dict:
    panel = json.loads((ROOT / "panels" / "moonshot_10.json").read_text(encoding="utf-8"))
    mgh_manifest = json.loads(
        (ROOT / "data" / "languages" / "mgh" / "seed_manifest.json").read_text(encoding="utf-8")
    )
    bjn_manifest = json.loads(
        (ROOT / "data" / "languages" / "bjn" / "seed_manifest.json").read_text(encoding="utf-8")
    )
    mgh_ortho = (ROOT / "data" / "languages" / "mgh" / "orthography_profile.json").read_text(
        encoding="utf-8"
    )
    bjn_ortho = (ROOT / "data" / "languages" / "bjn" / "orthography_profile.json").read_text(
        encoding="utf-8"
    )
    mgh_grammar_md = (ROOT / "data" / "languages" / "mgh" / "grammar_dossier.md").read_text(
        encoding="utf-8"
    )
    bjn_grammar_md = (ROOT / "data" / "languages" / "bjn" / "grammar_dossier.md").read_text(
        encoding="utf-8"
    )
    mgh_ono_raw = (ROOT / "data" / "languages" / "mgh" / "onomasticon_profile.json").read_text(
        encoding="utf-8"
    )
    mgh_ono = json.loads(mgh_ono_raw)
    mgh_ono_compact = {
        "anchors_matched": mgh_ono.get("anchors_matched"),
        "primary_convention": mgh_ono.get("primary_convention"),
        "secondary_convention": mgh_ono.get("secondary_convention"),
        "system_ranking": mgh_ono.get("system_ranking"),
        "phonotactics": mgh_ono.get("phonotactics"),
    }

    mgh_qa_v2 = json.loads(
        (ROOT / "runs" / "mgh_pilot" / "qa_audit_v2_summary.json").read_text(encoding="utf-8")
    )
    mgh_proof = json.loads(
        (ROOT / "runs" / "mgh_pilot" / "qa_validation_proof.json").read_text(encoding="utf-8")
    )
    mgh_captcha = json.loads(
        (ROOT / "runs" / "mgh_pilot" / "rosetta_captcha_report.json").read_text(encoding="utf-8")
    )

    mgh_samples = [
        {
            "vref": "EXO 20:2",
            "badge": "GREEN",
            "en": "I am Yahweh your God, who brought you out of the land of Egypt, out of the house of slavery.",
            "target": "Mi kiri Nluku, Nluku inyu. Kukumihile Wiciipitu, ilapo yo mpottani.",
            "bt": "I am God your God who brought you out from the land of Egypt, from the house of bondage.",
            "note": "bt_cos = 0.754 (AI OT v2)",
        },
        {
            "vref": "JER 31:31",
            "badge": "GREEN",
            "en": "Look, the days are coming —this is Yahweh's declaration— when I will establish a new covenant with the house of Israel and the house of Judah.",
            "target": "Mahuku anoowa aneera Athithi, Vanohalha aka ulheha Malhehano o Naanano wa attu o inupa ya Israeli ni attu o inupa ya Yuda.",
            "bt": "See, the days are coming—says the Lord—when I will make a new covenant with the house of Israel and with the house of Judah.",
            "note": "bt_cos = 0.770 (AI OT v2)",
        },
        {
            "vref": "PSA 23:1",
            "badge": "GREEN",
            "en": "Yahweh is my shepherd; I will lack nothing.",
            "target": "Mwaneene Nluku phi nshunga aka, kihinawelhiya ittu iriyoothe.",
            "bt": "Stat-IBM1 BT: yahweh god is shepherd my i what nothing",
            "note": "Zero neural hallucination via statistical subword IBM1",
        },
        {
            "vref": "LEV 8:22 (v1 → v2 Repair)",
            "badge": "GREEN",
            "en": "Closed-loop monotonic repair eliminated Swahili leak 'kondoo' + cliché repetition loop.",
            "target": "v1: Nkaahelha kondoo toko toko toko... → v2: Paahi etu nkayammara ukhumiya muulupali o uhimiacha Nlhuku, ni Naharuni ni asaana ayo nkayaamwiiha miono cho unttuka.",
            "bt": "Composite QA lifted from RED (-80.73) → GREEN (-0.13)",
            "note": "Layer 6 monotonic repair receipt",
        },
        {
            "vref": "1CH 24:4 (v1 → v2 Repair)",
            "badge": "GREEN",
            "en": "Closed-loop monotonic repair resolved loop defect in dense Chronicles genealogy.",
            "target": "v1: Vano aya yaari attu oonelhiye mwene cothene caya aya ni aya aya... → v2: Ucuulu a Eleazaru yahokhuma mwene oonaka ni ucuulu a Itamaru ahohalha wo machiri cho miuru...",
            "bt": "Stat-IBM1 BT: descendants of [eleazaru] ... and descendants of [itamaru] ...",
            "note": "Composite QA lifted from RED (-57.35) → GREEN (-0.46)",
        },
    ]

    languages = []
    for lang in panel["languages"]:
        iso3 = lang["iso3"]
        if iso3 == "mgh":
            languages.append(
                {
                    "iso3": "mgh",
                    "name": lang["name"],
                    "glottocode": mgh_manifest.get("glottocode", "makh1261"),
                    "tier": lang["tier"],
                    "tier_label": lang["tier_label"],
                    "aag_required": lang["aag_required"],
                    "primary_country": lang["primary_country"],
                    "region": lang["region"],
                    "family": lang["family"],
                    "population": lang["population"],
                    "opsec_tier": lang["opsec_tier"],
                    "trade_language": lang["trade_language"],
                    "sister_pivots_json": json.dumps(lang["sister_pivots"]),
                    "stage": "aquilla_bsb_virtual_live",
                    "status": "aquilla_live",
                    "progress_pct": 100.0,
                    "verses_human_spine": 9520,
                    "verses_ai_drafted": 21432,
                    "verses_total_target": 30952,
                    "green_pct": 63.61,
                    "amber_pct": 22.31,
                    "red_pct": 14.08,
                    "heldout_chrf": mgh_proof["fwd_chrf_all"],
                    "captcha_pass_pct": mgh_captcha["ai_ot_v2_green_only"]["all_3_captchas_pass_pct"],
                    "captcha_reject_pct": mgh_captcha["anti_cheat_proof"]["captcha2_rejection_rate_pct"],
                    "elapsed_wall_hours": 6.82,
                    "elapsed_gpu_hours": 6.82,
                    "verses_per_hour": 3142,
                    "aquilla_url": "https://aquilla.app/projects/6fca31a3-eca7-477a-8726-5ad8948698e1",
                    "dmm_status": "bsb_virtual_imported_awaiting_owner",
                    "pilot_role": lang["pilot_role"],
                    "qa_summary_json": json.dumps(
                        {
                            **mgh_qa_v2,
                            "v1_vs_v2": "Monotonically improved 1,715 / 2,500 flagged verses (68.6%); resolved 1,283 RED defects; slashed repetition loops -62.2% (679→257) and Swahili/English leaks -56.6% (76→33).",
                        }
                    ),
                    "captcha_report_json": json.dumps(mgh_captcha),
                    "sample_verses_json": json.dumps(mgh_samples),
                    "onomasticon_json": json.dumps(mgh_ono_compact),
                    "started_at": "2026-12-01T13:53:10-06:00",
                    "updated_at": "2026-12-04T16:35:00-06:00",
                }
            )
        elif iso3 == "bjn":
            languages.append(
                {
                    "iso3": "bjn",
                    "name": lang["name"],
                    "glottocode": bjn_manifest.get("glottocode", "banj1239"),
                    "tier": lang["tier"],
                    "tier_label": lang["tier_label"],
                    "aag_required": lang["aag_required"],
                    "primary_country": lang["primary_country"],
                    "region": lang["region"],
                    "family": lang["family"],
                    "population": lang["population"],
                    "opsec_tier": lang["opsec_tier"],
                    "trade_language": lang["trade_language"],
                    "sister_pivots_json": json.dumps(lang["sister_pivots"]),
                    "stage": "seed_harvest_quarantine",
                    "status": "in_progress",
                    "progress_pct": 18.0,
                    "verses_human_spine": 7952,
                    "verses_ai_drafted": 0,
                    "verses_total_target": 31102,
                    "green_pct": None,
                    "amber_pct": None,
                    "red_pct": None,
                    "heldout_chrf": None,
                    "captcha_pass_pct": None,
                    "captcha_reject_pct": None,
                    "elapsed_wall_hours": 0.45,
                    "elapsed_gpu_hours": 0.0,
                    "verses_per_hour": 0,
                    "aquilla_url": None,
                    "dmm_status": "seed_clean_udhr_found",
                    "pilot_role": lang["pilot_role"],
                    "started_at": "2026-12-01T13:52:40-06:00",
                    "updated_at": "2026-12-04T00:09:05-06:00",
                }
            )
        else:
            languages.append(
                {
                    "iso3": iso3,
                    "name": lang["name"],
                    "glottocode": None,
                    "tier": lang["tier"],
                    "tier_label": lang["tier_label"],
                    "aag_required": lang["aag_required"],
                    "primary_country": lang["primary_country"],
                    "region": lang["region"],
                    "family": lang["family"],
                    "population": lang["population"],
                    "opsec_tier": lang["opsec_tier"],
                    "trade_language": lang["trade_language"],
                    "sister_pivots_json": json.dumps(lang["sister_pivots"]),
                    "stage": "queued",
                    "status": "queued",
                    "progress_pct": 2.0,
                    "verses_human_spine": 0,
                    "verses_ai_drafted": 0,
                    "verses_total_target": 31102 if lang["aag_required"] == "Full Bible" else 7957,
                    "dmm_status": "udhr_scanned" if iso3 in {"kde", "mai", "taj", "fuv"} else "seeking_owner",
                    "pilot_role": lang["pilot_role"],
                    "started_at": None,
                    "updated_at": "2026-12-04T00:09:05-06:00",
                }
            )

    velocity_points = [
        {
            "recorded_at": "2026-12-01T13:50:35-06:00",
            "iso3": None,
            "label": "Portfolio Frozen (Moonshot 10)",
            "cumulative_verses_drafted": 0,
            "cumulative_verses_green": 0,
            "languages_active": 1,
            "languages_drafted": 0,
            "verses_per_hour": 0,
            "estimated_hours_per_bible": 10.0,
            "notes": "Scored global unmet-AAG candidates; froze 10-language portfolio (47M+ speakers).",
        },
        {
            "recorded_at": "2026-12-01T13:53:10-06:00",
            "iso3": "mgh",
            "label": "Seed Packs Harvested (bjn + mgh)",
            "cumulative_verses_drafted": 0,
            "cumulative_verses_green": 0,
            "languages_active": 2,
            "languages_drafted": 0,
            "verses_per_hour": 0,
            "estimated_hours_per_bible": 9.5,
            "notes": "9,535 human mgh verses + 4,915 PMI lexicon + 7 BB audio; caught Minangkabau contamination in Banjar OPUS.",
        },
        {
            "recorded_at": "2026-12-03T16:30:00-06:00",
            "iso3": "mgh",
            "label": "Dual QLoRAs Trained (40.29 chrF++)",
            "cumulative_verses_drafted": 1028,
            "cumulative_verses_green": 600,
            "languages_active": 2,
            "languages_drafted": 0,
            "verses_per_hour": 1850,
            "estimated_hours_per_bible": 11.6,
            "notes": "63 MB Qwen3-4B forward + blind reverse adapters proved 40.29 chrF++ on 37 held-out chapters.",
        },
        {
            "recorded_at": "2026-12-03T19:46:47-06:00",
            "iso3": "mgh",
            "label": "All 37 OT Books Drafted (v1)",
            "cumulative_verses_drafted": 21432,
            "cumulative_verses_green": 11343,
            "languages_active": 2,
            "languages_drafted": 1,
            "verses_per_hour": 6550,
            "estimated_hours_per_bible": 3.3,
            "notes": "21,432 AI OT verses drafted locally on hermes-linux at $0 API cost (30,952 whole Bible v1).",
        },
        {
            "recorded_at": "2026-12-03T23:47:19-06:00",
            "iso3": "mgh",
            "label": "7-Layer QA + Monotonic Repair (v2)",
            "cumulative_verses_drafted": 21432,
            "cumulative_verses_green": 19689,
            "languages_active": 2,
            "languages_drafted": 1,
            "verses_per_hour": 3142,
            "estimated_hours_per_bible": 6.82,
            "notes": "Dual back-translation + 7-layer QA + Layer 6 repair fixed 1,283 RED verses; 63.61% whole-Bible GREEN.",
        },
        {
            "recorded_at": "2026-12-04T00:09:05-06:00",
            "iso3": "mgh",
            "label": "Rosetta Onomasticon + CAPTCHA + UDHR",
            "cumulative_verses_drafted": 21432,
            "cumulative_verses_green": 19689,
            "languages_active": 2,
            "languages_drafted": 1,
            "verses_per_hour": 3142,
            "estimated_hours_per_bible": 6.82,
            "notes": "99.75% sabotage rejection in blind CAPTCHA; 40 spelling-fission clusters mapped; 615 UN UDHR scanned.",
        },
        {
            "recorded_at": "2026-12-04T16:35:00-06:00",
            "iso3": "mgh",
            "label": "Aquilla 66-Book BSB Virtual Import",
            "cumulative_verses_drafted": 21432,
            "cumulative_verses_green": 19689,
            "languages_active": 2,
            "languages_drafted": 1,
            "verses_per_hour": 3142,
            "estimated_hours_per_bible": 6.82,
            "notes": "34,181 virtualized Berean Standard Bible source cells live in Aquilla ready for MCP push.",
        },
    ]

    corpus_resources = [
        {
            "id": "res_mgh_ebible",
            "iso3": "mgh",
            "source_layer": "scripture",
            "title": "Makhuwa-Meetto Open eBible Spine (mgh-mgh2016 + mgh-mgh)",
            "url": "https://ebible.org",
            "license": "CC BY-SA / Open",
            "record_count": 9535,
            "status": "verified",
            "sha256": mgh_manifest["files_sha256"]["seed_scripture.jsonl"],
            "r2_key": uploaded_blobs["rosetta/corpora/mgh_seed_manifest.json"][0],
            "notes": "Full 27-book NT (7,957 v) plus Genesis & Jonah (1,581 v). Used as zero-leakage train/dev/test spine.",
            "added_by_human": "Ryder Wishart",
            "added_by_agent": "rosetta-harvester",
            "created_at": "2026-12-01T13:53:10-06:00",
        },
        {
            "id": "res_mgh_swh_pivot",
            "iso3": "mgh",
            "source_layer": "sister_pivot",
            "title": "Swahili ULB Full-Bible Sister Pivot (swh-swhulb)",
            "url": "https://ebible.org",
            "license": "CC BY-SA 4.0",
            "record_count": 30966,
            "status": "verified",
            "r2_key": uploaded_blobs["rosetta/corpora/mgh_seed_manifest.json"][0],
            "notes": "Bantu morphosyntactic bridge aligned line-for-line on vref.txt alongside eng-engULB.",
            "added_by_human": "Ryder Wishart",
            "added_by_agent": "rosetta-harvester",
            "created_at": "2026-12-01T13:53:10-06:00",
        },
        {
            "id": "res_mgh_lexicon_bb",
            "iso3": "mgh",
            "source_layer": "lexicon_audio",
            "title": "Extracted PMI Bilingual Lexicon + 7 BibleBrain Audio Filesets",
            "url": "https://live.bible.is",
            "license": "Open / Research",
            "record_count": 4922,
            "status": "verified",
            "sha256": mgh_manifest["files_sha256"]["lexicon.tsv"],
            "notes": "4,915 statistical PMI lemma pairs + 7 audio filesets cataloged for Phase 3 oral verification.",
            "added_by_human": "Ryder Wishart",
            "added_by_agent": "rosetta-harvester",
            "created_at": "2026-12-01T13:53:10-06:00",
        },
        {
            "id": "res_vmw_udhr",
            "iso3": "mgh",
            "source_layer": "public_gov_doc",
            "title": "UN OHCHR Makhuwa (vmw) UDHR Civic Parallel Anchor",
            "url": "https://www.ohchr.org",
            "license": "UN Public Domain",
            "record_count": 18,
            "status": "verified",
            "notes": "Harvested across 615 UN OHCHR UDHR editions; close sister Makhuwa variety supplementing civic vocabulary.",
            "added_by_human": "Ryder Wishart",
            "added_by_agent": "rosetta-public-docs",
            "created_at": "2026-12-04T00:09:05-06:00",
        },
        {
            "id": "res_bjn_door43",
            "iso3": "bjn",
            "source_layer": "scripture",
            "title": "Door43 Banjar Trial New Testament (bahtraku/PB-Banjar-Edisi-Percobaan)",
            "url": "https://git.door43.org/bahtraku/PB-Banjar-Edisi-Percobaan",
            "license": "CC BY-SA 4.0",
            "record_count": 7952,
            "status": "verified",
            "sha256": bjn_manifest["files_sha256"]["seed_scripture.jsonl"],
            "r2_key": uploaded_blobs["rosetta/corpora/bjn_seed_manifest.json"][0],
            "notes": "Clean Banjar NT seed paired with ind-indayt Indonesian Full-Bible sister pivot (30,966 verses).",
            "added_by_human": "Ryder Wishart",
            "added_by_agent": "rosetta-harvester",
            "created_at": "2026-12-01T13:53:05-06:00",
        },
        {
            "id": "res_bjn_opus_nllb",
            "iso3": "bjn",
            "source_layer": "opus_parallel",
            "title": "OPUS-NLLB Banjar-English Slice (766,894 raw pairs)",
            "url": "https://opus.nlpl.eu",
            "license": "OPUS / CC0",
            "record_count": 25000,
            "status": "quarantined",
            "notes": "QUARANTINED: Live harvest revealed Minangkabau text masquerading as Banjar inside OPUS-NLLB! Blocked from blind training until FastNat dialect filter purges mislabeled pairs.",
            "added_by_human": "Ryder Wishart",
            "added_by_agent": "rosetta-harvester",
            "created_at": "2026-12-01T13:53:05-06:00",
        },
        {
            "id": "res_global_udhr_scan",
            "iso3": "kde",
            "source_layer": "public_gov_doc",
            "title": "UN OHCHR 615-Edition UDHR Scan (Direct hits: kde, mai ×2, taj, fuv ×2, bjn)",
            "url": "https://www.ohchr.org",
            "license": "UN Public Domain",
            "record_count": 615,
            "status": "cataloged",
            "notes": "Automated rosetta_public_docs.py scan matched UN human-rights parallel editions across 519 ISO-639-3 codes.",
            "added_by_human": "Ryder Wishart",
            "added_by_agent": "rosetta-public-docs",
            "created_at": "2026-12-04T00:09:05-06:00",
        },
    ]

    grammars = [
        {
            "id": "mgh_grammar_v1",
            "iso3": "mgh",
            "version": 1,
            "title": "Makhuwa-Meetto (mgh) Living Grammar, Orthography & Onomasticon",
            "summary": "Empirical orthography, Bantu noun-class prefixes (n-, u-, a-), 100% open-vowel phonotactics, Swahili/Bantu + Lusophone proper-noun system, and 40 cross-book spelling-fission clusters.",
            "markdown_body": mgh_grammar_md
            + "\n\n## 5. Biblical Proper-Noun Convention Classifier (`rosetta_onomasticon.py`)\n"
            + f"- **Primary System:** `{mgh_ono['primary_convention']}` (`0.8082` similarity across 28/30 diagnostic anchors)\n"
            + f"- **Secondary System:** `{mgh_ono['secondary_convention']}` (`0.5082`, e.g. `nowee`, `farawoo`)\n"
            + "- **Final Open-Vowel Phonotactic Rate:** `100.0%`\n"
            + "- **Top Fission Clusters Flagged for Canonicalization:** `Nluku`/`Nlhuku` (11,199 occurrences), `Mwaneene`/`Mwanene`, `Isirayeli`/`Israeli`, `Uyerusalemu`/`Ujerusalemu`.\n",
            "orthography_json": mgh_ortho,
            "onomasticon_json": json.dumps(mgh_ono_compact),
            "rules_pass_rate": 74.6,
            "r2_key": uploaded_blobs["rosetta/grammars/mgh_v1.md"][0],
            "sha256": uploaded_blobs["rosetta/grammars/mgh_v1.md"][1],
            "authored_by_human": "Ryder Wishart",
            "authored_by_agent": "antigravity-neon",
            "created_at": "2026-12-04T00:09:05-06:00",
        },
        {
            "id": "bjn_grammar_v1",
            "iso3": "bjn",
            "version": 1,
            "title": "Banjar (bjn) Seed Orthography & Dialect Hygiene Dossier",
            "summary": "Empirical alphabet (5.493 mean word length), Indonesian pivot alignment, and Minangkabau contamination guardrails.",
            "markdown_body": bjn_grammar_md,
            "orthography_json": bjn_ortho,
            "rules_pass_rate": None,
            "r2_key": uploaded_blobs["rosetta/grammars/bjn_v1.md"][0],
            "sha256": uploaded_blobs["rosetta/grammars/bjn_v1.md"][1],
            "authored_by_human": "Ryder Wishart",
            "authored_by_agent": "rosetta-harvester",
            "created_at": "2026-12-01T13:53:05-06:00",
        },
    ]

    field_notes = [
        {
            "id": "note_bjn_contamination",
            "iso3": "bjn",
            "resource_id": "res_bjn_opus_nllb",
            "note_type": "contamination",
            "title": "OPUS-NLLB Banjar slice contaminated with Minangkabau",
            "body": "Inspection of the first live Banjar OPUS harvest caught Minangkabau sentences mislabeled as Banjar (`bjn`). Quarantined prior to LoRA training; FastNat topic-free filtering required before ingestion.",
            "authored_by_human": "Ryder Wishart",
            "authored_by_agent": "antigravity-neon",
            "created_at": "2026-12-01T13:53:20-06:00",
        },
        {
            "id": "note_mgh_stat_bt",
            "iso3": "mgh",
            "note_type": "observation",
            "title": "Pure Statistical IBM1 BT prevents Neural BT NT-prior hallucinations",
            "body": "Even with verse references stripped, the blind neural reverse QLoRA occasionally snapped rare OT poetry (PSA 23:1) to memorized NT verses. Statistical Subword-IBM1 BT beat Neural BT by +0.253 AUROC on clause omissions (0.846 vs 0.593) and caught pronoun drift (uwonya winyu).",
            "authored_by_human": "Ryder Wishart",
            "authored_by_agent": "hermes-qwen3-4b",
            "created_at": "2026-12-03T23:47:19-06:00",
        },
        {
            "id": "note_mgh_onomasticon",
            "iso3": "mgh",
            "grammar_id": "mgh_grammar_v1",
            "note_type": "grammar",
            "title": "40 proper-noun spelling fission clusters caught across 66 books",
            "body": "rosetta_onomasticon.py identified Swahili/Bantu + Lusophone donor phonology and flagged Nluku/Nlhuku, Isirayeli/Israeli, and Sennacheribi/Sennaceribee drift between human OT/NT sources and AI drafts.",
            "authored_by_human": "Ryder Wishart",
            "authored_by_agent": "antigravity-neon",
            "created_at": "2026-12-04T00:09:05-06:00",
        },
        {
            "id": "note_mgh_aquilla_bsb",
            "iso3": "mgh",
            "note_type": "dmm",
            "title": "34,181 pure-virtual BSB source cells live in Aquilla",
            "body": "Created Aquilla project 6fca31a3-eca7-477a-8726-5ad8948698e1 using Berean Standard Bible via helloao.org virtual-source importer and authorized MCP agent-connect.",
            "authored_by_human": "Ryder Wishart",
            "authored_by_agent": "antigravity-neon",
            "created_at": "2026-12-04T16:35:00-06:00",
        },
    ]

    agents = [
        {
            "agent_id": "antigravity-neon",
            "agent_name": "Antigravity (Gemini 4 Neon)",
            "agent_harness": "antigravity",
            "model_id": "gemini-4-neon",
            "human_name": "Ryder Wishart",
            "human_role": "Principal Investigator",
            "team": "Frontier R&D",
            "status": "active",
            "current_task": "Operating Project Rosetta Observatory & Aquilla MCP bridge",
            "current_iso3": "mgh",
            "last_seen_at": "2026-12-04T16:35:00-06:00",
            "created_at": "2026-12-01T13:50:35-06:00",
        },
        {
            "agent_id": "hermes-qwen3-4b",
            "agent_name": "hermes-linux (Dual 63 MB Qwen3-4B QLoRA)",
            "agent_harness": "llama-server (2x RTX 4090)",
            "model_id": "Qwen3-4B-QLoRA",
            "human_name": "Ryder Wishart",
            "human_role": "Principal Investigator",
            "team": "Frontier R&D",
            "status": "idle",
            "current_task": "Completed 30,952-verse mgh v2 whole-Bible + blind BT + repair",
            "current_iso3": "mgh",
            "last_seen_at": "2026-12-03T23:47:19-06:00",
            "created_at": "2026-12-03T16:00:00-06:00",
        },
        {
            "agent_id": "rosetta-harvester",
            "agent_name": "World Rosetta 12-Source Harvester",
            "agent_harness": "python-cli",
            "model_id": "deterministic+FastNat",
            "human_name": "Ryder Wishart",
            "human_role": "Principal Investigator",
            "team": "Frontier R&D",
            "status": "idle",
            "current_task": "Seed packs built for mgh and bjn; UN OHCHR 615 UDHR scanned",
            "current_iso3": "bjn",
            "last_seen_at": "2026-12-04T00:09:05-06:00",
            "created_at": "2026-12-01T13:52:00-06:00",
        },
    ]

    traces = [
        {
            "trace_id": "trc_20261201_portfolio_init",
            "iso3": None,
            "stage": "phase0_selection",
            "action": "score_aag_candidates",
            "status": "ok",
            "triggered_by_human": "Ryder Wishart",
            "human_role": "Principal Investigator",
            "agent_id": "antigravity-neon",
            "agent_name": "Antigravity (Gemini 4 Neon)",
            "agent_harness": "antigravity",
            "model_id": "gemini-4-neon",
            "verses_delta": 0,
            "summary": "Cross-joined Joshua Project, Glottolog, eBible, Door43 & OPUS; froze 10-language Moonshot portfolio (~47M+ speakers).",
            "payload": {"panel_id": panel["panel_id"], "languages": [l["iso3"] for l in panel["languages"]]},
            "created_at": "2026-12-01T13:50:35-06:00",
        },
        {
            "trace_id": "trc_20261201_bjn_harvest",
            "iso3": "bjn",
            "stage": "harvest",
            "action": "harvest_language",
            "status": "warn",
            "triggered_by_human": "Ryder Wishart",
            "human_role": "Principal Investigator",
            "agent_id": "rosetta-harvester",
            "agent_name": "World Rosetta 12-Source Harvester",
            "agent_harness": "python-cli",
            "model_id": "deterministic+FastNat",
            "verses_delta": 0,
            "summary": "Harvested 7,952 Door43 Banjar verses + 5,000 PMI lexicon; quarantined Minangkabau contamination inside OPUS-NLLB.",
            "payload": bjn_manifest,
            "created_at": "2026-12-01T13:53:05-06:00",
        },
        {
            "trace_id": "trc_20261201_mgh_harvest",
            "iso3": "mgh",
            "stage": "harvest",
            "action": "harvest_language",
            "status": "ok",
            "triggered_by_human": "Ryder Wishart",
            "human_role": "Principal Investigator",
            "agent_id": "rosetta-harvester",
            "agent_name": "World Rosetta 12-Source Harvester",
            "agent_harness": "python-cli",
            "model_id": "deterministic+FastNat",
            "verses_delta": 0,
            "summary": "Built mgh seed pack: 9,535 open human verses, 4,915 PMI lexicon entries, 7 BibleBrain audio filesets, swh-swhulb Full-Bible pivot.",
            "payload": mgh_manifest,
            "created_at": "2026-12-01T13:53:10-06:00",
        },
        {
            "trace_id": "trc_20261203_mgh_draft_v1",
            "iso3": "mgh",
            "stage": "draft",
            "action": "pilot_translate_and_bt",
            "status": "ok",
            "triggered_by_human": "Ryder Wishart",
            "human_role": "Principal Investigator",
            "agent_id": "hermes-qwen3-4b",
            "agent_name": "hermes-linux (Dual 63 MB Qwen3-4B QLoRA)",
            "agent_harness": "llama-server (2x RTX 4090)",
            "model_id": "Qwen3-4B-QLoRA",
            "verses_delta": 21432,
            "cost_usd": 0.0,
            "summary": "Drafted all 21,432 missing OT verses (37 books) at $0 API cost; held-out test reached 40.29 chrF++ across 37 unseen chapters.",
            "payload": mgh_proof,
            "created_at": "2026-12-03T19:46:47-06:00",
        },
        {
            "trace_id": "trc_20261203_mgh_qa_repair_v2",
            "iso3": "mgh",
            "stage": "qa_repair",
            "action": "autonomous_repair_and_export",
            "status": "ok",
            "triggered_by_human": "Ryder Wishart",
            "human_role": "Principal Investigator",
            "agent_id": "hermes-qwen3-4b",
            "agent_name": "hermes-linux (Dual 63 MB Qwen3-4B QLoRA)",
            "agent_harness": "llama-server (2x RTX 4090)",
            "model_id": "Qwen3-4B-QLoRA",
            "verses_delta": 0,
            "cost_usd": 0.0,
            "summary": "7-layer QA + monotonic repair improved 1,715/2,500 flagged verses, fixed 1,283 RED defects (-62.2% loops, -56.6% leaks), lifting whole-Bible GREEN to 63.61%.",
            "payload": mgh_qa_v2,
            "created_at": "2026-12-03T23:47:19-06:00",
        },
        {
            "trace_id": "trc_20261204_mgh_rosetta_captcha",
            "iso3": "mgh",
            "stage": "captcha",
            "action": "rosetta_onomasticon+captcha+udhr",
            "status": "ok",
            "triggered_by_human": "Ryder Wishart",
            "human_role": "Principal Investigator",
            "agent_id": "antigravity-neon",
            "agent_name": "Antigravity (Gemini 4 Neon)",
            "agent_harness": "antigravity",
            "model_id": "gemini-4-neon",
            "verses_delta": 0,
            "summary": "Adversarial CAPTCHA rejected 99.75% of 50% omissions; classified mgh as swahili_bantu + lusophone_latin; scanned 615 UN UDHR editions.",
            "payload": mgh_captcha,
            "created_at": "2026-12-04T00:09:05-06:00",
        },
        {
            "trace_id": "trc_20261204_mgh_aquilla_bsb",
            "iso3": "mgh",
            "stage": "aquilla_sync",
            "action": "aquilla_virtual_bsb_import",
            "status": "ok",
            "triggered_by_human": "Ryder Wishart",
            "human_role": "Principal Investigator",
            "agent_id": "antigravity-neon",
            "agent_name": "Antigravity (Gemini 4 Neon)",
            "agent_harness": "antigravity",
            "model_id": "gemini-4-neon",
            "verses_delta": 0,
            "summary": "Imported 66 books (34,181 pure-virtualized BSB source cells) into Aquilla project 6fca31a3-eca7-477a-8726-5ad8948698e1 via helloao.org.",
            "payload": {"aquilla_project_id": "6fca31a3-eca7-477a-8726-5ad8948698e1", "virtual_cells": 34181},
            "created_at": "2026-12-04T16:35:00-06:00",
        },
    ]

    return {
        "meta": {
            "project": "Project Rosetta",
            "north_star": "Autonomous 66-book Bible translation & verifiable community ownership across unmet 2033 ETEN All-Access Goal languages.",
            "start_date": "2026-12-01T13:50:35-06:00",
            "target_year": "2033",
        },
        "languages": languages,
        "velocity_points": velocity_points,
        "corpus_resources": corpus_resources,
        "grammars": grammars,
        "field_notes": field_notes,
        "agents": agents,
        "traces": traces,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Project Rosetta artifacts to ai.frontierrnd.com")
    parser.add_argument("--api-base", default="https://ai.frontierrnd.com")
    parser.add_argument("--token", default=None)
    args = parser.parse_args()

    token = load_token(args.token)

    blobs_to_upload = [
        ("rosetta/grammars/mgh_v1.md", ROOT / "data" / "languages" / "mgh" / "grammar_dossier.md"),
        ("rosetta/grammars/bjn_v1.md", ROOT / "data" / "languages" / "bjn" / "grammar_dossier.md"),
        ("rosetta/corpora/mgh_seed_manifest.json", ROOT / "data" / "languages" / "mgh" / "seed_manifest.json"),
        ("rosetta/corpora/bjn_seed_manifest.json", ROOT / "data" / "languages" / "bjn" / "seed_manifest.json"),
        ("rosetta/corpora/mgh_onomasticon.json", ROOT / "data" / "languages" / "mgh" / "onomasticon_profile.json"),
        ("rosetta/qa/mgh_qa_v2_summary.json", ROOT / "runs" / "mgh_pilot" / "qa_audit_v2_summary.json"),
        ("rosetta/qa/mgh_validation_proof.json", ROOT / "runs" / "mgh_pilot" / "qa_validation_proof.json"),
        ("rosetta/qa/mgh_captcha_report.json", ROOT / "runs" / "mgh_pilot" / "rosetta_captcha_report.json"),
        ("rosetta/corpora/mgh_dmm_dbs_kit.md", ROOT / "runs" / "mgh_pilot" / "dmm_dbs_kit_mgh.md"),
        ("rosetta/logs/mgh_repair_export.log", ROOT / "runs" / "mgh_pilot" / "repair_export.log"),
    ]

    uploaded: dict[str, tuple[str, str, int]] = {}
    for key, path in blobs_to_upload:
        res = upload_blob(args.api_base, token, key, path)
        uploaded[key] = res
        print(f"  [R2] {key} ({res[2]} bytes, sha256={res[1][:12]}...)")

    seed_payload = build_seed_payload(uploaded)
    resp = post_json(args.api_base, token, "/api/rosetta/seed", seed_payload)
    print(json.dumps(resp, indent=2))


if __name__ == "__main__":
    main()
