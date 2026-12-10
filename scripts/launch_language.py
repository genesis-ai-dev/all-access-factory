#!/usr/bin/env python3
"""
One-command Project Rosetta language launcher & hub syncer.

Resolves any ISO-639-3 language (Moonshot 10, 2,174 unmet-AAG candidates, or custom),
runs Phase 1-3 local pipeline steps (harvest -> zero-leakage split -> UN UDHR -> onomasticon),
writes real-time job progress to --job-file, and streams live updates/grammars/resources/traces
to https://ai.frontierrnd.com/mcp.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
CATALOGS = ROOT / "data" / "catalogs"
PANEL_PATH = ROOT / "panels" / "moonshot_10.json"
TOKEN_FILES = [
    Path.home() / ".config" / "project-rosetta" / "token",
    Path.home() / ".config" / "project-rosetta" / "ryder.token",
    Path.home() / ".config" / "project-rosetta" / "admin.token",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_team_token() -> str | None:
    env_tok = os.environ.get("ROSETTA_TOKEN", "").strip() or os.environ.get("ROSETTA_ADMIN_TOKEN", "").strip()
    if env_tok:
        return env_tok
    for p in TOKEN_FILES:
        if p.exists():
            val = p.read_text(encoding="utf-8").strip()
            if val:
                return val
    return None


def resolve_language_metadata(iso: str, args: argparse.Namespace) -> dict[str, Any]:
    iso = iso.strip().lower()
    cfg: dict[str, Any] = {}

    if PANEL_PATH.exists():
        panel = json.loads(PANEL_PATH.read_text(encoding="utf-8"))
        found = next((x for x in panel.get("languages", []) if x.get("iso3") == iso), None)
        if found:
            cfg = dict(found)

    if not cfg:
        scored_path = CATALOGS / "aag_scored_candidates.json"
        if scored_path.exists():
            scored = json.loads(scored_path.read_text(encoding="utf-8"))
            for key in ("top_tier1", "top_tier2", "top_tier3"):
                for item in scored.get(key, []):
                    if str(item.get("iso3", "")).lower() == iso:
                        tier_str = str(item.get("tier") or "")
                        tier_num = 1 if "Tier 1" in tier_str else (2 if "Tier 2" in tier_str else 3)
                        macro = item.get("macroarea") or "Global"
                        fam = item.get("family_id") or "Unknown"
                        pivots = ["eng-engULB"]
                        if macro == "Africa" or fam == "atla1278":
                            pivots.insert(0, "swh-swhulb")
                        elif macro == "Papunesia" or fam == "aust1307":
                            pivots.insert(0, "ind-indayt")
                        elif fam == "indo1319":
                            pivots.insert(0, "hin-hin2017")
                        cfg = {
                            "iso3": iso,
                            "name": item.get("name") or iso.upper(),
                            "glottocode": item.get("glottocode"),
                            "tier": tier_num,
                            "tier_label": tier_str or f"Tier {tier_num}",
                            "aag_required": item.get("aag_required") or "Full Bible",
                            "primary_country": item.get("primary_country") or "Unknown",
                            "region": macro,
                            "family": fam,
                            "population": int(item.get("total_pop") or 0),
                            "opsec_tier": item.get("opsec_tier") or "OPEN",
                            "sister_pivots": pivots,
                            "pilot_role": f"AAG Score {item.get('score')} ({tier_str})",
                        }
                        break
                if cfg:
                    break

    if not cfg:
        gl_row: dict[str, str] = {}
        gl_path = CATALOGS / "glottolog_languages.csv"
        if gl_path.exists():
            with gl_path.open(encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    if (r.get("ISO639P3code") or "").strip().lower() == iso:
                        gl_row = dict(r)
                        break
        jp_row: dict[str, str] = {}
        jp_path = CATALOGS / "jp_all_languages.csv"
        if jp_path.exists():
            with jp_path.open(encoding="utf-8", errors="replace", newline="") as f:
                lines = f.readlines()
            hidx = next((i for i, ln in enumerate(lines) if ln.startswith("ROL3,")), 0)
            for r in csv.DictReader(lines[hidx:]):
                if (r.get("ROL3") or "").strip().lower() == iso:
                    jp_row = dict(r)
                    break
        if gl_row or jp_row:
            macro = gl_row.get("Macroarea") or "Global"
            fam = gl_row.get("Family_ID") or "Unknown"
            pivots = ["eng-engULB"]
            if macro == "Africa" or fam == "atla1278":
                pivots.insert(0, "swh-swhulb")
            elif macro == "Papunesia" or fam == "aust1307":
                pivots.insert(0, "ind-indayt")
            cfg = {
                "iso3": iso,
                "name": gl_row.get("Name") or jp_row.get("Language") or iso.upper(),
                "glottocode": gl_row.get("Glottocode") or None,
                "tier": args.tier or 2,
                "tier_label": f"Tier {args.tier or 2}",
                "aag_required": "Full Bible",
                "primary_country": args.country or (gl_row.get("Countries", "").split(";")[0] or "Unknown"),
                "region": macro,
                "family": fam,
                "population": 0,
                "opsec_tier": "OPEN",
                "sister_pivots": pivots,
                "pilot_role": "On-demand launch from global Glottolog/JP catalog",
            }

    if not cfg:
        cfg = {
            "iso3": iso,
            "name": args.name or iso.upper(),
            "tier": args.tier or 2,
            "tier_label": f"Tier {args.tier or 2}",
            "aag_required": "Full Bible",
            "primary_country": args.country or "Unknown",
            "region": "Global",
            "family": "Unknown",
            "population": 0,
            "opsec_tier": "OPEN",
            "sister_pivots": ["eng-engULB"],
            "pilot_role": "Custom ISO launch",
        }

    if args.name:
        cfg["name"] = args.name
    if args.country:
        cfg["primary_country"] = args.country
    if args.tier:
        cfg["tier"] = args.tier
        cfg["tier_label"] = f"Tier {args.tier}"
    return cfg


def mcp_call(api_base: str, token: str, tool: str, arguments: dict[str, Any], agent_id: str) -> dict[str, Any]:
    url = f"{api_base.rstrip('/')}/mcp"
    payload = {
        "jsonrpc": "2.0",
        "id": int(time.time() * 1000) % 10_000_000,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": f"Bearer {token}",
            "X-Rosetta-Agent": agent_id,
            "X-Rosetta-Harness": "rosetta-launcher",
            "User-Agent": "project-rosetta-launcher/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


class JobTracker:
    def __init__(self, job_file: Path | None, meta: dict[str, Any]) -> None:
        self.job_file = job_file
        self.state: dict[str, Any] = {
            "iso3": meta["iso3"],
            "name": meta["name"],
            "tier": meta.get("tier"),
            "pid": os.getpid(),
            "status": "running",
            "stage": "init",
            "progress_pct": 5,
            "started_at": utc_now(),
            "updated_at": utc_now(),
            "steps": [],
            "counts": {},
            "hub_synced": False,
            "error": None,
        }
        if self.job_file and self.job_file.exists():
            try:
                prev = json.loads(self.job_file.read_text(encoding="utf-8"))
                prev.update({
                    "pid": os.getpid(),
                    "status": "running",
                    "stage": "init",
                    "updated_at": utc_now(),
                    "error": None,
                })
                self.state = prev
            except Exception:
                pass
        self.flush()

    def update(self, **kwargs: Any) -> None:
        self.state.update(kwargs)
        self.state["updated_at"] = utc_now()
        self.flush()

    def record_step(self, name: str, status: str, detail: str = "") -> None:
        steps = [s for s in self.state.get("steps", []) if s.get("name") != name]
        steps.append({"name": name, "status": status, "detail": detail, "at": utc_now()})
        self.state["steps"] = steps
        self.state["updated_at"] = utc_now()
        self.flush()

    def flush(self) -> None:
        if not self.job_file:
            return
        self.job_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.job_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        tmp.replace(self.job_file)


def run_step(cmd: list[str], cwd: Path) -> tuple[int, str]:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), text=True)
    return proc.returncode, ""


STAGE_RANKS: dict[str, int] = {
    "queued": 0,
    "harvesting": 1,
    "needs_corpus": 2,
    "seed_pack_ready": 3,
    "training": 4,
    "drafting": 5,
    "qa_verified": 6,
    "aquilla_live": 7,
}


def fetch_existing_hub_language(api_base: str, iso: str) -> dict[str, Any] | None:
    url = f"{api_base.rstrip('/')}/api/rosetta/languages"
    req = urllib.request.Request(
        url,
        method="GET",
        headers={"User-Agent": "project-rosetta-launcher/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for row in data.get("languages", []):
            if str(row.get("iso3", "")).lower() == iso.lower():
                return row
    except Exception:
        return None
    return None


def infer_local_pilot_stage(iso: str) -> tuple[str | None, float | None, dict[str, Any]]:
    run_dir = ROOT / "runs" / f"{iso}_pilot"
    if not run_dir.exists():
        return None, None, {}
    qa_summary_path = run_dir / "qa_audit_v2_summary.json"
    bt_path = run_dir / "whole_bible_v2_bt.jsonl"
    dmm_path = run_dir / f"dmm_dbs_kit_{iso}.md"
    info: dict[str, Any] = {}
    if qa_summary_path.exists():
        try:
            qa = json.loads(qa_summary_path.read_text(encoding="utf-8"))
            info["qa_total_verses"] = qa.get("total_verses")
        except Exception:
            pass
        if dmm_path.exists():
            return "qa_verified", 85.0, info
        return "qa_verified", 80.0, info
    if bt_path.exists() and bt_path.stat().st_size > 0:
        return "drafting", 70.0, info
    return None, None, info


def has_usable_seed_corpus(counts: dict[str, Any]) -> bool:
    return (
        int(counts.get("scripture_verses") or 0) > 0
        or int(counts.get("total_parallel_pairs") or 0) > 0
        or int(counts.get("total_monolingual_lines") or 0) >= 20
    )


def sync_to_hub(
    iso: str,
    meta: dict[str, Any],
    api_base: str,
    token: str,
    agent_id: str,
    stage: str,
    status: str,
    progress_pct: float,
    elapsed_hours: float,
) -> tuple[dict[str, Any], str, float]:
    lang_dir = ROOT / "data" / "languages" / iso
    manifest_path = lang_dir / "seed_manifest.json"
    grammar_path = lang_dir / "grammar_dossier.md"
    ortho_path = lang_dir / "orthography_profile.json"
    ono_path = lang_dir / "onomasticon_profile.json"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    counts = manifest.get("counts", {})

    effective_stage = stage
    effective_status = status
    effective_progress = progress_pct

    if stage == "seed_pack_ready" and not has_usable_seed_corpus(counts):
        effective_stage = "needs_corpus"
        effective_progress = 12.0

    local_stage, local_progress, _ = infer_local_pilot_stage(iso)
    if local_stage and STAGE_RANKS.get(local_stage, 0) > STAGE_RANKS.get(effective_stage, 0):
        effective_stage = local_stage
        effective_progress = max(effective_progress, local_progress or 0.0)

    existing = fetch_existing_hub_language(api_base, iso)
    if existing:
        ex_stage = str(existing.get("stage") or "queued")
        ex_status = str(existing.get("status") or "")
        ex_progress = float(existing.get("progress_pct") or 0.0)
        ex_ai_verses = int(existing.get("verses_ai_drafted") or 0)
        ex_aquilla = existing.get("aquilla_url")

        if ex_aquilla and STAGE_RANKS.get(ex_stage, 0) < STAGE_RANKS["aquilla_live"]:
            ex_stage = "aquilla_live"
            ex_status = "aquilla_live" if ex_status in ("", "in_progress", "drafted") else ex_status
            ex_progress = max(ex_progress, 90.0)
        elif ex_ai_verses > 0 and STAGE_RANKS.get(ex_stage, 0) < STAGE_RANKS["qa_verified"]:
            ex_stage = "qa_verified" if existing.get("green_pct") is not None else "drafting"
            ex_progress = max(ex_progress, 80.0 if ex_stage == "qa_verified" else 70.0)

        if STAGE_RANKS.get(ex_stage, 0) > STAGE_RANKS.get(effective_stage, 0):
            effective_stage = ex_stage
            effective_progress = max(effective_progress, ex_progress)
            if ex_status and ex_status not in ("queued", ""):
                effective_status = ex_status

    existing_wall = float((existing or {}).get("elapsed_wall_hours") or 0.0)
    try:
        from rosetta_hub_client import record_stage_duration
        ledger_wall, _ = record_stage_duration(iso, "harvest", elapsed_hours * 3600.0)
    except Exception:
        ledger_wall = round(elapsed_hours, 2)
    effective_wall = max(existing_wall, ledger_wall)

    upsert_args: dict[str, Any] = {
        "iso3": iso,
        "name": meta["name"],
        "glottocode": manifest.get("glottocode") or meta.get("glottocode"),
        "tier": int(meta.get("tier") or 2),
        "tier_label": meta.get("tier_label") or f"Tier {meta.get('tier', 2)}",
        "aag_required": meta.get("aag_required") or "Full Bible",
        "primary_country": meta.get("primary_country") or "Unknown",
        "region": meta.get("region") or "Global",
        "family": meta.get("family") or "Unknown",
        "population": int(meta.get("population") or 0),
        "opsec_tier": meta.get("opsec_tier") or "OPEN",
        "trade_language": meta.get("trade_language"),
        "sister_pivots_json": json.dumps(meta.get("sister_pivots") or ["eng-engULB"]),
        "pilot_role": meta.get("pilot_role"),
        "stage": effective_stage,
        "status": effective_status,
        "progress_pct": effective_progress,
        "verses_human_spine": max(
            int(counts.get("scripture_verses") or 0),
            int((existing or {}).get("verses_human_spine") or 0),
        ),
        "elapsed_wall_hours": effective_wall,
        "started_at": (existing or {}).get("started_at") or utc_now(),
        "summary": f"{meta['name']} ({iso}) updated via rosetta-launcher: stage={effective_stage}, scripture={counts.get('scripture_verses', 0)}v, parallel={counts.get('total_parallel_pairs', 0)}",
    }
    upsert_args = {k: v for k, v in upsert_args.items() if v is not None}
    mcp_call(api_base, token, "rosetta_upsert_language", upsert_args, agent_id)

    if counts.get("scripture_verses", 0) > 0:
        mcp_call(
            api_base,
            token,
            "rosetta_publish_resource",
            {
                "id": f"res_{iso}_scripture",
                "iso3": iso,
                "source_layer": "scripture",
                "title": f"{meta['name']} ({iso}) Open Scripture Seed",
                "license": "CC BY-SA / Open",
                "record_count": int(counts["scripture_verses"]),
                "status": "verified",
                "notes": f"Harvested by launch_language.py; total parallel pairs={counts.get('total_parallel_pairs', 0)}, PMI lexicon={counts.get('pmi_lexicon_entries', 0)}",
            },
            agent_id,
        )

    if counts.get("opus_pairs", 0) > 0:
        mcp_call(
            api_base,
            token,
            "rosetta_publish_resource",
            {
                "id": f"res_{iso}_opus",
                "iso3": iso,
                "source_layer": "opus_parallel",
                "title": f"{meta['name']} ({iso}) OPUS Parallel Slice",
                "license": "OPUS / Open",
                "record_count": int(counts["opus_pairs"]),
                "status": "cataloged",
                "notes": "Pending FastNat dialect-contamination verification prior to QLoRA training.",
            },
            agent_id,
        )

    if grammar_path.exists():
        ortho_obj = json.loads(ortho_path.read_text(encoding="utf-8")) if ortho_path.exists() else None
        ono_obj = json.loads(ono_path.read_text(encoding="utf-8")) if ono_path.exists() else None
        gram_args: dict[str, Any] = {
            "iso3": iso,
            "title": f"{meta['name']} ({iso}) Seed Grammar & Orthography Dossier",
            "summary": f"Empirical orthography + {counts.get('pmi_lexicon_entries', 0)} PMI lexicon entries + {counts.get('bible_brain_audio_filesets', 0)} BibleBrain audio filesets.",
            "markdown_body": grammar_path.read_text(encoding="utf-8"),
        }
        if ortho_obj:
            gram_args["orthography"] = ortho_obj
        if ono_obj:
            gram_args["onomasticon"] = {
                k: ono_obj[k]
                for k in ("anchors_matched", "primary_convention", "secondary_convention", "system_ranking", "phonotactics")
                if k in ono_obj
            }
        mcp_call(api_base, token, "rosetta_publish_grammar", gram_args, agent_id)

    mcp_call(
        api_base,
        token,
        "rosetta_log_trace",
        {
            "iso3": iso,
            "stage": effective_stage,
            "action": "launch_language_pipeline",
            "status": "ok",
            "summary": f"Launcher completed {effective_stage} for {meta['name']} ({iso}): {counts.get('total_parallel_pairs', 0)} parallel pairs, {counts.get('total_monolingual_lines', 0)} mono lines, {counts.get('pmi_lexicon_entries', 0)} lexicon entries.",
            "duration_ms": int(elapsed_hours * 3600 * 1000),
            "payload": {"counts": counts, "meta": meta},
        },
        agent_id,
    )
    try:
        from sync_corpus_to_r2 import sync_language as sync_corpus_language
        sync_corpus_language(
            iso,
            api_base=api_base,
            token=token,
            register_resources=True,
            agent_id=agent_id,
        )
    except Exception as r2_err:
        print(f"[WARN] Non-fatal R2 corpus sync error for {iso}: {r2_err}", file=sys.stderr)
    return counts, effective_stage, effective_progress


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch a Project Rosetta language pipeline and sync to ai.frontierrnd.com")
    ap.add_argument("--iso", required=True, help="ISO 639-3 code (e.g. kde, mai, taj, fuv)")
    ap.add_argument("--mode", choices=["harvest_and_prove", "creative_harvest", "sync_only", "dry_run"], default="harvest_and_prove")
    ap.add_argument("--creative", action="store_true", help="Also run creative_harvest.py with media download")
    ap.add_argument("--max-opus-pairs", type=int, default=25000)
    ap.add_argument("--max-wiki-articles", type=int, default=300)
    ap.add_argument("--job-file", type=Path, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--country", default=None)
    ap.add_argument("--tier", type=int, default=None)
    ap.add_argument("--agent", default="rosetta-launcher")
    ap.add_argument("--api-base", default="https://ai.frontierrnd.com")
    ap.add_argument("--no-sync", action="store_true")
    args = ap.parse_args()

    iso = args.iso.strip().lower()
    meta = resolve_language_metadata(iso, args)
    token = None if args.no_sync else load_team_token()

    if args.mode == "dry_run":
        print(json.dumps({
            "ok": True,
            "mode": "dry_run",
            "iso3": iso,
            "resolved_metadata": meta,
            "token_available": bool(token),
            "scripts_present": {
                "harvest_language.py": (SCRIPTS / "harvest_language.py").exists(),
                "creative_harvest.py": (SCRIPTS / "creative_harvest.py").exists(),
                "build_benchmark_split.py": (SCRIPTS / "build_benchmark_split.py").exists(),
                "rosetta_public_docs.py": (SCRIPTS / "rosetta_public_docs.py").exists(),
                "rosetta_onomasticon.py": (SCRIPTS / "rosetta_onomasticon.py").exists(),
            },
        }, indent=2))
        return

    t0 = time.monotonic()
    tracker = JobTracker(args.job_file, meta)

    try:
        if token and not args.no_sync:
            try:
                mcp_call(
                    args.api_base,
                    token,
                    "rosetta_register_agent",
                    {
                        "agent_id": args.agent,
                        "agent_name": "Project Rosetta Launcher (Script)",
                        "agent_harness": "antigravity-plugin",
                        "model_id": "python-deterministic",
                        "status": "active",
                        "current_iso3": iso,
                        "current_task": f"Launching {meta['name']} ({iso}) deterministic script ({args.mode})",
                    },
                    args.agent,
                )
                if args.mode != "sync_only":
                    mcp_call(
                        args.api_base,
                        token,
                        "rosetta_upsert_language",
                        {
                            "iso3": iso,
                            "name": meta["name"],
                            "glottocode": meta.get("glottocode"),
                            "tier": int(meta.get("tier") or 2),
                            "tier_label": meta.get("tier_label") or f"Tier {meta.get('tier', 2)}",
                            "aag_required": meta.get("aag_required") or "Full Bible",
                            "primary_country": meta.get("primary_country") or "Unknown",
                            "region": meta.get("region") or "Global",
                            "family": meta.get("family") or "Unknown",
                            "population": int(meta.get("population") or 0),
                            "opsec_tier": meta.get("opsec_tier") or "OPEN",
                            "sister_pivots_json": json.dumps(meta.get("sister_pivots") or ["eng-engULB"]),
                            "pilot_role": meta.get("pilot_role"),
                            "stage": "harvesting",
                            "status": "in_progress",
                            "progress_pct": 10.0,
                            "started_at": utc_now(),
                            "summary": f"Fired off {meta['name']} ({iso}) via Rosetta Launcher",
                        },
                        args.agent,
                    )
            except Exception as sync_err:
                print(f"[WARN] Initial hub ping failed (continuing local run): {sync_err}", file=sys.stderr)

        if args.mode == "creative_harvest":
            tracker.update(stage="creative_harvest", progress_pct=40)
            rc_ch, _ = run_step(
                [sys.executable, str(SCRIPTS / "creative_harvest.py"), "--iso", iso, "--download-media"],
                ROOT,
            )
            tracker.record_step("creative_harvest", "ok" if rc_ch == 0 else "warn", f"rc={rc_ch}")

        if args.mode == "harvest_and_prove":
            tracker.update(stage="harvest", progress_pct=20)
            rc, _ = run_step(
                [
                    sys.executable,
                    str(SCRIPTS / "harvest_language.py"),
                    "--iso",
                    iso,
                    "--max-opus-pairs",
                    str(args.max_opus_pairs),
                    "--max-wiki-articles",
                    str(args.max_wiki_articles),
                ],
                ROOT,
            )
            if rc != 0:
                raise RuntimeError(f"harvest_language.py exited with code {rc}")
            tracker.record_step("harvest", "ok", "Seed pack built")

            lang_dir = ROOT / "data" / "languages" / iso
            scripture_file = lang_dir / "seed_scripture.jsonl"
            parallel_file = lang_dir / "seed_parallel.jsonl"
            par_count = sum(1 for _ in parallel_file.open(encoding="utf-8")) if parallel_file.exists() else 0

            if args.creative or par_count < 200:
                tracker.update(stage="creative_harvest", progress_pct=38)
                ch_flags = ["--download-media"] if args.creative else ["--discover-only"]
                rc_ch, _ = run_step(
                    [sys.executable, str(SCRIPTS / "creative_harvest.py"), "--iso", iso, *ch_flags],
                    ROOT,
                )
                tracker.record_step("creative_harvest", "ok" if rc_ch == 0 else "warn", f"rc={rc_ch}")

            if scripture_file.exists() and scripture_file.stat().st_size > 0 or (
                parallel_file.exists() and parallel_file.stat().st_size > 0
            ):
                tracker.update(stage="split", progress_pct=50)
                rc_split, _ = run_step(
                    [sys.executable, str(SCRIPTS / "build_benchmark_split.py"), "--iso", iso],
                    ROOT,
                )
                tracker.record_step("split", "ok" if rc_split == 0 else "warn", f"rc={rc_split}")
            else:
                tracker.record_step("split", "skipped", "No parallel/scripture seed records yet")

            tracker.update(stage="public_docs", progress_pct=65)
            rc_udhr, _ = run_step(
                [sys.executable, str(SCRIPTS / "rosetta_public_docs.py"), "--harvest-udhr", iso],
                ROOT,
            )
            tracker.record_step("public_docs", "ok" if rc_udhr == 0 else "warn", f"rc={rc_udhr}")

            if scripture_file.exists() and sum(1 for _ in scripture_file.open(encoding="utf-8")) >= 50:
                tracker.update(stage="onomasticon", progress_pct=80)
                rc_ono, _ = run_step(
                    [sys.executable, str(SCRIPTS / "rosetta_onomasticon.py"), "--iso", iso],
                    ROOT,
                )
                tracker.record_step("onomasticon", "ok" if rc_ono == 0 else "warn", f"rc={rc_ono}")
            else:
                tracker.record_step("onomasticon", "skipped", "< 50 scripture verses")

        elapsed_h = (time.monotonic() - t0) / 3600.0
        lang_dir = ROOT / "data" / "languages" / iso
        manifest_path = lang_dir / "seed_manifest.json"
        local_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        counts: dict[str, Any] = local_manifest.get("counts", {})
        usable_corpus = has_usable_seed_corpus(counts)
        final_stage = "seed_pack_ready" if usable_corpus else "needs_corpus"

        if not usable_corpus:
            tracker.record_step(
                "corpus_check",
                "warn",
                "No scripture or parallel pairs found in automated sources",
            )

        if token and not args.no_sync:
            tracker.update(stage="hub_sync", progress_pct=92)
            counts, synced_stage, _ = sync_to_hub(
                iso=iso,
                meta=meta,
                api_base=args.api_base,
                token=token,
                agent_id=args.agent,
                stage=final_stage,
                status="in_progress",
                progress_pct=35.0 if usable_corpus else 12.0,
                elapsed_hours=elapsed_h,
            )
            final_stage = synced_stage
            idle_task = (
                f"Needs corpus discovery for {meta['name']} ({iso}); 0 scripture/parallel pairs in automated sources"
                if final_stage == "needs_corpus"
                else f"Stage {final_stage} synced for {meta['name']} ({iso})"
            )
            mcp_call(
                args.api_base,
                token,
                "rosetta_register_agent",
                {
                    "agent_id": args.agent,
                    "agent_name": "Project Rosetta Launcher (Script)",
                    "agent_harness": "antigravity-plugin",
                    "model_id": "python-deterministic",
                    "status": "idle",
                    "current_iso3": iso,
                    "current_task": idle_task,
                },
                args.agent,
            )
            tracker.record_step("hub_sync", "ok", "Synced to ai.frontierrnd.com")
            tracker.update(hub_synced=True)

        tracker.update(
            status="completed",
            stage=final_stage,
            progress_pct=100,
            counts=counts,
        )
        print(f"\n=== Launch complete for {iso} ({meta['name']}) ===", flush=True)
    except Exception as exc:
        tracker.record_step(tracker.state.get("stage", "error"), "error", str(exc))
        tracker.update(status="failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
