#!/usr/bin/env python3
"""
Unified Bidirectional Project Rosetta <-> Aquilla Live Sync Daemon.

Runs identically on Hermes Linux (2x4090) OR a local Mac:
  - Uses Cloudflare R2 (`https://ai.frontierrnd.com/api/rosetta/blob/...`) as
    the canonical source of truth for drafts, human revisions, sync cursors,
    and the org-124883 Aquilla project registry.
  - Merges local files (`runs/<iso>_pilot/`, `data/languages/<iso>/`) with R2:
      * Newer/fuller local drafts are uploaded to R2 automatically.
      * Newer/fuller R2 drafts are cached locally so a Mac can sync languages
        drafted on Hermes Linux (and vice versa).
  - Runs BOTH directions safely on each tick:
      1. Aquilla -> Rosetta (`aquilla_pull_feedback.py`): 1-request incremental
         `server_seq` activity poll; captures human-validated & human-edited
         translations with full Rosetta Guardrails (#2 zero leakage, #3 non-cloning,
         #4 OPSEC pseudonyms/vaults, #5 attributed hub traces); mirrors to R2
         and bumps `seed_pack_hash` when new training-safe human revisions arrive.
      2. Rosetta -> Aquilla (`aquilla_mcp_push.py`): fast hash-delta push using
         virtual BSB imports (`virtual: true`), `externalAiDraft` badges, and
         strict human-edit / human-validation protection.

Examples:
  # One-shot bidirectional sync across all Project Rosetta languages
  python3 scripts/aquilla_rosetta_sync.py --once

  # Run continuously every 5 minutes (on Hermes Linux or Mac)
  python3 scripts/aquilla_rosetta_sync.py --daemon --interval 300

  # Single language bidirectional sync
  python3 scripts/aquilla_rosetta_sync.py --once --iso mgh

  # Stage CreateProject for any Rosetta Hub languages missing from org 124883
  python3 scripts/aquilla_rosetta_sync.py --once --ensure-projects
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from aquilla_mcp_push import (
    ensure_all_projects,
    ensure_project,
    finish_all_projects,
    push_translations,
)
from aquilla_pull_feedback import (
    AquillaExternalRestClient,
    load_aquilla_token,
    pull_project_feedback,
)
from rosetta_r2_sync import (
    list_hub_languages,
    load_merged_registry,
    save_registry_with_r2,
    sync_draft_with_r2,
    utc_now,
)


def discover_target_isos(
    *,
    only_isos: list[str] | None,
    reg: dict[str, Any],
    hub_by_iso: dict[str, dict[str, Any]],
) -> list[str]:
    if only_isos:
        return sorted({x.strip().lower() for x in only_isos if x.strip()})
    isos: set[str] = set()
    for iso in (reg.get("projects") or {}).keys():
        isos.add(iso.strip().lower())
    for iso in hub_by_iso.keys():
        isos.add(iso.strip().lower())
    runs_dir = ROOT / "runs"
    if runs_dir.exists():
        for d in runs_dir.glob("*_pilot"):
            if d.is_dir():
                iso = d.name[: -len("_pilot")].strip().lower()
                if len(iso) == 3:
                    isos.add(iso)
    return sorted(isos)


def run_sync_cycle(
    *,
    only_isos: list[str] | None = None,
    org_id: int = 124883,
    do_draft_r2: bool = True,
    do_pull: bool = True,
    do_push: bool = True,
    ensure_projects: bool = False,
    finish_pending: bool = False,
    full_scan_pull: bool = False,
    batch_size: int = 1000,
    workers: int = 2,
    r2_enabled: bool = True,
    log_hub_trace: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    hub_by_iso: dict[str, dict[str, Any]] = {}
    try:
        for row in list_hub_languages():
            iso = str(row.get("iso3") or "").strip().lower()
            if iso:
                hub_by_iso[iso] = row
    except Exception as exc:
        print(f"[sync-warn] Could not fetch ai.frontierrnd.com languages: {exc}", flush=True)

    if finish_pending:
        finish_all_projects()

    rest_client: AquillaExternalRestClient | None = None
    token_can_create_projects = False
    if do_pull or do_push or ensure_projects:
        try:
            rest_client = AquillaExternalRestClient(load_aquilla_token())
            me = rest_client.get_json("me")
            token_can_create_projects = bool(me.get("canCreateProjects"))
        except (Exception, SystemExit) as exc:
            if do_pull:
                print(f"[sync-warn] Aquilla pull disabled (no token): {exc}", flush=True)
                do_pull = False

    # When the org token has the OWNER-granted `canCreateProjects` capability,
    # automatically create missing Aquilla projects for every Rosetta language on
    # every tick (zero human clicks, present and future languages).
    if ensure_projects or (token_can_create_projects and do_push):
        if only_isos:
            for iso in only_isos:
                ensure_project(iso, org_id=org_id, r2_enabled=r2_enabled)
        else:
            ensure_all_projects(org_id=org_id, r2_enabled=r2_enabled)

    reg = load_merged_registry(r2_enabled=r2_enabled)
    # Seed registry from hub aquilla_url if any language is already live on the dashboard
    reg_dirty = False
    for iso, hrow in hub_by_iso.items():
        aurl = str(hrow.get("aquilla_url") or "").strip()
        if "/projects/" in aurl and iso not in (reg.get("projects") or {}):
            pid = aurl.rstrip("/").split("/projects/")[-1].split("/")[0].split("?")[0]
            if pid:
                reg.setdefault("projects", {})[iso] = {
                    "project_id": pid,
                    "name": f"{hrow.get('name') or iso} ({iso}) — Project Rosetta",
                }
                reg_dirty = True
    if reg_dirty:
        save_registry_with_r2(reg, r2_enabled=r2_enabled)

    target_isos = discover_target_isos(only_isos=only_isos, reg=reg, hub_by_iso=hub_by_iso)

    results: dict[str, Any] = {
        "started_at": utc_now(),
        "r2_enabled": r2_enabled,
        "languages": {},
    }

    for iso in target_isos:
        hlang = hub_by_iso.get(iso)
        pinfo = (reg.get("projects") or {}).get(iso)
        pid = str(pinfo.get("project_id")) if isinstance(pinfo, dict) and pinfo.get("project_id") else None
        lang_res: dict[str, Any] = {"project_id": pid}
        print(f"\n=== [{iso}] R2 <-> Aquilla Sync (project={pid or 'unregistered'}) ===", flush=True)

        # 1. Reconcile local drafts <-> R2 (source of truth)
        if do_draft_r2:
            try:
                resolved = sync_draft_with_r2(iso, hub_lang=hlang, r2_enabled=r2_enabled)
                lang_res["draft"] = {
                    "source": resolved.source,
                    "verses": len(resolved.verses),
                    "sha256": resolved.sha256[:16],
                    "r2_key": resolved.r2_key,
                }
                print(
                    f"  [draft] source={resolved.source} | verses={len(resolved.verses):,} | sha={resolved.sha256[:12]}",
                    flush=True,
                )
            except FileNotFoundError:
                lang_res["draft"] = {"source": "none", "verses": 0}
                print("  [draft] No local or R2 draft found yet.", flush=True)
            except Exception as exc:
                lang_res["draft_error"] = str(exc)
                print(f"  [draft-error] {exc}", flush=True)

        # 2. Aquilla -> Rosetta (pull human validations & edits FIRST so push never races them)
        if do_pull and pid and rest_client is not None:
            try:
                pull_res = pull_project_feedback(
                    iso,
                    pid,
                    client=rest_client,
                    hub_lang=hlang,
                    full_scan=full_scan_pull,
                    r2_enabled=r2_enabled,
                    log_hub_trace=log_hub_trace,
                )
                lang_res["pull"] = pull_res
                print(
                    f"  [pull] mode={pull_res['mode']} | new={pull_res['new_or_updated']} "
                    f"| total_human={pull_res['total_human_revisions']} | validated={pull_res['total_validated']} "
                    f"| seq={pull_res['last_server_seq']}",
                    flush=True,
                )
            except (Exception, SystemExit) as exc:
                lang_res["pull_error"] = str(exc)
                print(f"  [pull-error] {exc}", flush=True)

        # 3. Rosetta -> Aquilla (push delta AI/spine verses; human edits & validations strictly protected)
        if do_push and pid and (lang_res.get("draft", {}).get("verses", 0) > 0 or not do_draft_r2):
            try:
                push_stats = push_translations(
                    pid,
                    iso,
                    batch_size=batch_size,
                    overwrite_ai_only=True,
                    workers=workers,
                    r2_enabled=r2_enabled,
                )
                lang_res["push"] = push_stats
            except FileNotFoundError:
                pass
            except (Exception, SystemExit) as exc:
                lang_res["push_error"] = str(exc)
                print(f"  [push-error] {exc}", flush=True)

        results["languages"][iso] = lang_res

    results["elapsed_s"] = round(time.time() - t0, 2)
    results["finished_at"] = utc_now()
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Bidirectional R2 <-> Aquilla live sync daemon for Project Rosetta")
    ap.add_argument("--once", action="store_true", help="Run a single bidirectional sync cycle and exit")
    ap.add_argument("--daemon", action="store_true", help="Run continuously every --interval seconds")
    ap.add_argument("--interval", type=int, default=300, help="Seconds between daemon cycles (default: 300)")
    ap.add_argument("--iso", nargs="*", default=None, help="Optional list of ISO-639-3 codes to sync")
    ap.add_argument("--org-id", type=int, default=124883)
    ap.add_argument("--ensure-projects", action="store_true", help="Stage CreateProject for unregistered Hub languages")
    ap.add_argument("--finish-pending", action="store_true", help="Confirm approved pending CreateProject changesets")
    ap.add_argument("--full-scan-pull", action="store_true", help="Force full scan on Aquilla -> Rosetta pull")
    ap.add_argument("--no-pull", action="store_true", help="Skip Aquilla -> Rosetta pull")
    ap.add_argument("--no-push", action="store_true", help="Skip Rosetta -> Aquilla push")
    ap.add_argument("--no-r2", action="store_true", help="Disable R2 sync (local files only)")
    ap.add_argument("--no-hub-trace", action="store_true", help="Skip logging rosetta_log_trace to ai.frontierrnd.com")
    ap.add_argument("--batch-size", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    if not args.once and not args.daemon:
        args.once = True

    while True:
        summary = run_sync_cycle(
            only_isos=args.iso,
            org_id=args.org_id,
            do_pull=not args.no_pull,
            do_push=not args.no_push,
            ensure_projects=args.ensure_projects,
            finish_pending=args.finish_pending,
            full_scan_pull=args.full_scan_pull,
            batch_size=args.batch_size,
            workers=args.workers,
            r2_enabled=not args.no_r2,
            log_hub_trace=not args.no_hub_trace,
        )
        print(
            f"\n[sync-cycle-complete] languages={len(summary['languages'])} elapsed={summary['elapsed_s']}s",
            flush=True,
        )
        if not args.daemon:
            break
        # Only run full-scan / ensure-projects on first tick if daemonized
        args.full_scan_pull = False
        args.ensure_projects = False
        args.finish_pending = False
        time.sleep(max(15, args.interval))


if __name__ == "__main__":
    main()
