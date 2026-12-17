#!/usr/bin/env python3
"""
Aquilla -> Project Rosetta Bidirectional Human Feedback Puller.

Incrementally pulls human-validated and human-edited translations from Aquilla
projects in the Project Rosetta org (124883) back into Project Rosetta's local
data AND Cloudflare R2 (source of truth):

  1. Uses Aquilla's External REST API `GET .../activity?kinds=target.cell.commit,cell.validate,cell.unvalidate`
     with a `server_seq` keyset cursor (1 fast request per project when idle!).
  2. Fetches current state of touched files/cells (or runs a one-time full scan
     on first connect) and classifies:
       - `human_validated`: `validated == True` or `endorsementCount > 0`
       - `human_edited`: non-empty target with `aiDrafted != True` that differs
         from the known AI starter draft (preventing false positives on pre-badge
         AI pushes).
  3. Enforces ALL Project Rosetta Guardrails:
       - Guardrail #1 (Transparent AI Framing): never mislabels unedited AI drafts
         as human translations.
       - Guardrail #2 (Zero Benchmark Leakage): strictly flags any vref present
         in `splits/test.jsonl`, `splits/dev.jsonl`, honeypots, or Golden-Path
         vaults as `eval_holdout=True, training_eligible=False` and excludes it
         from `aquilla_human_train.jsonl`.
       - Guardrail #3 (Non-Cloning): checks `Char4GramNonCloningGuard` against
         `reference_only/cloning_guard_sentences.txt`.
       - Guardrail #4 (Strict OPSEC): relies on Aquilla's default `pii: false`
         pseudonyms (`u_xxxxxxxx`), never storing real translator identities or
         GPS; routes `SENSITIVE`/`RESTRICTED` languages to `rosetta/reference/`.
       - Guardrail #5 (Mandatory Attribution): logs an attributed `rosetta_log_trace`
         via the personal/team `rst_...` token whenever new human work lands.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_hub_client import log_trace
from rosetta_playbook import compute_seed_pack_hash
from rosetta_prompt_engine import Char4GramNonCloningGuard, norm_nfc
from rosetta_r2_sync import (
    load_human_revisions_with_r2,
    load_merged_registry,
    load_sync_state,
    save_human_revisions_with_r2,
    save_sync_state,
    sync_draft_with_r2,
    utc_now,
    verse_text_hash,
)

SYNC_EXTERNAL_BASE = "https://api.aquilla.app/sync/api/v1/external"
CRED_DIR = Path.home() / ".config" / "project-rosetta"
ORG_TOKEN_FILE = CRED_DIR / "aquilla_org_token.json"
TOKEN_FILE = CRED_DIR / "aquilla_token.json"
UA = "ProjectRosetta-FeedbackPuller/1.0"
MACHINE_AUTHORS = frozenset({"importer", "system", "agent", "rosetta", "bot"})
ACTIVITY_KINDS = "target.cell.commit,cell.validate,cell.unvalidate"


def load_aquilla_token() -> str:
    for path in (ORG_TOKEN_FILE, TOKEN_FILE):
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            tok = data.get("access_token")
            if tok:
                return str(tok)
    raise SystemExit(
        f"Missing Aquilla bearer token in {ORG_TOKEN_FILE} or {TOKEN_FILE}. "
        "Run `python3 scripts/aquilla_mcp_push.py --org-auth-start` first."
    )


class AquillaExternalRestClient:
    """Thin REST client for Aquilla's External Read API (pii=false safe)."""

    def __init__(self, token: str, *, base_url: str = SYNC_EXTERNAL_BASE):
        self.token = token
        self.base_url = base_url.rstrip("/")

    def get_json(self, path: str, params: dict[str, Any] | None = None, *, retries: int = 5) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        if params:
            qs = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None and v != ""})
            if qs:
                url = f"{url}?{qs}"
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json",
            "User-Agent": UA,
        }
        last_exc: Exception | None = None
        for attempt in range(retries):
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode("utf-8", "replace")[:400]
                if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    if exc.code == 429:
                        rem = 900 - (int(time.time()) % 900)
                        wait_s = float(max(15.0, min(rem + 5, 905)))
                    else:
                        wait_s = min(30.0, (2**attempt) * 1.5)
                    retry_after = exc.headers.get("Retry-After")
                    if retry_after:
                        try:
                            wait_s = max(wait_s, float(retry_after))
                        except ValueError:
                            pass
                    time.sleep(wait_s)
                    last_exc = exc
                    continue
                raise RuntimeError(f"Aquilla REST GET {path} HTTP {exc.code}: {err_txt}") from exc
            except (urllib.error.URLError, OSError) as exc:
                if attempt < retries - 1:
                    time.sleep(min(20.0, (2**attempt) * 1.5))
                    last_exc = exc
                    continue
                raise
        raise last_exc or RuntimeError(f"Aquilla REST GET failed: {path}")

    def get_project(self, project_id: str) -> dict[str, Any]:
        return self.get_json(f"projects/{urllib.parse.quote(project_id, safe='')}")

    def list_files(self, project_id: str) -> list[dict[str, Any]]:
        files: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            page = self.get_json(
                f"projects/{urllib.parse.quote(project_id, safe='')}/files",
                {"limit": 200, "cursor": cursor},
            )
            batch = page.get("data") or []
            files.extend(batch)
            cursor = page.get("nextCursor")
            if not cursor or not batch:
                break
        return files

    def read_file_cells(self, project_id: str, file_id: str, lane_id: str) -> list[dict[str, Any]]:
        cells: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            page = self.get_json(
                f"projects/{urllib.parse.quote(project_id, safe='')}/files/{urllib.parse.quote(file_id, safe='')}/cells",
                {"lane": lane_id, "limit": 500, "cursor": cursor},
            )
            batch = page.get("data") or []
            cells.extend(batch)
            cursor = page.get("nextCursor")
            if not cursor or not batch:
                break
        return cells

    def list_activity_since(
        self,
        project_id: str,
        *,
        since_seq: int,
        kinds: str = ACTIVITY_KINDS,
        max_pages: int = 50,
    ) -> tuple[list[dict[str, Any]], int]:
        """
        Walk project activity newest-first until `serverSeq <= since_seq`.
        Returns (new_items_ascending, highest_server_seq_seen).
        """
        collected: list[dict[str, Any]] = []
        max_seq = since_seq
        cursor: str | None = None
        for _ in range(max_pages):
            page = self.get_json(
                f"projects/{urllib.parse.quote(project_id, safe='')}/activity",
                {"kinds": kinds, "limit": 100, "cursor": cursor},
            )
            batch = page.get("data") or []
            hit_floor = False
            for item in batch:
                seq = int(item.get("serverSeq") or 0)
                if seq > max_seq:
                    max_seq = seq
                if seq <= since_seq:
                    hit_floor = True
                    break
                collected.append(item)
            if hit_floor:
                break
            cursor = page.get("nextCursor")
            if not cursor:
                break
        collected.reverse()
        return (collected, max_seq)


def load_eval_holdout_vrefs(iso: str, *, data_root: Path | None = None, runs_root: Path | None = None) -> set[str]:
    """
    Guardrail #2 (Zero Benchmark Leakage): collect every canonical vref present in
    held-out splits (`splits/test.jsonl`, `splits/dev.jsonl`), honeypots, or sealed
    Golden-Path vaults so pulled Aquilla verses on those refs NEVER enter training.
    """
    iso_l = iso.strip().lower()
    lang_dir = (data_root or (ROOT / "data" / "languages")) / iso_l
    run_dir = (runs_root or (ROOT / "runs")) / f"{iso_l}_pilot"

    holdout_paths: list[Path] = [
        lang_dir / "splits" / "test.jsonl",
        lang_dir / "splits" / "dev.jsonl",
        lang_dir / "test.jsonl",
    ]
    for base in (lang_dir, run_dir):
        if base.exists():
            for pat in ("*golden_path*.jsonl", "*honeypot*.jsonl", "*captcha*vault*.jsonl"):
                holdout_paths.extend(base.glob(pat))

    vrefs: set[str] = set()
    for p in holdout_paths:
        if not p.exists() or not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            vr = str(rec.get("vref") or "").strip().upper()
            if vr:
                vrefs.add(vr)
    return vrefs


def load_cloning_guard(iso: str, *, data_root: Path | None = None) -> Char4GramNonCloningGuard | None:
    """Guardrail #3: load Char-4gram non-cloning guard if reference_only sentences exist."""
    iso_l = iso.strip().lower()
    guard_path = (data_root or (ROOT / "data" / "languages")) / iso_l / "reference_only" / "cloning_guard_sentences.txt"
    if not guard_path.exists():
        return None
    lines = [ln.strip() for ln in guard_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if not lines:
        return None
    return Char4GramNonCloningGuard(lines)


def classify_aquilla_target_cell(
    target_cell: dict[str, Any],
    *,
    known_ai_text: str | None = None,
    pushed_hash: str | None = None,
) -> str | None:
    """
    Classify an Aquilla target cell into:
      - "human_validated": human validated (`validated=True` or `endorsementCount > 0`)
      - "human_edited": non-empty human-authored edit (`aiDrafted != True`, not matching
        an untouched AI starter draft)
      - None: untouched AI draft or empty cell (do not pull as human revision)
    """
    val = norm_nfc(str(target_cell.get("value") or "")).strip()
    if not val:
        return None

    validated = bool(target_cell.get("validated")) or int(target_cell.get("endorsementCount") or 0) > 0
    if validated:
        return "human_validated"

    if bool(target_cell.get("aiDrafted")):
        return None

    editor = str(target_cell.get("lastEditor") or "").strip().lower()
    if editor in MACHINE_AUTHORS:
        return None

    # Pre-PR-#2394 safeguard: AI drafts pushed before `externalAiDraft` shipped landed
    # with `aiDrafted=False`. If the live text is byte-for-byte identical to our known
    # AI draft text (or matches our recorded pushed AI hash), treat it as untouched AI.
    if known_ai_text is not None and norm_nfc(known_ai_text).strip() == val:
        return None
    if pushed_hash is not None and verse_text_hash(val, True) == pushed_hash:
        return None

    return "human_edited"


def extract_human_records_from_file_cells(
    *,
    iso: str,
    project_id: str,
    file_id: str,
    lane_id: str,
    cells: list[dict[str, Any]],
    known_ai_verses: dict[str, tuple[str, bool]],
    pushed_hashes: dict[str, str],
    holdout_vrefs: set[str],
    cloning_guard: Char4GramNonCloningGuard | None,
    server_seq: int,
    only_cell_ids: set[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """
    Inspect a file's source+target cells and return:
      (extracted_by_vref, cleared_vrefs_no_longer_human)
    """
    sources_by_id: dict[str, dict[str, Any]] = {}
    targets_by_id: dict[str, dict[str, Any]] = {}
    for c in cells:
        cid = str(c.get("cellId") or c.get("id") or "")
        if not cid:
            continue
        if c.get("side") == "source":
            sources_by_id[cid] = c
        elif c.get("side") == "target":
            targets_by_id[cid] = c

    extracted: dict[str, dict[str, Any]] = {}
    cleared: set[str] = set()
    now_iso = utc_now()

    for cid, src in sources_by_id.items():
        if only_cell_ids is not None and cid not in only_cell_ids:
            continue
        vref = str(src.get("canonicalRef") or "").strip().upper()
        if not vref or src.get("type") != "verse":
            continue

        tgt = targets_by_id.get(cid)
        if tgt is None:
            cleared.add(vref)
            continue

        known_entry = known_ai_verses.get(vref)
        known_ai_text = known_entry[0] if (known_entry and known_entry[1]) else None
        classification = classify_aquilla_target_cell(
            tgt,
            known_ai_text=known_ai_text,
            pushed_hash=pushed_hashes.get(vref),
        )
        if classification is None:
            cleared.add(vref)
            continue

        val = norm_nfc(str(tgt.get("value") or "")).strip()
        src_en = norm_nfc(str(src.get("value") or "")).strip()
        eval_holdout = vref in holdout_vrefs

        cloning_flagged = False
        max_cloning_j = 0.0
        if cloning_guard is not None:
            flagged, score = cloning_guard.check(val)
            cloning_flagged = bool(flagged)
            max_cloning_j = round(float(score), 4)

        # OPSEC Guardrail #4: only keep Aquilla's opaque pseudonym (e.g. `u_a1b2c3d4`),
        # never real names or emails.
        raw_editor = str(tgt.get("lastEditor") or "").strip()
        editor_pseudonym = raw_editor if raw_editor.startswith("u_") else None

        extracted[vref] = {
            "vref": vref,
            "iso3": iso.strip().lower(),
            "source_en": src_en,
            "target": val,
            iso.strip().lower(): val,
            "provenance": f"aquilla:{classification}",
            "classification": classification,
            "validated": bool(tgt.get("validated")),
            "endorsement_count": int(tgt.get("endorsementCount") or 0),
            "ai_drafted": bool(tgt.get("aiDrafted")),
            "editor_pseudonym": editor_pseudonym,
            "aquilla_project_id": project_id,
            "aquilla_file_id": file_id,
            "aquilla_cell_id": cid,
            "aquilla_lane_id": lane_id,
            "server_seq": server_seq,
            "eval_holdout": eval_holdout,
            "cloning_flagged": cloning_flagged,
            "cloning_jaccard": max_cloning_j,
            "training_eligible": (not eval_holdout) and (not cloning_flagged),
            "pulled_at": now_iso,
        }

    return (extracted, cleared)


def pull_project_feedback(
    iso: str,
    project_id: str,
    *,
    client: AquillaExternalRestClient | None = None,
    hub_lang: dict[str, Any] | None = None,
    full_scan: bool = False,
    r2_enabled: bool = True,
    log_hub_trace: bool = True,
    data_root: Path | None = None,
    runs_root: Path | None = None,
) -> dict[str, Any]:
    """
    Pull human edits and validations from an Aquilla project back into Rosetta
    (local + R2 source of truth). Returns a structured summary dict.
    """
    iso_l = iso.strip().lower()
    rest = client or AquillaExternalRestClient(load_aquilla_token())
    state = load_sync_state(iso_l, hub_lang=hub_lang, runs_root=runs_root, r2_enabled=r2_enabled)
    state["project_id"] = project_id
    prev_seq = int(state.get("last_server_seq") or 0)
    need_full = full_scan or not bool(state.get("full_scan_completed"))

    proj = rest.get_project(project_id)
    lanes = proj.get("lanes") or []
    target_lane = next((l for l in lanes if (l.get("language") or "").lower() == iso_l), None) or next(
        (l for l in lanes if l.get("role") != "source"), lanes[0] if lanes else None
    )
    if not target_lane:
        raise RuntimeError(f"No target lane found on Aquilla project {project_id}")
    lane_id = str(target_lane["id"])

    # Always check activity head so our server_seq cursor advances cleanly.
    new_events, max_seq = rest.list_activity_since(project_id, since_seq=prev_seq)

    touched_by_file: dict[str, set[str]] = {}
    for ev in new_events:
        fid = ev.get("fileId")
        cid = ev.get("cellId")
        if fid and cid:
            touched_by_file.setdefault(str(fid), set()).add(str(cid))

    if not need_full and not touched_by_file:
        state["last_server_seq"] = max_seq
        state["last_pull_at"] = utc_now()
        save_sync_state(iso_l, state, hub_lang=hub_lang, runs_root=runs_root, r2_enabled=r2_enabled)
        return {
            "iso3": iso_l,
            "project_id": project_id,
            "mode": "incremental_noop",
            "new_events": 0,
            "new_or_updated": 0,
            "total_human_revisions": int(state.get("human_revision_count") or 0),
            "total_validated": int(state.get("human_validated_count") or 0),
            "last_server_seq": max_seq,
        }

    # Load known AI drafts (R2-first + local) to guard against misclassifying untouched pre-badge AI drafts.
    known_ai_verses: dict[str, tuple[str, bool]] = {}
    try:
        resolved = sync_draft_with_r2(
            iso_l,
            hub_lang=hub_lang,
            runs_root=runs_root,
            upload_newer_local=False,
            r2_enabled=r2_enabled,
        )
        known_ai_verses = resolved.verses
    except FileNotFoundError:
        pass

    holdout_vrefs = load_eval_holdout_vrefs(iso_l, data_root=data_root, runs_root=runs_root)
    cloning_guard = load_cloning_guard(iso_l, data_root=data_root)
    existing_revs = load_human_revisions_with_r2(
        iso_l, hub_lang=hub_lang, data_root=data_root, r2_enabled=r2_enabled
    )
    pushed_hashes = state.get("pushed_verse_hashes") or {}

    before_hash = compute_seed_pack_hash(iso_l).get("seed_pack_hash") if data_root is None else None

    if need_full:
        files_to_scan = [(str(f.get("fileId") or f.get("id")), None) for f in rest.list_files(project_id)]
    else:
        files_to_scan = [(fid, cids) for fid, cids in touched_by_file.items()]

    added_or_updated = 0
    removed = 0
    holdout_blocked = 0
    cloning_blocked = 0

    for fid, only_cids in files_to_scan:
        if not fid:
            continue
        if need_full:
            time.sleep(0.25)
        cells = rest.read_file_cells(project_id, fid, lane_id)
        extracted, cleared = extract_human_records_from_file_cells(
            iso=iso_l,
            project_id=project_id,
            file_id=fid,
            lane_id=lane_id,
            cells=cells,
            known_ai_verses=known_ai_verses,
            pushed_hashes=pushed_hashes,
            holdout_vrefs=holdout_vrefs,
            cloning_guard=cloning_guard,
            server_seq=max_seq,
            only_cell_ids=only_cids,
        )
        for vref, rec in extracted.items():
            prev = existing_revs.get(vref)
            if (
                prev is None
                or prev.get("target") != rec["target"]
                or prev.get("classification") != rec["classification"]
                or bool(prev.get("validated")) != bool(rec["validated"])
            ):
                added_or_updated += 1
            if rec["eval_holdout"]:
                holdout_blocked += 1
            if rec["cloning_flagged"]:
                cloning_blocked += 1
            existing_revs[vref] = rec

        for vref in cleared:
            if vref in existing_revs:
                del existing_revs[vref]
                removed += 1

    rev_path, train_path = save_human_revisions_with_r2(
        iso_l,
        existing_revs,
        hub_lang=hub_lang,
        data_root=data_root,
        r2_enabled=r2_enabled,
    )

    total_validated = sum(1 for r in existing_revs.values() if r.get("classification") == "human_validated")
    total_edited = sum(1 for r in existing_revs.values() if r.get("classification") == "human_edited")
    total_train_eligible = sum(1 for r in existing_revs.values() if r.get("training_eligible") is True)

    state["last_server_seq"] = max_seq
    state["full_scan_completed"] = True
    state["human_revision_count"] = len(existing_revs)
    state["human_validated_count"] = total_validated
    state["last_pull_at"] = utc_now()
    save_sync_state(iso_l, state, hub_lang=hub_lang, runs_root=runs_root, r2_enabled=r2_enabled)

    after_hash = compute_seed_pack_hash(iso_l).get("seed_pack_hash") if data_root is None else None
    seed_pack_bumped = bool(before_hash and after_hash and before_hash != after_hash)

    summary = {
        "iso3": iso_l,
        "project_id": project_id,
        "mode": "full_scan" if need_full else "incremental",
        "new_events": len(new_events),
        "new_or_updated": added_or_updated,
        "removed": removed,
        "total_human_revisions": len(existing_revs),
        "total_validated": total_validated,
        "total_edited": total_edited,
        "training_eligible": total_train_eligible,
        "eval_holdout_excluded_from_train": holdout_blocked,
        "cloning_flagged": cloning_blocked,
        "seed_pack_bumped": seed_pack_bumped,
        "last_server_seq": max_seq,
        "revisions_path": str(rev_path),
        "train_path": str(train_path),
    }

    if log_hub_trace and (added_or_updated > 0 or removed > 0):
        log_trace(
            iso_l,
            stage="dmm_feedback",
            action="aquilla_pull_feedback",
            summary=(
                f"Pulled {added_or_updated} human revisions/validations from Aquilla "
                f"(total={len(existing_revs)}, validated={total_validated}, train_safe={total_train_eligible})"
            ),
            verses_delta=added_or_updated,
            payload={
                "aquilla_project_id": project_id,
                "mode": summary["mode"],
                "total_human_revisions": len(existing_revs),
                "total_validated": total_validated,
                "total_edited": total_edited,
                "training_eligible": total_train_eligible,
                "eval_holdout_excluded_from_train": holdout_blocked,
                "cloning_flagged": cloning_blocked,
                "seed_pack_bumped": seed_pack_bumped,
            },
            agent_id="aquilla-rosetta-sync",
            agent_name="Aquilla Bidirectional Feedback Sync",
        )

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Pull human-validated/edited translations from Aquilla back into Project Rosetta + R2")
    ap.add_argument("--iso", default=None, help="Single ISO-639-3 language to pull")
    ap.add_argument("--project-id", default=None, help="Explicit Aquilla project ID (optional if in registry)")
    ap.add_argument("--all", action="store_true", help="Pull all projects in the merged Aquilla registry")
    ap.add_argument("--full-scan", action="store_true", help="Force full-file scan instead of incremental activity cursor")
    ap.add_argument("--no-r2", action="store_true", help="Disable R2 sync (local files only)")
    ap.add_argument("--no-hub-trace", action="store_true", help="Skip logging rosetta_log_trace to ai.frontierrnd.com")
    args = ap.parse_args()

    r2_enabled = not args.no_r2
    reg = load_merged_registry(r2_enabled=r2_enabled)
    client = AquillaExternalRestClient(load_aquilla_token())

    targets: list[tuple[str, str]] = []
    if args.all:
        for iso, info in (reg.get("projects") or {}).items():
            pid = info.get("project_id")
            if pid:
                targets.append((iso, str(pid)))
    elif args.iso:
        iso_l = args.iso.strip().lower()
        pid = args.project_id or (reg.get("projects") or {}).get(iso_l, {}).get("project_id")
        if not pid:
            raise SystemExit(f"No project_id found for `{iso_l}` (pass --project-id or register it first).")
        targets.append((iso_l, str(pid)))
    else:
        ap.print_help()
        return

    for iso, pid in targets:
        res = pull_project_feedback(
            iso,
            pid,
            client=client,
            full_scan=args.full_scan,
            r2_enabled=r2_enabled,
            log_hub_trace=not args.no_hub_trace,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
