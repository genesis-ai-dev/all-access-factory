#!/usr/bin/env python3
"""
Aquilla MCP Server Client (RFC 8628 Device Auth + Streamable HTTP JSON-RPC)
for Project Rosetta — multi-language, org-124883 automation.

Capabilities:
  - Org-wide or project-scoped RFC 8628 device auth (`--org-auth-start` / `--org-auth-redeem`)
  - Project discovery & CreateProject staging under org 124883 (`--ensure-project` / `--finish-project`)
  - Automatic BSB USFM book seeding (`--seed-bsb-books`, via `upload_artifact` -> `prepare_import`)
  - Continuous, human-edit-safe translation pushing (`--push-translations` / `--sync-all`),
    preferring `externalAiDraft` (`ai_drafted = 1` badge) with clean pre-deploy fallback
  - Automatic `aquilla_url` sync back to https://ai.frontierrnd.com via `rosetta_hub_client`
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import stat
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_hub_client import push_language_progress, resolve_lang_meta
from rosetta_r2_sync import (
    list_hub_languages,
    load_human_revisions_with_r2,
    load_merged_registry,
    load_sync_state,
    save_registry_with_r2,
    save_sync_state,
    sync_draft_with_r2,
    utc_now,
    verse_text_hash,
)

IDENTITY_BASE = "https://api.aquilla.app/identity"
MCP_URL = "https://api.aquilla.app/sync/api/v1/external/mcp"
CRED_DIR = Path.home() / ".config" / "project-rosetta"
DEVICE_STATE = CRED_DIR / "aquilla_device.json"
ORG_DEVICE_STATE = CRED_DIR / "aquilla_org_device.json"
TOKEN_FILE = CRED_DIR / "aquilla_token.json"
ORG_TOKEN_FILE = CRED_DIR / "aquilla_org_token.json"
REGISTRY_PATH = ROOT / "data" / "aquilla_projects.json"
BSB_USFM_DIR = ROOT / "data" / "pivots" / "bsb_usfm"
UA = "ProjectRosetta-MCP/0.2"

# Canonical 66 Protestant Bible books (code -> full lowercase name aliases)
USFM_BOOK_NAMES: dict[str, tuple[str, ...]] = {
    "GEN": ("genesis", "gen"), "EXO": ("exodus", "exo"), "LEV": ("leviticus", "lev"),
    "NUM": ("numbers", "num"), "DEU": ("deuteronomy", "deu"), "JOS": ("joshua", "jos"),
    "JDG": ("judges", "jdg"), "RUT": ("ruth", "rut"), "1SA": ("1 samuel", "1sa"),
    "2SA": ("2 samuel", "2sa"), "1KI": ("1 kings", "1ki"), "2KI": ("2 kings", "2ki"),
    "1CH": ("1 chronicles", "1ch"), "2CH": ("2 chronicles", "2ch"), "EZR": ("ezra", "ezr"),
    "NEH": ("nehemiah", "neh"), "EST": ("esther", "est"), "JOB": ("job",),
    "PSA": ("psalms", "psalm", "psa"), "PRO": ("proverbs", "pro"), "ECC": ("ecclesiastes", "ecc"),
    "SNG": ("song of solomon", "song of songs", "sng"), "ISA": ("isaiah", "isa"),
    "JER": ("jeremiah", "jer"), "LAM": ("lamentations", "lam"), "EZK": ("ezekiel", "ezk"),
    "DAN": ("daniel", "dan"), "HOS": ("hosea", "hos"), "JOL": ("joel", "jol"),
    "AMO": ("amos", "amo"), "OBA": ("obadiah", "oba"), "JON": ("jonah", "jon"),
    "MIC": ("micah", "mic"), "NAM": ("nahum", "nam"), "HAB": ("habakkuk", "hab"),
    "ZEP": ("zephaniah", "zep"), "HAG": ("haggai", "hag"), "ZEC": ("zechariah", "zec"),
    "MAL": ("malachi", "mal"), "MAT": ("matthew", "mat"), "MRK": ("mark", "mrk"),
    "LUK": ("luke", "luk"), "JHN": ("john", "jhn"), "ACT": ("acts", "act"),
    "ROM": ("romans", "rom"), "1CO": ("1 corinthians", "1co"), "2CO": ("2 corinthians", "2co"),
    "GAL": ("galatians", "gal"), "EPH": ("ephesians", "eph"), "PHP": ("philippians", "php"),
    "COL": ("colossians", "col"), "1TH": ("1 thessalonians", "1th"), "2TH": ("2 thessalonians", "2th"),
    "1TI": ("1 timothy", "1ti"), "2TI": ("2 timothy", "2ti"), "TIT": ("titus", "tit"),
    "PHM": ("philemon", "phm"), "HEB": ("hebrews", "heb"), "JAS": ("james", "jas"),
    "1PE": ("1 peter", "1pe"), "2PE": ("2 peter", "2pe"), "1JN": ("1 john", "1jn"),
    "2JN": ("2 john", "2jn"), "3JN": ("3 john", "3jn"), "JUD": ("jude", "jud"),
    "REV": ("revelation", "rev"),
}


def _save_private(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


def load_aquilla_token(require_org: bool = False) -> str:
    """Load org-scoped token if available (preferred), falling back to project-scoped token."""
    if ORG_TOKEN_FILE.exists():
        data = json.loads(ORG_TOKEN_FILE.read_text(encoding="utf-8"))
        tok = data.get("access_token")
        if tok:
            return str(tok)
    if require_org:
        raise SystemExit(
            f"Missing org-scoped token at {ORG_TOKEN_FILE}. Run --org-auth-start and approve Org 124883 first."
        )
    if TOKEN_FILE.exists():
        data = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
        tok = data.get("access_token")
        if tok:
            return str(tok)
    raise SystemExit(f"Missing {ORG_TOKEN_FILE} and {TOKEN_FILE}. Run --org-auth-start / --auth-start first.")


def auth_start(project_id: str | None, scope: str = "act", org_wide: bool = False) -> None:
    body: dict[str, Any] = {
        "client_id": "aquilla-agent",
        "agent_name": "Project Rosetta 24/7 Factory" if org_wide else "Project Rosetta MCP Importer",
        "scope": scope,
    }
    if project_id and not org_wide:
        body["project_id"] = project_id
    req = urllib.request.Request(
        f"{IDENTITY_BASE}/api/v2/agent-connect/device_authorization",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": UA},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        res = json.loads(r.read().decode("utf-8"))
    state_file = ORG_DEVICE_STATE if org_wide else DEVICE_STATE
    _save_private(state_file, res)
    print(f"\n=== AQUILLA RFC 8628 DEVICE AUTHORIZATION ({'ORG-WIDE' if org_wide else 'PROJECT'}) ===")
    print(f"  Verification URL: {res.get('verification_uri_complete') or res.get('verification_uri')}")
    print(f"  User Code:        {res.get('user_code')}")
    print(f"  Expires In:       {res.get('expires_in')}s")
    if org_wide:
        print("  Open the link in your signed-in Aquilla browser tab, select Organization `124883` (scope=act), and approve.")
    else:
        print("  Open the link in your signed-in Aquilla browser tab, select the project, and approve.")


def auth_redeem(org_wide: bool = False) -> None:
    state_file = ORG_DEVICE_STATE if org_wide else DEVICE_STATE
    token_out = ORG_TOKEN_FILE if org_wide else TOKEN_FILE
    if not state_file.exists():
        raise SystemExit(f"No pending device authorization found at {state_file}. Run auth-start first.")
    st = json.loads(state_file.read_text(encoding="utf-8"))
    body = {
        "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
        "device_code": st["device_code"],
        "client_id": "aquilla-agent",
    }
    req = urllib.request.Request(
        f"{IDENTITY_BASE}/api/v2/agent-connect/token",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": UA},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            res = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", "replace")
        print(f"Redeem HTTP {e.code}: {err_body}")
        sys.exit(1)

    token = res.get("access_token") or res.get("token")
    if not token:
        raise SystemExit(f"Unexpected token response keys: {list(res.keys())}")
    _save_private(token_out, {
        "access_token": token,
        "scope": res.get("scope"),
        "project_id": res.get("project_id"),
        "org_id": res.get("org_id"),
        "saved_at": int(time.time()),
    })
    state_file.unlink(missing_ok=True)
    print(
        f"[OK] Saved Aquilla Bearer credential privately to {token_out} "
        f"(scope={res.get('scope')}, org_id={res.get('org_id')}, project_id={res.get('project_id')})"
    )


class AquillaMCPClient:
    def __init__(self, token: str):
        self.token = token
        self._req_id = 0
        self.session_id: str | None = None
        self._initialize()

    def _rpc(self, method: str, params: dict[str, Any] | None = None, retries: int = 5) -> Any:
        self._req_id += 1
        req_id = self._req_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        body_bytes = json.dumps(payload).encode("utf-8")

        data: dict[str, Any] = {}
        for attempt in range(retries):
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "Authorization": f"Bearer {self.token}",
                "User-Agent": UA,
            }
            if self.session_id:
                headers["Mcp-Session-Id"] = self.session_id
            req = urllib.request.Request(MCP_URL, data=body_bytes, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    sid = r.headers.get("Mcp-Session-Id") or r.headers.get("mcp-session-id")
                    if sid:
                        self.session_id = sid
                    raw = r.read().decode("utf-8")
                    ctype = r.headers.get("Content-Type", "")
                    if "text/event-stream" in ctype:
                        last_json = None
                        for ln in raw.splitlines():
                            if ln.startswith("data:"):
                                chunk = ln[5:].strip()
                                if chunk:
                                    last_json = json.loads(chunk)
                        data = last_json or {}
                    else:
                        data = json.loads(raw)
                break
            except urllib.error.HTTPError as e:
                err_txt = e.read().decode("utf-8", "replace")[:400]
                if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    wait_s = min(30.0, (2 ** attempt) * 1.5)
                    retry_after = e.headers.get("Retry-After")
                    if retry_after:
                        try:
                            wait_s = max(wait_s, float(retry_after))
                        except ValueError:
                            pass
                    print(f"    [retry {attempt+1}/{retries}] HTTP {e.code} on {method}; sleeping {wait_s:.1f}s ({err_txt[:120]})", flush=True)
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"HTTP {e.code} on {method}: {err_txt}") from e
            except Exception as e:
                if attempt < retries - 1:
                    wait_s = min(20.0, (2 ** attempt) * 1.5)
                    print(f"    [retry {attempt+1}/{retries}] {type(e).__name__} on {method}; sleeping {wait_s:.1f}s", flush=True)
                    time.sleep(wait_s)
                    continue
                raise

        if "error" in data:
            raise RuntimeError(f"MCP error on {method}: {data['error']}")
        return data.get("result")

    def _initialize(self) -> None:
        self._rpc("initialize", {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "project-rosetta", "version": "0.2.0"},
        })

    def call_tool(self, name: str, arguments: dict[str, Any], *, retries: int = 5) -> Any:
        for attempt in range(retries):
            res = self._rpc("tools/call", {"name": name, "arguments": arguments})
            if isinstance(res, dict) and "content" in res:
                texts = [c.get("text", "") for c in res["content"] if c.get("type") == "text"]
                joined = "\n".join(texts).strip()
                if res.get("isError"):
                    if "rate_limited" in joined and attempt < retries - 1:
                        wait_s = min(65.0, 10.0 * (2**attempt))
                        print(f"    [mcp-429 retry {attempt+1}/{retries}] {name} rate_limited; sleeping {wait_s:.0f}s", flush=True)
                        time.sleep(wait_s)
                        continue
                    raise RuntimeError(f"MCP tool `{name}` error: {joined[:600]}")
                try:
                    return json.loads(joined)
                except Exception:
                    return joined
            return res
        raise RuntimeError(f"MCP tool `{name}` exhausted retries")


def load_registry(*, r2_enabled: bool = True) -> dict[str, Any]:
    return load_merged_registry(registry_path=REGISTRY_PATH, r2_enabled=r2_enabled)


def save_registry(reg: dict[str, Any], *, r2_enabled: bool = True) -> None:
    save_registry_with_r2(reg, registry_path=REGISTRY_PATH, r2_enabled=r2_enabled)


def register_project(iso: str, project_id: str, name: str, *, r2_enabled: bool = True) -> None:
    reg = load_registry(r2_enabled=r2_enabled)
    reg.setdefault("projects", {})[iso.strip().lower()] = {
        "project_id": project_id,
        "name": name,
    }
    save_registry(reg, r2_enabled=r2_enabled)


def _list_project_files(mcp: AquillaMCPClient, project_id: str, lane_id: str) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    fcursor = None
    while True:
        fargs: dict[str, Any] = {"projectId": project_id, "lane": lane_id, "limit": 200}
        if fcursor:
            fargs["cursor"] = fcursor
        fpage = mcp.call_tool("read_content", fargs)
        batch = fpage.get("data", []) if isinstance(fpage, dict) else []
        files.extend(batch)
        fcursor = fpage.get("nextCursor") if isinstance(fpage, dict) else None
        if not fcursor or not batch:
            break
    files.reverse()
    return files


def _book_code_of_file(fobj: dict[str, Any]) -> str | None:
    name = (fobj.get("name") or "").strip()
    low = name.lower()
    explicit = (fobj.get("bookCode") or "").strip().upper()
    if explicit in USFM_BOOK_NAMES:
        return explicit
    for code, aliases in USFM_BOOK_NAMES.items():
        if code.lower() in low.replace(".usfm", "").replace("_", " ").split():
            return code
        if any(low == a or low.startswith(a + " ") or f"({a})" in low for a in aliases):
            return code
        if f"_{code.lower()}" in low:
            return code
    return None


def _bsb_file_map() -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    if not BSB_USFM_DIR.exists():
        return mapping
    for p in sorted(BSB_USFM_DIR.glob("*.usfm")):
        parts = p.stem.split("_", 1)
        if len(parts) == 2:
            mapping[parts[1].upper()] = p
    return mapping


def load_best_verses(
    iso: str,
    *,
    r2_enabled: bool = True,
    upload_newer_local: bool = True,
) -> tuple[dict[str, tuple[str, bool]], Path]:
    """Load best available verses for iso (R2-first + local merge) as {vref: (text, is_ai)}."""
    resolved = sync_draft_with_r2(
        iso,
        upload_newer_local=upload_newer_local,
        r2_enabled=r2_enabled,
    )
    return resolved.verses, resolved.path


def seed_bsb_books(
    mcp: AquillaMCPClient,
    project_id: str,
    iso: str,
    *,
    only_books: list[str] | None = None,
    only_drafted_books: bool = False,
) -> int:
    proj = mcp.call_tool("get_project", {"projectId": project_id})
    lanes = proj.get("lanes", [])
    target_lane = next((l for l in lanes if (l.get("language") or "").lower() == iso.lower()), None) or next(
        (l for l in lanes if l.get("role") != "source"), lanes[0] if lanes else None
    )
    if not target_lane:
        raise SystemExit(f"No lane found on project {project_id}")

    existing_files = _list_project_files(mcp, project_id, target_lane["id"])
    existing_codes = {c for f in existing_files if (c := _book_code_of_file(f)) is not None}
    bsb_map = _bsb_file_map()
    if not bsb_map:
        raise SystemExit(f"Missing BSB USFM files under {BSB_USFM_DIR}")

    wanted_codes: list[str]
    if only_books:
        wanted_codes = [b.strip().upper() for b in only_books if b.strip().upper() in bsb_map]
    elif only_drafted_books:
        verses, _ = load_best_verses(iso)
        present = {vr.split()[0].upper() for vr in verses if " " in vr}
        wanted_codes = [c for c in bsb_map if c in present]
    else:
        wanted_codes = list(bsb_map.keys())

    missing = [c for c in wanted_codes if c not in existing_codes]
    print(f"[seed-bsb] Project {project_id}: {len(existing_codes)} books exist, {len(missing)} missing of {len(wanted_codes)} needed.")
    imported = 0
    virtual_supported = True
    for code in missing:
        usfm_path = bsb_map[code]
        raw_txt = usfm_path.read_text(encoding="utf-8")
        up = mcp.call_tool("upload_artifact", {
            "projectId": project_id,
            "name": usfm_path.name,
            "kind": "source",
            "contentType": "text/plain",
            "encoding": "utf8",
            "data": raw_txt,
        })
        artifact_id = up.get("artifactId") or up.get("id")
        if not artifact_id:
            raise RuntimeError(f"upload_artifact failed for {usfm_path.name}: {up}")
        prep_args: dict[str, Any] = {
            "projectId": project_id,
            "artifactId": artifact_id,
            "fileType": "usfm",
            "fileName": code,
            "sourceLanguage": "eng",
            "targetLanguage": iso,
            "excludeFrontMatter": True,
        }
        if virtual_supported:
            prep_args["virtual"] = True
        try:
            prep = mcp.call_tool("prepare_import", prep_args)
        except Exception as exc:
            if virtual_supported and ("virtual" in str(exc) or "additional" in str(exc).lower()):
                print("  [info] Server does not accept `virtual: true` on prepare_import yet; falling back.", flush=True)
                virtual_supported = False
                prep_args.pop("virtual", None)
                prep = mcp.call_tool("prepare_import", prep_args)
            else:
                raise
        if prep.get("mode") == "ask":
            raise RuntimeError(f"[ASK MODE] Approve BSB import of {code} at: {prep.get('approvalUrl')}")
        cs_id = prep.get("changesetId")
        digest = prep.get("digest")
        if not cs_id or not digest:
            raise RuntimeError(f"Unexpected prepare_import output for {code}: {prep}")
        mcp.call_tool("confirm_changeset", {
            "projectId": project_id,
            "changesetId": cs_id,
            "digest": digest,
        })
        imported += 1
        print(f"  [bsb-import] {imported}/{len(missing)} {code} ({usfm_path.name}) imported.", flush=True)
    return imported


def _commit_created_project(
    mcp: AquillaMCPClient,
    iso: str,
    pid: str,
    pname: str,
    cs_id: str,
    digest: str,
    *,
    r2_enabled: bool = True,
) -> str:
    mcp.call_tool("confirm_changeset", {
        "projectId": pid,
        "changesetId": cs_id,
        "digest": digest,
    })
    register_project(iso, pid, pname, r2_enabled=r2_enabled)
    # A freshly created project has zero human edits yet — mark full_scan_completed
    # immediately so pull_project_feedback uses 1-request incremental polling instead
    # of burning ~150 read calls scanning 66 empty books.
    init_state = load_sync_state(iso, r2_enabled=r2_enabled)
    init_state["project_id"] = pid
    init_state["full_scan_completed"] = True
    save_sync_state(iso, init_state, r2_enabled=r2_enabled)
    print(f"[OK] Created project `{pname}` -> https://aquilla.app/projects/{pid}", flush=True)

    # Best-effort SetBrief with transparent AI starter framing (Guardrail #1)
    try:
        meta = resolve_lang_meta(iso)
        notes = (
            f"Open AI First-Draft Starter Kit (CC0 1.0) for {meta['name']} ({iso}), "
            "generated by Project Rosetta (Qwen3-4B) from open-licensed corpora to serve and accelerate local community translators. "
            "Every unvalidated verse is a starting draft awaiting mother-tongue review and validation."
        )
        b_prep = mcp.call_tool("prepare_set_brief", {"projectId": pid, "freeformNotes": notes})
        if b_prep.get("mode") == "act" and b_prep.get("changesetId"):
            mcp.call_tool("confirm_changeset", {
                "projectId": pid,
                "changesetId": b_prep["changesetId"],
                "digest": b_prep["digest"],
            })
            print("  [BRIEF] Committed transparent AI First-Draft Starter Kit brief.", flush=True)
    except Exception as exc:
        print(f"  [brief-warn] Could not auto-commit brief: {exc}", flush=True)

    push_language_progress(iso, aquilla_url=f"https://aquilla.app/projects/{pid}")
    return pid


def ensure_project(
    iso: str,
    org_id: int = 124883,
    project_id_arg: str | None = None,
    *,
    r2_enabled: bool = True,
) -> str | None:
    iso = iso.strip().lower()
    meta = resolve_lang_meta(iso)
    tok = load_aquilla_token(require_org=True)
    mcp = AquillaMCPClient(tok)

    candidate_id = project_id_arg or f"{iso}-rosetta-starter"
    reg = load_registry(r2_enabled=r2_enabled)
    if iso in reg.get("projects", {}):
        pid = reg["projects"][iso]["project_id"]
        print(f"[ensure-project] `{iso}` already registered -> {pid} (https://aquilla.app/projects/{pid})")
        push_language_progress(iso, aquilla_url=f"https://aquilla.app/projects/{pid}")
        return pid

    # Search existing org projects via list_projects
    resp = mcp.call_tool("list_projects", {"orgId": str(org_id), "limit": 200})
    projects = resp.get("projects", []) if isinstance(resp, dict) else []
    for p in projects:
        pid = str(p.get("id") or "")
        pname = str(p.get("name") or "")
        if pid == candidate_id or f"({iso})" in pname.lower():
            register_project(iso, pid, pname, r2_enabled=r2_enabled)
            push_language_progress(iso, aquilla_url=f"https://aquilla.app/projects/{pid}")
            print(f"[ensure-project] Matched existing org {org_id} project `{pname}` -> {pid}")
            return pid
        try:
            full = mcp.call_tool("get_project", {"projectId": pid})
            if any((l.get("language") or "").lower() == iso and l.get("role") != "source" for l in full.get("lanes", [])):
                register_project(iso, pid, pname, r2_enabled=r2_enabled)
                push_language_progress(iso, aquilla_url=f"https://aquilla.app/projects/{pid}")
                print(f"[ensure-project] Matched project `{pname}` by target lane `{iso}` -> {pid}")
                return pid
        except Exception:
            continue

    # Stage CreateProject (auto-commits immediately when token has `canCreateProjects` act grant)
    pname = f"{meta['name']} ({iso}) — Project Rosetta AI Starter"
    prep = mcp.call_tool("prepare_translations", {
        "projectId": candidate_id,
        "commands": [{
            "kind": "CreateProject",
            "projectId": candidate_id,
            "name": pname,
            "orgId": org_id,
            "lanes": [
                {"role": "source", "language": "eng", "name": "English (BSB)"},
                {"role": "target", "language": iso, "name": meta["name"]},
            ],
        }],
    })
    if prep.get("mode") == "act" and prep.get("changesetId") and prep.get("digest"):
        return _commit_created_project(
            mcp,
            iso,
            candidate_id,
            pname,
            str(prep["changesetId"]),
            str(prep["digest"]),
            r2_enabled=r2_enabled,
        )

    pending_path = ROOT / "runs" / f"{iso}_pilot" / "aquilla_create_pending.json"
    pending_path.parent.mkdir(parents=True, exist_ok=True)
    pending_path.write_text(json.dumps({
        "iso3": iso,
        "orgId": org_id,
        "projectId": candidate_id,
        "name": pname,
        "changesetId": prep.get("changesetId"),
        "digest": prep.get("digest"),
        "approvalUrl": prep.get("approvalUrl"),
    }, indent=2), encoding="utf-8")
    print(f"\n=== APPROVAL NEEDED TO CREATE PROJECT `{pname}` (ORG {org_id}) ===")
    print(f"  Project ID:   {candidate_id}")
    print(f"  Approval URL: {prep.get('approvalUrl')}")
    print(f"  After approving, run: python3 scripts/aquilla_mcp_push.py --finish-project --iso {iso}")
    return None


def finish_project(iso: str, *, r2_enabled: bool = True) -> str:
    iso = iso.strip().lower()
    pending_path = ROOT / "runs" / f"{iso}_pilot" / "aquilla_create_pending.json"
    if not pending_path.exists():
        raise SystemExit(f"Missing {pending_path}. Run --ensure-project --iso {iso} first.")
    pend = json.loads(pending_path.read_text(encoding="utf-8"))
    tok = load_aquilla_token(require_org=True)
    mcp = AquillaMCPClient(tok)
    pid = _commit_created_project(
        mcp,
        iso,
        pend["projectId"],
        pend["name"],
        pend["changesetId"],
        pend["digest"],
        r2_enabled=r2_enabled,
    )
    pending_path.unlink(missing_ok=True)
    return pid


def push_translations(
    project_id: str,
    iso: str,
    batch_size: int = 1000,
    limit_books: int = 66,
    only_books: list[str] | None = None,
    overwrite: bool = False,
    overwrite_ai_only: bool = False,
    workers: int = 2,
    mark_ai_draft: bool = True,
    auto_seed_bsb: bool = True,
    r2_enabled: bool = True,
) -> dict[str, Any]:
    iso = iso.strip().lower()
    tok = load_aquilla_token(require_org=False)
    mcp = AquillaMCPClient(tok)

    caps = mcp.call_tool("get_capabilities", {})
    print("MCP capabilities:", json.dumps({k: caps.get(k) for k in ("mode", "scope", "credentialType", "projectId") if isinstance(caps, dict)}))

    proj = mcp.call_tool("get_project", {"projectId": project_id})
    lanes = proj.get("lanes", [])
    print(f"Project `{proj.get('name')}`: {len(lanes)} lanes: {[(l.get('id'), l.get('language'), l.get('role')) for l in lanes]}")

    target_lane = next((l for l in lanes if (l.get("language") or "").lower() == iso), None)
    if target_lane is None:
        target_lane = next((l for l in lanes if l.get("role") != "source"), lanes[0] if lanes else None)
    if not target_lane:
        raise SystemExit("No target lane found in project!")
    lane_id = target_lane["id"]
    print(f"Using target lane: id={lane_id} language={target_lane.get('language')}")

    verses_by_vref, src_path = load_best_verses(iso, r2_enabled=r2_enabled)
    print(f"Loaded {len(verses_by_vref):,} {iso} verses from {src_path.name} (workers={workers}, batch_size={batch_size})", flush=True)

    # Load R2-synced human revisions + pushed verse hash ledger so we never overwrite
    # known human edits/validations and skip already-pushed identical books cleanly.
    human_revs = load_human_revisions_with_r2(iso, r2_enabled=r2_enabled)
    sync_state = load_sync_state(iso, r2_enabled=r2_enabled)
    sync_state["project_id"] = project_id
    pushed_hashes: dict[str, str] = sync_state.setdefault("pushed_verse_hashes", {})

    if auto_seed_bsb:
        seed_bsb_books(mcp, project_id, iso, only_books=only_books, only_drafted_books=len(verses_by_vref) < 20000)

    files = _list_project_files(mcp, project_id, lane_id)
    virtual_count = sum(1 for f in files if f.get("sourceVirtual"))
    print(f"Discovered {len(files)} files ({virtual_count} sourceVirtual=True)")

    if only_books:
        wanted = {b.strip().upper() for b in only_books}
        files = [
            f for f in files
            if (_book_code_of_file(f) or "").upper() in wanted or (f.get("name") or "").strip().upper() in wanted
        ]
        print(f"Filtered to {len(files)} requested book(s): {[f.get('name') for f in files]}")

    # Pre-index desired verses per book code so unchanged books skip read_content completely.
    verses_by_book: dict[str, list[tuple[str, str, bool]]] = {}
    for vr, (val, is_ai) in verses_by_vref.items():
        bcode = vr.split()[0].upper() if " " in vr else ""
        if bcode:
            verses_by_book.setdefault(bcode, []).append((vr, val, is_ai))

    ckpt_path = ROOT / "runs" / f"{iso}_pilot" / "mcp_push_ckpt.json"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt: dict[str, Any] = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {"books": {}}

    lock = threading.Lock()
    stats = {
        "done_books": 0,
        "committed": 0,
        "skipped_existing": 0,
        "protected_human": 0,
        "virtual_verses": 0,
        "unmatched_bsb": 0,
    }
    ext_ai_supported = mark_ai_draft
    t0 = time.time()
    target_files = files[:limit_books]
    total_target_books = len(target_files)
    tls = threading.local()

    def get_worker_mcp() -> AquillaMCPClient:
        client = getattr(tls, "mcp", None)
        if client is None:
            client = AquillaMCPClient(tok)
            tls.mcp = client
        return client

    def push_one_book(fobj: dict[str, Any]) -> None:
        nonlocal ext_ai_supported
        fid = fobj.get("fileId") or fobj.get("id")
        fname = fobj.get("name", fid)
        bcode = _book_code_of_file(fobj)
        book_desired = verses_by_book.get(bcode or "", [])

        # Fast path: if every desired non-human verse in this book already matches our
        # R2-synced pushed_verse_hashes ledger, skip reading the book entirely!
        if book_desired and not overwrite:
            with lock:
                all_hashed_match = all(
                    (vr in human_revs) or (pushed_hashes.get(vr) == verse_text_hash(val, is_ai))
                    for vr, val, is_ai in book_desired
                )
            if all_hashed_match:
                with lock:
                    stats["done_books"] += 1
                    stats["skipped_existing"] += len(book_desired)
                    print(f"  [{stats['done_books']:2d}/{total_target_books}] {fname:20s} | SKIP (hash-matched: {len(book_desired)})", flush=True)
                return

        with lock:
            already = not (overwrite or overwrite_ai_only) and fid in ckpt.get("books", {}) and ckpt["books"][fid].get("done")
            prev = ckpt.get("books", {}).get(fid, {}) if already else None
        if already and prev is not None and not overwrite_ai_only:
            with lock:
                stats["done_books"] += 1
                print(f"  [{stats['done_books']:2d}/{total_target_books}] {fname:20s} | SKIP (checkpointed: {prev.get('committed', 0)})", flush=True)
            return

        wmcp = get_worker_mcp()
        cells: list[dict[str, Any]] = []
        cursor = None
        while True:
            args_rc: dict[str, Any] = {"projectId": project_id, "fileId": fid, "lane": lane_id, "limit": 500}
            if cursor:
                args_rc["cursor"] = cursor
            page = wmcp.call_tool("read_content", args_rc)
            batch = page.get("data", page.get("cells", [])) if isinstance(page, dict) else []
            cells.extend(batch)
            cursor = page.get("nextCursor") if isinstance(page, dict) else None
            if not cursor or not batch:
                break

        existing_targets: dict[str, dict[str, Any]] = {}
        for c in cells:
            if c.get("side") == "target" and (c.get("value") or "").strip():
                cid = c.get("cellId") or c.get("id")
                if cid:
                    existing_targets[cid] = c

        trans_items: list[dict[str, Any]] = []
        planned_vref_hashes: list[tuple[str, str]] = []
        book_verses = 0
        book_unmatched = 0
        book_skipped = 0
        book_protected = 0
        seen_cids: set[str] = set()
        for c in cells:
            if c.get("side") != "source":
                continue
            cref = (c.get("canonicalRef") or "").strip().upper()
            if not cref or c.get("type") != "verse":
                continue
            cid = c.get("cellId") or c.get("id")
            if not cid or cid in seen_cids:
                continue
            seen_cids.add(cid)
            book_verses += 1
            entry = verses_by_vref.get(cref)
            if not entry:
                book_unmatched += 1
                continue
            val, is_ai = entry
            vhash = verse_text_hash(val, is_ai)

            # Never overwrite a verse already recorded as human-owned in Rosetta's Aquilla feedback layer.
            if is_ai and cref in human_revs and not overwrite:
                book_protected += 1
                continue

            ex = existing_targets.get(cid)
            if ex is not None:
                is_human = bool(ex.get("validated")) or int(ex.get("endorsementCount") or 0) > 0 or not bool(ex.get("aiDrafted"))
                if is_human and not overwrite:
                    book_protected += 1
                    continue
                if not overwrite_ai_only and not overwrite:
                    book_skipped += 1
                    if (ex.get("value") or "").strip() == val:
                        planned_vref_hashes.append((cref, vhash))
                    continue
                if (ex.get("value") or "").strip() == val:
                    book_skipped += 1
                    planned_vref_hashes.append((cref, vhash))
                    continue
            item: dict[str, Any] = {
                "fileId": fid,
                "cellId": cid,
                "value": val,
                "laneId": lane_id,
            }
            if is_ai and ext_ai_supported:
                item["externalAiDraft"] = {
                    "model": "Qwen3-4B (Project Rosetta)",
                    "provider": "project-rosetta",
                }
            trans_items.append(item)
            planned_vref_hashes.append((cref, vhash))

        book_committed = 0
        for start in range(0, len(trans_items), batch_size):
            chunk = trans_items[start:start + batch_size]
            try:
                prep = wmcp.call_tool("prepare_translations", {"projectId": project_id, "translations": chunk})
            except Exception as exc:
                if "externalAiDraft" in str(exc) or "additional" in str(exc).lower():
                    with lock:
                        if ext_ai_supported:
                            print("  [info] Server does not accept `externalAiDraft` yet; retrying batch without badge metadata.", flush=True)
                            ext_ai_supported = False
                    stripped = [{k: v for k, v in it.items() if k != "externalAiDraft"} for it in chunk]
                    prep = wmcp.call_tool("prepare_translations", {"projectId": project_id, "translations": stripped})
                else:
                    raise

            cs_id = prep.get("changesetId")
            digest = prep.get("digest")
            mode = prep.get("mode")
            summary = prep.get("summary") or {}
            planned_writes = int(summary.get("translationsAdded") or 0) + int(summary.get("translationsModified") or 0)
            warnings = summary.get("warnings") or []
            if mode == "ask":
                raise RuntimeError(f"[ASK MODE] Approval needed at: {prep.get('approvalUrl')} (changesetId={cs_id})")
            if not cs_id or not digest:
                raise RuntimeError(f"Unexpected prepare_translations response keys: {list(prep.keys())} -> {str(prep)[:300]}")
            if planned_writes == 0 and len(chunk) > 0:
                sample_w = warnings[0] if warnings else {}
                raise RuntimeError(
                    f"prepare_translations planned 0 writes for {len(chunk)} cells in `{fname}` "
                    f"(warnings={len(warnings)}, first={sample_w})."
                )
            wmcp.call_tool("confirm_changeset", {"projectId": project_id, "changesetId": cs_id, "digest": digest})
            book_committed += planned_writes

        with lock:
            for vr, vh in planned_vref_hashes:
                pushed_hashes[vr] = vh
            stats["done_books"] += 1
            stats["committed"] += book_committed
            stats["skipped_existing"] += book_skipped
            stats["protected_human"] += book_protected
            stats["virtual_verses"] += book_verses
            stats["unmatched_bsb"] += book_unmatched
            ckpt.setdefault("books", {})[fid] = {
                "name": fname,
                "done": bool(book_unmatched == 0),
                "virtual_verses": book_verses,
                "committed": book_committed,
                "skipped_existing": book_skipped,
                "protected_human": book_protected,
                "unmatched_bsb": book_unmatched,
                "ts": int(time.time()),
            }
            ckpt_path.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")
            # Persist pushed_verse_hashes incrementally so interrupted runs never re-read completed books
            sync_state["last_push_at"] = utc_now()
            save_sync_state(
                iso,
                sync_state,
                r2_enabled=(r2_enabled and (stats["done_books"] % 10 == 0 or stats["done_books"] == total_target_books)),
            )
            elapsed = time.time() - t0
            rate = stats["committed"] / max(elapsed, 0.1)
            print(
                f"  [{stats['done_books']:2d}/{total_target_books}] {fname:20s} | verses={book_verses:4d} | pushed={book_committed:4d} "
                f"| skip={book_skipped:3d} | human_prot={book_protected:3d} | unmatch={book_unmatched:2d} | cum={stats['committed']:,} ({rate:.1f} v/s)",
                flush=True,
            )

    errors: list[tuple[str, Exception]] = []
    if workers <= 1:
        for fobj in target_files:
            try:
                push_one_book(fobj)
            except Exception as exc:
                errors.append((str(fobj.get("name", "")), exc))
                print(f"  [ERROR] {fobj.get('name')}: {exc}", flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(push_one_book, fobj): fobj.get("name", fobj.get("fileId")) for fobj in target_files}
            for fut in concurrent.futures.as_completed(fut_map):
                bname = fut_map[fut]
                try:
                    fut.result()
                except Exception as exc:
                    errors.append((str(bname), exc))
                    print(f"  [ERROR] {bname}: {exc}", flush=True)

    print(
        f"\nBatch run summary: pushed={stats['committed']:,} | skipped_existing={stats['skipped_existing']:,} "
        f"| human_protected={stats['protected_human']:,} | virtual_verses={stats['virtual_verses']:,} "
        f"| unmatched_bsb={stats['unmatched_bsb']:,} | errors={len(errors)} | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )

    sync_state["last_push_at"] = utc_now()
    save_sync_state(iso, sync_state, r2_enabled=r2_enabled)
    register_project(iso, project_id, str(proj.get("name") or f"{iso} Rosetta"), r2_enabled=r2_enabled)
    push_language_progress(iso, aquilla_url=f"https://aquilla.app/projects/{project_id}")

    qual = mcp.call_tool("read_quality", {"projectId": project_id, "lane": lane_id})
    print("\n=== LIVE AQUILLA MCP QUALITY READBACK ===")
    summary_q = {k: qual.get(k) for k in ("projectId", "laneId", "projectHealth", "healthCellCount", "coverage", "fileCount", "truncated") if isinstance(qual, dict)}
    print(json.dumps(summary_q, indent=2))
    if errors:
        raise SystemExit(f"{len(errors)} book(s) failed; rerun script to resume cleanly from checkpoint.")
    return stats


def ensure_all_projects(*, org_id: int = 124883, r2_enabled: bool = True) -> dict[str, Any]:
    """Batch-discover or stage CreateProject for all Rosetta Hub languages under org_id."""
    hub_langs = list_hub_languages()
    ready: dict[str, str] = {}
    pending_urls: list[tuple[str, str]] = []
    for lang in hub_langs:
        iso = str(lang.get("iso3") or "").strip().lower()
        if not iso:
            continue
        pid = ensure_project(iso, org_id=org_id)
        if pid:
            ready[iso] = pid
        else:
            pfile = ROOT / "runs" / f"{iso}_pilot" / "aquilla_create_pending.json"
            if pfile.exists():
                pdata = json.loads(pfile.read_text(encoding="utf-8"))
                if pdata.get("approvalUrl"):
                    pending_urls.append((iso, str(pdata["approvalUrl"])))

    if pending_urls:
        print("\n=== PENDING CREATE-PROJECT APPROVALS (CLICK EACH ONCE, THEN RUN --finish-all-projects) ===")
        for iso, url in pending_urls:
            print(f"  - {iso}: {url}")
    return {"ready": ready, "pending": pending_urls}


def finish_all_projects() -> list[tuple[str, str]]:
    """Confirm all approved `runs/*_pilot/aquilla_create_pending.json` changesets."""
    confirmed: list[tuple[str, str]] = []
    runs_dir = ROOT / "runs"
    if not runs_dir.exists():
        return confirmed
    for pfile in sorted(runs_dir.glob("*_pilot/aquilla_create_pending.json")):
        try:
            pdata = json.loads(pfile.read_text(encoding="utf-8"))
            iso = str(pdata.get("iso3") or pfile.parent.name.replace("_pilot", "")).strip().lower()
            pid = finish_project(iso)
            confirmed.append((iso, pid))
        except Exception as exc:
            print(f"  [pending-skip] {pfile.parent.name}: {exc}", flush=True)
    return confirmed


def sync_all(*, overwrite_ai_only: bool = True, batch_size: int = 1000, r2_enabled: bool = True) -> None:
    reg = load_registry(r2_enabled=r2_enabled)
    for iso, info in reg.get("projects", {}).items():
        pid = info.get("project_id")
        if not pid:
            continue
        try:
            load_best_verses(iso, r2_enabled=r2_enabled)
        except FileNotFoundError:
            print(f"[sync-all] Skipping `{iso}` (no local or R2 verse file yet).")
            continue
        print(f"\n=== Syncing `{iso}` -> Aquilla project `{pid}` ===")
        push_translations(
            pid,
            iso,
            batch_size=batch_size,
            overwrite_ai_only=overwrite_ai_only,
            r2_enabled=r2_enabled,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Aquilla multi-project MCP syncer for Project Rosetta")
    ap.add_argument("--auth-start", action="store_true")
    ap.add_argument("--auth-redeem", action="store_true")
    ap.add_argument("--org-auth-start", action="store_true", help="Start org-wide RFC 8628 device flow for org 124883")
    ap.add_argument("--org-auth-redeem", action="store_true", help="Redeem org-wide Aquilla token")
    ap.add_argument("--ensure-project", action="store_true", help="Find or stage CreateProject for --iso under --org-id")
    ap.add_argument("--ensure-all-projects", action="store_true", help="Find or stage CreateProject for ALL Rosetta Hub languages")
    ap.add_argument("--finish-project", action="store_true", help="Confirm approved CreateProject changeset for --iso")
    ap.add_argument("--finish-all-projects", action="store_true", help="Confirm ALL approved CreateProject changesets")
    ap.add_argument("--seed-bsb-books", action="store_true", help="Import missing BSB USFM books into --project-id")
    ap.add_argument("--push-translations", action="store_true")
    ap.add_argument("--sync-all", action="store_true", help="Sync all registered projects in data/aquilla_projects.json (+ R2)")
    ap.add_argument("--org-id", type=int, default=124883)
    ap.add_argument("--project-id", default=None)
    ap.add_argument("--iso", default="mgh")
    ap.add_argument("--batch-size", type=int, default=1000)
    ap.add_argument("--limit-books", type=int, default=66)
    ap.add_argument("--books", nargs="*", default=None)
    ap.add_argument("--only-drafted-books", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--overwrite-ai-only", action="store_true")
    ap.add_argument("--no-mark-ai-draft", action="store_true")
    ap.add_argument("--no-auto-seed-bsb", action="store_true")
    ap.add_argument("--no-r2", action="store_true", help="Disable R2 source-of-truth sync (local files only)")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    r2_enabled = not args.no_r2

    if args.org_auth_start:
        auth_start(None, scope="act", org_wide=True)
    elif args.org_auth_redeem:
        auth_redeem(org_wide=True)
    elif args.auth_start:
        auth_start(args.project_id, scope="act", org_wide=False)
    elif args.auth_redeem:
        auth_redeem(org_wide=False)
    elif args.ensure_project:
        ensure_project(args.iso, org_id=args.org_id, project_id_arg=args.project_id)
    elif args.ensure_all_projects:
        ensure_all_projects(org_id=args.org_id, r2_enabled=r2_enabled)
    elif args.finish_project:
        finish_project(args.iso)
    elif args.finish_all_projects:
        finish_all_projects()
    elif args.seed_bsb_books:
        if not args.project_id:
            raise SystemExit("--project-id is required for --seed-bsb-books")
        mcp = AquillaMCPClient(load_aquilla_token(require_org=False))
        seed_bsb_books(mcp, args.project_id, args.iso, only_books=args.books, only_drafted_books=args.only_drafted_books)
    elif args.sync_all:
        sync_all(overwrite_ai_only=args.overwrite_ai_only or True, batch_size=args.batch_size, r2_enabled=r2_enabled)
    elif args.push_translations:
        pid = args.project_id or load_registry(r2_enabled=r2_enabled).get("projects", {}).get(args.iso.strip().lower(), {}).get("project_id")
        if not pid:
            raise SystemExit(f"--project-id is required (and `{args.iso}` is not in {REGISTRY_PATH}).")
        push_translations(
            pid,
            args.iso,
            batch_size=args.batch_size,
            limit_books=args.limit_books,
            only_books=args.books,
            overwrite=args.overwrite,
            overwrite_ai_only=args.overwrite_ai_only,
            workers=args.workers,
            mark_ai_draft=not args.no_mark_ai_draft,
            auto_seed_bsb=not args.no_auto_seed_bsb,
            r2_enabled=r2_enabled,
        )
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
