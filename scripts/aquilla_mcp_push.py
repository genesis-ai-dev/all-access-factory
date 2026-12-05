#!/usr/bin/env python3
"""Aquilla MCP Server Client (RFC 8628 Device Auth + Streamable HTTP JSON-RPC)
for Project Rosetta.

Workflow:
  1. `--auth-start` : Calls POST https://api.aquilla.app/identity/api/v2/agent-connect/device_authorization
     with client_id=aquilla-agent, scope=act. Saves private device_code locally (chmod 600)
     and prints ONLY the verification URL + short user_code (never secrets!).
  2. `--auth-redeem`: Redeems the approved device_code at /token and stores the 30-day Bearer
     credential privately in ~/.config/project-rosetta/aquilla_token.json (chmod 600, NEVER printed!).
  3. `--push-translations --project-id <id> --iso mgh`:
     Connects to https://api.aquilla.app/sync/api/v1/external/mcp:
       - Calls get_capabilities + get_project (reads files[] and target lanes[].id)
       - Reads virtualized BSB source cells per book via read_content
       - Maps every BSB cell's canonicalRef -> our Makhuwa-Meetto (mgh) v2 verse
       - Batches prepare_translations -> confirm_changeset (act mode!) across all 66 books
       - Calls read_quality at the end to verify live coverage!
"""
from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
IDENTITY_BASE = "https://api.aquilla.app/identity"
MCP_URL = "https://api.aquilla.app/sync/api/v1/external/mcp"
CRED_DIR = Path.home() / ".config" / "project-rosetta"
DEVICE_STATE = CRED_DIR / "aquilla_device.json"
TOKEN_FILE = CRED_DIR / "aquilla_token.json"
UA = "ProjectRosetta-MCP/0.1"


def _save_private(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


def auth_start(project_id: str | None, scope: str = "act") -> None:
    body: dict[str, Any] = {
        "client_id": "aquilla-agent",
        "agent_name": "Project Rosetta MCP Importer",
        "scope": scope,
    }
    if project_id:
        body["project_id"] = project_id
    req = urllib.request.Request(
        f"{IDENTITY_BASE}/api/v2/agent-connect/device_authorization",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": UA},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        res = json.loads(r.read().decode("utf-8"))
    _save_private(DEVICE_STATE, res)
    print("\n=== AQUILLA RFC 8628 DEVICE AUTHORIZATION ===")
    print(f"  Verification URL: {res.get('verification_uri_complete') or res.get('verification_uri')}")
    print(f"  User Code:        {res.get('user_code')}")
    print(f"  Expires In:       {res.get('expires_in')}s")
    print("  Open the link in your signed-in Aquilla browser tab, select the project, and approve.")


def auth_redeem() -> None:
    if not DEVICE_STATE.exists():
        raise SystemExit("No pending device authorization found. Run --auth-start first.")
    st = json.loads(DEVICE_STATE.read_text(encoding="utf-8"))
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
    _save_private(TOKEN_FILE, {
        "access_token": token,
        "scope": res.get("scope"),
        "project_id": res.get("project_id"),
        "saved_at": int(time.time()),
    })
    DEVICE_STATE.unlink(missing_ok=True)
    print(f"[OK] Saved Aquilla Bearer credential privately to {TOKEN_FILE} (scope={res.get('scope')}, project_id={res.get('project_id')})")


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
            "clientInfo": {"name": "project-rosetta", "version": "0.1.0"},
        })

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        # Extract JSON from MCP content blocks if text-encoded
        if isinstance(res, dict) and "content" in res:
            texts = [c.get("text", "") for c in res["content"] if c.get("type") == "text"]
            joined = "\n".join(texts).strip()
            if res.get("isError"):
                raise RuntimeError(f"MCP tool `{name}` error: {joined[:600]}")
            try:
                return json.loads(joined)
            except Exception:
                return joined
        return res


def push_translations(
    project_id: str,
    iso: str,
    batch_size: int = 300,
    limit_books: int = 66,
    only_books: list[str] | None = None,
    overwrite: bool = False,
) -> None:
    if not TOKEN_FILE.exists():
        raise SystemExit(f"Missing {TOKEN_FILE}. Run --auth-start and --auth-redeem first.")
    tok = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))["access_token"]
    mcp = AquillaMCPClient(tok)

    caps = mcp.call_tool("get_capabilities", {})
    print("MCP capabilities:", json.dumps({k: caps.get(k) for k in ("mode", "scope", "credentialType", "projectId") if isinstance(caps, dict)}))

    proj = mcp.call_tool("get_project", {"projectId": project_id})
    lanes = proj.get("lanes", [])
    print(f"Project `{proj.get('name')}`: {len(lanes)} lanes: {[(l.get('id'), l.get('language'), l.get('role')) for l in lanes]}")

    # Pick target lane matching iso (or first non-source target lane)
    target_lane = next((l for l in lanes if (l.get("language") or "").lower() == iso.lower()), None)
    if target_lane is None:
        target_lane = next((l for l in lanes if l.get("role") != "source"), lanes[0] if lanes else None)
    if not target_lane:
        raise SystemExit("No target lane found in project!")
    lane_id = target_lane["id"]
    print(f"Using target lane: id={lane_id} language={target_lane.get('language')}")

    # Paginate read_content (omitting fileId) to list all 66 virtualized BSB books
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
    # Order chronologically (creation/canonical order: list comes newest-first so reverse)
    files.reverse()
    virtual_count = sum(1 for f in files if f.get("sourceVirtual"))
    print(f"Discovered {len(files)} files ({virtual_count} sourceVirtual=True)")

    if only_books:
        wanted = {b.strip().lower() for b in only_books}
        files = [f for f in files if (f.get("name") or "").strip().lower() in wanted]
        print(f"Filtered to {len(files)} requested book(s): {[f.get('name') for f in files]}")

    # Load our Makhuwa-Meetto Whole Bible v2
    qa_path = ROOT / "runs" / f"{iso}_pilot" / "qa_audit_v2.jsonl"
    mgh_by_vref: dict[str, str] = {}
    for ln in qa_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            mgh_by_vref[r["vref"].strip().upper()] = r["mgh"]
    print(f"Loaded {len(mgh_by_vref):,} translated {iso} verses from {qa_path.name}", flush=True)

    ckpt_path = ROOT / "runs" / f"{iso}_pilot" / "mcp_push_ckpt.json"
    ckpt: dict[str, Any] = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {"books": {}}

    total_committed = 0
    total_skipped_existing = 0
    total_virtual_verses = 0
    total_unmatched_bsb = 0
    t0 = time.time()

    target_files = files[:limit_books]
    for fi, fobj in enumerate(target_files, 1):
        fid = fobj.get("fileId") or fobj.get("id")
        fname = fobj.get("name", fid)
        if not overwrite and fid in ckpt.get("books", {}) and ckpt["books"][fid].get("done"):
            prev = ckpt["books"][fid]
            print(f"  [{fi:2d}/{len(target_files)}] {fname:20s} | SKIP (already done: {prev.get('committed', 0)} committed)", flush=True)
            continue

        # Page through all virtualized source cells (and any existing target cells) via read_content
        cells: list[dict[str, Any]] = []
        cursor = None
        while True:
            args_rc: dict[str, Any] = {"projectId": project_id, "fileId": fid, "lane": lane_id, "limit": 500}
            if cursor:
                args_rc["cursor"] = cursor
            page = mcp.call_tool("read_content", args_rc)
            batch = page.get("data", page.get("cells", [])) if isinstance(page, dict) else []
            cells.extend(batch)
            cursor = page.get("nextCursor") if isinstance(page, dict) else None
            if not cursor or not batch:
                break

        # Detect cells that already have a non-empty target translation in this lane
        existing_targets: set[str] = set()
        for c in cells:
            if c.get("side") == "target" and (c.get("value") or "").strip():
                cid = c.get("cellId") or c.get("id")
                if cid:
                    existing_targets.add(cid)

        # Build SetTranslation payloads matching canonicalRef on source verse cells
        trans_items: list[dict[str, Any]] = []
        book_verses = 0
        book_unmatched = 0
        book_skipped = 0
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
            val = mgh_by_vref.get(cref)
            if not val:
                book_unmatched += 1
                continue
            if not overwrite and cid in existing_targets:
                book_skipped += 1
                continue
            trans_items.append({
                "fileId": fid,
                "cellId": cid,
                "value": val,
                "laneId": lane_id,
            })

        total_virtual_verses += book_verses
        total_unmatched_bsb += book_unmatched
        total_skipped_existing += book_skipped

        # Stage & commit in batches via MCP prepare_translations -> confirm_changeset
        book_committed = 0
        for start in range(0, len(trans_items), batch_size):
            chunk = trans_items[start:start + batch_size]
            prep = mcp.call_tool("prepare_translations", {
                "projectId": project_id,
                "translations": chunk,
            })
            cs_id = prep.get("changesetId")
            digest = prep.get("digest")
            mode = prep.get("mode")
            summary = prep.get("summary") or {}
            planned_writes = int(summary.get("translationsAdded") or 0) + int(summary.get("translationsModified") or 0)
            warnings = summary.get("warnings") or []
            if mode == "ask":
                print(f"  [ASK MODE] Approval needed at: {prep.get('approvalUrl')} (changesetId={cs_id})")
                return
            if not cs_id or not digest:
                raise RuntimeError(f"Unexpected prepare_translations response keys: {list(prep.keys())} -> {str(prep)[:300]}")
            if planned_writes == 0 and len(chunk) > 0:
                sample_w = warnings[0] if warnings else {}
                raise RuntimeError(
                    f"prepare_translations planned 0 writes for {len(chunk)} cells in `{fname}` "
                    f"(warnings={len(warnings)}, first={sample_w}). Aborting instead of committing empty changeset."
                )
            mcp.call_tool("confirm_changeset", {
                "projectId": project_id,
                "changesetId": cs_id,
                "digest": digest,
            })
            book_committed += planned_writes
            total_committed += planned_writes

        ckpt.setdefault("books", {})[fid] = {
            "name": fname,
            "done": True,
            "virtual_verses": book_verses,
            "committed": book_committed,
            "skipped_existing": book_skipped,
            "unmatched_bsb": book_unmatched,
            "ts": int(time.time()),
        }
        ckpt_path.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")

        elapsed = time.time() - t0
        rate = total_committed / max(elapsed, 0.1)
        print(
            f"  [{fi:2d}/{len(target_files)}] {fname:20s} | verses={book_verses:4d} | pushed={book_committed:4d} "
            f"| skip={book_skipped:3d} | unmatch={book_unmatched:2d} | cum={total_committed:,} ({rate:.1f} v/s)",
            flush=True,
        )

    print(
        f"\nBatch run summary: pushed={total_committed:,} | skipped_existing={total_skipped_existing:,} "
        f"| virtual_verses={total_virtual_verses:,} | unmatched_bsb={total_unmatched_bsb:,} | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )

    # Final MCP quality readback!
    qual = mcp.call_tool("read_quality", {"projectId": project_id, "lane": lane_id})
    print("\n=== LIVE AQUILLA MCP QUALITY READBACK ===")
    summary_q = {k: qual.get(k) for k in ("projectId", "laneId", "projectHealth", "healthCellCount", "coverage", "fileCount", "truncated") if isinstance(qual, dict)}
    print(json.dumps(summary_q, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auth-start", action="store_true")
    ap.add_argument("--auth-redeem", action="store_true")
    ap.add_argument("--push-translations", action="store_true")
    ap.add_argument("--project-id", default=None)
    ap.add_argument("--iso", default="mgh")
    ap.add_argument("--batch-size", type=int, default=300)
    ap.add_argument("--limit-books", type=int, default=66)
    ap.add_argument("--books", nargs="*", default=None, help="Optional list of book names, e.g. '3 John' Genesis")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.auth_start:
        auth_start(args.project_id, scope="act")
    elif args.auth_redeem:
        auth_redeem()
    elif args.push_translations:
        if not args.project_id:
            raise SystemExit("--project-id is required for --push-translations")
        push_translations(
            args.project_id,
            args.iso,
            batch_size=args.batch_size,
            limit_books=args.limit_books,
            only_books=args.books,
            overwrite=args.overwrite,
        )
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
