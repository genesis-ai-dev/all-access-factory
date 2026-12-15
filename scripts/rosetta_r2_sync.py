#!/usr/bin/env python3
"""
R2-First Source-of-Truth Sync Layer for Project Rosetta <-> Aquilla.

Makes Cloudflare R2 (`https://ai.frontierrnd.com/api/rosetta/blob/...`) the
canonical shared state between `ai.frontierrnd.com`, `hermes-linux`, and local
developer Macs — while seamlessly reconciling local files (`runs/<iso>_pilot/`,
`data/languages/<iso>/`, `data/aquilla_projects.json`).

Guardrails enforced here:
  - Guardrail #2 (Zero Benchmark Leakage): NEVER uploads `splits/test.jsonl`,
    `splits/dev.jsonl`, honeypots, or Golden-Path vaults to R2.
  - Guardrail #4 (Strict OPSEC): Routes `SENSITIVE` / `RESTRICTED` languages to
    the authenticated team-only vault (`rosetta/reference/<iso>/...`) instead of
    public `rosetta/drafts/` or `rosetta/corpora/`.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_hub_client import API_BASE, load_team_token, resolve_lang_meta

REGISTRY_PATH = ROOT / "data" / "aquilla_projects.json"
R2_REGISTRY_KEY = "rosetta/aquilla/projects_registry.json"
UA = "project-rosetta-r2-sync/1.0"

DRAFT_CANDIDATE_NAMES: tuple[str, ...] = (
    "qa_audit_v2.jsonl",
    "whole_bible_v1_bt.jsonl",
    "whole_bible_v1.jsonl",
    "mtob_draft_ckpt.jsonl",
    "draft_ot_ckpt.jsonl",
)

BLOCKED_R2_SUBSTRINGS: tuple[str, ...] = (
    "splits/test.jsonl",
    "splits/dev.jsonl",
    "/test.jsonl",
    "golden_path",
    "honeypot",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_safe_r2_key(key: str) -> None:
    low = key.lower().replace("\\", "/")
    for bad in BLOCKED_R2_SUBSTRINGS:
        if bad in low or low.endswith(bad):
            raise ValueError(f"Refusing to access/upload leakage-protected key: {key}")


def normalize_r2_rel(key: str) -> str:
    assert_safe_r2_key(key)
    k = key.lstrip("/")
    return k[len("rosetta/") :] if k.startswith("rosetta/") else k


def blob_url(key: str, *, api_base: str = API_BASE) -> str:
    rel = normalize_r2_rel(key)
    return f"{api_base.rstrip('/')}/api/rosetta/blob/{rel}"


def opsec_tier_for_iso(iso: str, hub_lang: dict[str, Any] | None = None) -> str:
    """Return OPEN, SENSITIVE, or RESTRICTED for iso."""
    if hub_lang and hub_lang.get("opsec_tier"):
        return str(hub_lang["opsec_tier"]).strip().upper()
    meta = resolve_lang_meta(iso)
    tier = str(meta.get("opsec_tier") or "OPEN").strip().upper()
    return tier if tier in ("OPEN", "SENSITIVE", "RESTRICTED") else "OPEN"


def r2_lane_for_iso(iso: str, hub_lang: dict[str, Any] | None = None) -> tuple[str, str]:
    """Return (prefix_root, lane_header) honoring OPSEC Guardrail #4."""
    tier = opsec_tier_for_iso(iso, hub_lang)
    iso_l = iso.strip().lower()
    if tier != "OPEN":
        return (f"rosetta/reference/{iso_l}", "reference_vault")
    return (f"rosetta/corpora/{iso_l}", "open_corpus")


def draft_r2_keys(iso: str, hub_lang: dict[str, Any] | None = None) -> tuple[str, str, str]:
    """Return (draft_jsonl_key, manifest_json_key, lane_header) for iso."""
    tier = opsec_tier_for_iso(iso, hub_lang)
    iso_l = iso.strip().lower()
    if tier != "OPEN":
        return (
            f"rosetta/reference/{iso_l}/drafts/latest.jsonl",
            f"rosetta/reference/{iso_l}/drafts/manifest.json",
            "reference_vault",
        )
    return (
        f"rosetta/drafts/{iso_l}/latest.jsonl",
        f"rosetta/drafts/{iso_l}/manifest.json",
        "open_corpus",
    )


def human_revisions_r2_keys(iso: str, hub_lang: dict[str, Any] | None = None) -> tuple[str, str, str, str]:
    """Return (revisions_key, train_key, sync_state_key, lane_header) for iso."""
    root, lane = r2_lane_for_iso(iso, hub_lang)
    return (
        f"{root}/aquilla_human_revisions.jsonl",
        f"{root}/aquilla_human_train.jsonl",
        f"{root}/aquilla_sync_state.json",
        lane,
    )


def r2_get_bytes(
    key: str,
    *,
    api_base: str = API_BASE,
    token: str | None = None,
    timeout: int = 60,
) -> bytes | None:
    """Download raw bytes from R2 via ai.frontierrnd.com. Returns None on 404."""
    url = blob_url(key, api_base=api_base)
    tok = token if token is not None else load_team_token()
    headers = {"User-Agent": UA}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    last_exc: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code < 500 or attempt == 2:
                raise
            last_exc = exc
        except (urllib.error.URLError, OSError) as exc:
            if attempt == 2:
                raise
            last_exc = exc
        time.sleep(1.2 * (attempt + 1))
    if last_exc:
        raise last_exc
    return None


def r2_get_json(
    key: str,
    *,
    api_base: str = API_BASE,
    token: str | None = None,
    timeout: int = 30,
) -> Any | None:
    raw = r2_get_bytes(key, api_base=api_base, token=token, timeout=timeout)
    if raw is None:
        return None
    return json.loads(raw.decode("utf-8"))


def r2_put_bytes(
    key: str,
    data: bytes,
    *,
    lane: str = "open_corpus",
    content_type: str = "application/octet-stream",
    license_str: str | None = None,
    api_base: str = API_BASE,
    token: str | None = None,
    timeout: int = 90,
) -> dict[str, Any]:
    """Upload bytes to R2 with SHA-256 verification and team auth."""
    url = blob_url(key, api_base=api_base)
    tok = token or load_team_token()
    if not tok:
        raise RuntimeError("No Project Rosetta team/admin token found in env or ~/.config/project-rosetta/")

    sha = sha256_bytes(data)
    headers = {
        "Authorization": f"Bearer {tok}",
        "X-Content-SHA256": sha,
        "X-Rosetta-Lane": lane,
        "Content-Type": content_type,
        "User-Agent": UA,
    }
    if license_str:
        headers["X-Rosetta-License"] = license_str[:200]

    last_exc: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, data=data, method="PUT", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", "replace").strip()
                if body:
                    try:
                        return json.loads(body)
                    except json.JSONDecodeError:
                        return {"ok": True, "key": key, "sha256": sha, "size_bytes": len(data)}
                return {"ok": True, "key": key, "sha256": sha, "size_bytes": len(data)}
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt == 2:
                raise
            last_exc = exc
        except (urllib.error.URLError, OSError) as exc:
            if attempt == 2:
                raise
            last_exc = exc
        time.sleep(1.5 * (attempt + 1))
    raise last_exc or RuntimeError(f"Failed to upload {key}")


def r2_put_json(
    key: str,
    obj: Any,
    *,
    lane: str = "open_corpus",
    license_str: str | None = None,
    api_base: str = API_BASE,
    token: str | None = None,
) -> dict[str, Any]:
    raw = (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return r2_put_bytes(
        key,
        raw,
        lane=lane,
        content_type="application/json; charset=utf-8",
        license_str=license_str,
        api_base=api_base,
        token=token,
    )


def list_hub_languages(*, api_base: str = API_BASE, timeout: int = 30) -> list[dict[str, Any]]:
    """Fetch the live language catalog from https://ai.frontierrnd.com."""
    url = f"{api_base.rstrip('/')}/api/rosetta/languages"
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data, dict) and isinstance(data.get("languages"), list):
        return [x for x in data["languages"] if isinstance(x, dict)]
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    return []


def parse_verses_jsonl_text(text: str, iso: str) -> dict[str, tuple[str, bool]]:
    """Parse verse JSONL text into {VREF: (target_text, is_ai)}."""
    iso_l = iso.strip().lower()
    verses: dict[str, tuple[str, bool]] = {}
    for ln in text.splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        vr = str(r.get("vref") or "").strip().upper()
        val = str(r.get("target") or r.get(iso_l) or r.get("mgh") or "").strip()
        if not vr or not val:
            continue
        prov = str(r.get("provenance") or "")
        is_ai = not prov.startswith("human")
        verses[vr] = (val, is_ai)
    return verses


def find_best_local_draft(iso: str, *, runs_root: Path | None = None) -> Path | None:
    iso_l = iso.strip().lower()
    run_dir = (runs_root or (ROOT / "runs")) / f"{iso_l}_pilot"
    for name in DRAFT_CANDIDATE_NAMES:
        cand = run_dir / name
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    r2_cache = run_dir / "r2_latest_draft.jsonl"
    if r2_cache.exists() and r2_cache.stat().st_size > 0:
        return r2_cache
    return None


@dataclass
class ResolvedDraft:
    iso3: str
    path: Path
    verses: dict[str, tuple[str, bool]]
    source: str  # "r2" | "local_uploaded_to_r2" | "local_only"
    sha256: str
    r2_key: str | None


def sync_draft_with_r2(
    iso: str,
    *,
    hub_lang: dict[str, Any] | None = None,
    runs_root: Path | None = None,
    api_base: str = API_BASE,
    token: str | None = None,
    upload_newer_local: bool = True,
    r2_enabled: bool = True,
) -> ResolvedDraft:
    """
    Reconcile local drafted verses with R2 (canonical source of truth).

    - If local draft has more verses or is newer than R2 with a different SHA-256,
      upload local draft to R2 so R2 stays canonical for the dashboard & other hosts.
    - If R2 has a newer or fuller draft (or local draft is absent, e.g. on Mac),
      download R2's canonical `latest.jsonl` into `runs/<iso>_pilot/r2_latest_draft.jsonl`.
    """
    iso_l = iso.strip().lower()
    run_dir = (runs_root or (ROOT / "runs")) / f"{iso_l}_pilot"
    local_path = find_best_local_draft(iso_l, runs_root=runs_root)

    local_verses: dict[str, tuple[str, bool]] = {}
    local_sha: str | None = None
    local_mtime: float = 0.0
    if local_path is not None:
        raw_text = local_path.read_text(encoding="utf-8", errors="replace")
        local_verses = parse_verses_jsonl_text(raw_text, iso_l)
        local_sha = sha256_bytes(raw_text.encode("utf-8"))
        local_mtime = local_path.stat().st_mtime

    draft_key, manifest_key, lane = draft_r2_keys(iso_l, hub_lang)
    r2_manifest: dict[str, Any] | None = None
    if r2_enabled:
        try:
            r2_manifest = r2_get_json(manifest_key, api_base=api_base, token=token)
        except Exception as exc:
            print(f"  [r2-warn] Could not read {manifest_key}: {exc}", flush=True)

    r2_sha = str(r2_manifest.get("sha256") or "") if isinstance(r2_manifest, dict) else ""
    r2_count = int(r2_manifest.get("verse_count") or 0) if isinstance(r2_manifest, dict) else 0
    r2_epoch = float(r2_manifest.get("updated_epoch") or 0.0) if isinstance(r2_manifest, dict) else 0.0

    # Decide winner between local and R2
    local_has_data = len(local_verses) > 0 and local_path is not None and local_sha is not None
    r2_has_data = bool(r2_sha) and r2_count > 0

    if local_has_data and (not r2_has_data or local_sha == r2_sha):
        if r2_enabled and upload_newer_local and not r2_has_data:
            _upload_draft_to_r2(
                iso_l,
                local_path,  # type: ignore[arg-type]
                local_sha,  # type: ignore[arg-type]
                len(local_verses),
                draft_key,
                manifest_key,
                lane,
                api_base=api_base,
                token=token,
            )
            return ResolvedDraft(iso_l, local_path, local_verses, "local_uploaded_to_r2", local_sha, draft_key)  # type: ignore[arg-type]
        return ResolvedDraft(
            iso_l,
            local_path,  # type: ignore[arg-type]
            local_verses,
            "r2" if r2_has_data else "local_only",
            local_sha,  # type: ignore[arg-type]
            draft_key if r2_has_data else None,
        )

    if local_has_data and r2_has_data and local_sha != r2_sha:
        local_is_authoritative = (
            local_path.name != "r2_latest_draft.jsonl"  # type: ignore[union-attr]
            and (len(local_verses) > r2_count or (len(local_verses) == r2_count and local_mtime > r2_epoch))
        )
        if local_is_authoritative:
            if r2_enabled and upload_newer_local:
                _upload_draft_to_r2(
                    iso_l,
                    local_path,  # type: ignore[arg-type]
                    local_sha,  # type: ignore[arg-type]
                    len(local_verses),
                    draft_key,
                    manifest_key,
                    lane,
                    api_base=api_base,
                    token=token,
                )
                return ResolvedDraft(iso_l, local_path, local_verses, "local_uploaded_to_r2", local_sha, draft_key)  # type: ignore[arg-type]
            return ResolvedDraft(iso_l, local_path, local_verses, "local_only", local_sha, None)  # type: ignore[arg-type]

    # R2 is newer, fuller, or local is missing -> pull from R2 into local cache
    if r2_enabled and r2_has_data:
        raw_bytes = r2_get_bytes(draft_key, api_base=api_base, token=token, timeout=120)
        if raw_bytes:
            run_dir.mkdir(parents=True, exist_ok=True)
            cache_path = run_dir / "r2_latest_draft.jsonl"
            cache_path.write_bytes(raw_bytes)
            text = raw_bytes.decode("utf-8", errors="replace")
            r2_verses = parse_verses_jsonl_text(text, iso_l)
            return ResolvedDraft(iso_l, cache_path, r2_verses, "r2", sha256_bytes(raw_bytes), draft_key)

    if local_has_data:
        return ResolvedDraft(iso_l, local_path, local_verses, "local_only", local_sha, None)  # type: ignore[arg-type]

    raise FileNotFoundError(f"No drafted verses found locally under {run_dir} or in R2 ({draft_key})")


def _upload_draft_to_r2(
    iso: str,
    local_path: Path,
    sha: str,
    verse_count: int,
    draft_key: str,
    manifest_key: str,
    lane: str,
    *,
    api_base: str = API_BASE,
    token: str | None = None,
) -> None:
    raw_bytes = local_path.read_bytes()
    r2_put_bytes(
        draft_key,
        raw_bytes,
        lane=lane,
        content_type="application/x-ndjson; charset=utf-8",
        license_str="CC0 1.0 (Open AI First-Draft Starter Kit)",
        api_base=api_base,
        token=token,
        timeout=180,
    )
    manifest = {
        "schema": "project-rosetta-draft-manifest/v1",
        "iso3": iso,
        "r2_key": draft_key,
        "source_filename": local_path.name,
        "sha256": sha,
        "size_bytes": len(raw_bytes),
        "verse_count": verse_count,
        "updated_at": utc_now(),
        "updated_epoch": time.time(),
        "host": socket.gethostname(),
    }
    r2_put_json(manifest_key, manifest, lane=lane, api_base=api_base, token=token)
    print(f"  [r2-draft-up] Uploaded {local_path.name} ({verse_count:,} verses) -> {draft_key}", flush=True)


def load_merged_registry(
    *,
    registry_path: Path = REGISTRY_PATH,
    api_base: str = API_BASE,
    token: str | None = None,
    r2_enabled: bool = True,
) -> dict[str, Any]:
    """Load and merge local data/aquilla_projects.json with R2 canonical registry."""
    local_reg: dict[str, Any] = {"org_id": 124883, "projects": {}}
    if registry_path.exists():
        try:
            loaded = json.loads(registry_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                local_reg = loaded
        except Exception:
            pass

    r2_reg: dict[str, Any] | None = None
    if r2_enabled:
        try:
            loaded = r2_get_json(R2_REGISTRY_KEY, api_base=api_base, token=token)
            if isinstance(loaded, dict):
                r2_reg = loaded
        except Exception as exc:
            print(f"  [r2-warn] Could not read {R2_REGISTRY_KEY}: {exc}", flush=True)

    merged_projects: dict[str, Any] = {}
    if r2_reg and isinstance(r2_reg.get("projects"), dict):
        merged_projects.update(r2_reg["projects"])
    if isinstance(local_reg.get("projects"), dict):
        for iso, info in local_reg["projects"].items():
            key = iso.strip().lower()
            if key not in merged_projects:
                merged_projects[key] = info
            else:
                merged_projects[key] = {**merged_projects[key], **info}

    merged = {
        "org_id": int((r2_reg or local_reg).get("org_id") or 124883),
        "updated_at": utc_now(),
        "projects": dict(sorted(merged_projects.items())),
    }
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return merged


def save_registry_with_r2(
    reg: dict[str, Any],
    *,
    registry_path: Path = REGISTRY_PATH,
    api_base: str = API_BASE,
    token: str | None = None,
    r2_enabled: bool = True,
) -> None:
    reg["updated_at"] = utc_now()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if r2_enabled:
        try:
            r2_put_json(R2_REGISTRY_KEY, reg, lane="open_corpus", api_base=api_base, token=token)
        except Exception as exc:
            print(f"  [r2-warn] Could not mirror registry to {R2_REGISTRY_KEY}: {exc}", flush=True)


def _sync_state_local_path(iso: str, *, runs_root: Path | None = None) -> Path:
    return (runs_root or (ROOT / "runs")) / f"{iso.strip().lower()}_pilot" / "aquilla_sync_state.json"


def load_sync_state(
    iso: str,
    *,
    hub_lang: dict[str, Any] | None = None,
    runs_root: Path | None = None,
    api_base: str = API_BASE,
    token: str | None = None,
    r2_enabled: bool = True,
) -> dict[str, Any]:
    """Load merged per-language Aquilla sync state (server_seq cursor + pushed verse hashes)."""
    iso_l = iso.strip().lower()
    local_path = _sync_state_local_path(iso_l, runs_root=runs_root)
    local_st: dict[str, Any] = {}
    if local_path.exists():
        try:
            loaded = json.loads(local_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                local_st = loaded
        except Exception:
            pass

    _, _, state_key, _ = human_revisions_r2_keys(iso_l, hub_lang)
    r2_st: dict[str, Any] = {}
    if r2_enabled:
        try:
            loaded = r2_get_json(state_key, api_base=api_base, token=token)
            if isinstance(loaded, dict):
                r2_st = loaded
        except Exception:
            pass

    local_seq = int(local_st.get("last_server_seq") or 0)
    r2_seq = int(r2_st.get("last_server_seq") or 0)
    merged_hashes: dict[str, str] = {}
    if isinstance(r2_st.get("pushed_verse_hashes"), dict):
        merged_hashes.update({str(k): str(v) for k, v in r2_st["pushed_verse_hashes"].items()})
    if isinstance(local_st.get("pushed_verse_hashes"), dict):
        merged_hashes.update({str(k): str(v) for k, v in local_st["pushed_verse_hashes"].items()})

    merged = {
        "schema": "project-rosetta-aquilla-sync-state/v1",
        "iso3": iso_l,
        "project_id": local_st.get("project_id") or r2_st.get("project_id"),
        "last_server_seq": max(local_seq, r2_seq),
        "full_scan_completed": bool(local_st.get("full_scan_completed") or r2_st.get("full_scan_completed")),
        "human_revision_count": max(
            int(local_st.get("human_revision_count") or 0),
            int(r2_st.get("human_revision_count") or 0),
        ),
        "human_validated_count": max(
            int(local_st.get("human_validated_count") or 0),
            int(r2_st.get("human_validated_count") or 0),
        ),
        "pushed_verse_hashes": merged_hashes,
        "last_push_at": local_st.get("last_push_at") or r2_st.get("last_push_at"),
        "last_pull_at": local_st.get("last_pull_at") or r2_st.get("last_pull_at"),
        "updated_at": utc_now(),
    }
    return merged


def save_sync_state(
    iso: str,
    state: dict[str, Any],
    *,
    hub_lang: dict[str, Any] | None = None,
    runs_root: Path | None = None,
    api_base: str = API_BASE,
    token: str | None = None,
    r2_enabled: bool = True,
) -> None:
    iso_l = iso.strip().lower()
    state["updated_at"] = utc_now()
    local_path = _sync_state_local_path(iso_l, runs_root=runs_root)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if r2_enabled:
        _, _, state_key, lane = human_revisions_r2_keys(iso_l, hub_lang)
        try:
            r2_put_json(state_key, state, lane=lane, api_base=api_base, token=token)
        except Exception as exc:
            print(f"  [r2-warn] Could not mirror sync state to {state_key}: {exc}", flush=True)


def load_human_revisions_with_r2(
    iso: str,
    *,
    hub_lang: dict[str, Any] | None = None,
    data_root: Path | None = None,
    api_base: str = API_BASE,
    token: str | None = None,
    r2_enabled: bool = True,
) -> dict[str, dict[str, Any]]:
    """Load and merge aquilla_human_revisions.jsonl from R2 + local disk by vref."""
    iso_l = iso.strip().lower()
    lang_dir = (data_root or (ROOT / "data" / "languages")) / iso_l
    local_path = lang_dir / "aquilla_human_revisions.jsonl"
    by_vref: dict[str, dict[str, Any]] = {}

    def ingest_jsonl(text: str) -> None:
        for ln in text.splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            vr = str(rec.get("vref") or "").strip().upper()
            if not vr:
                continue
            prev = by_vref.get(vr)
            prev_seq = int((prev or {}).get("server_seq") or 0)
            new_seq = int(rec.get("server_seq") or 0)
            if prev is None or new_seq >= prev_seq:
                by_vref[vr] = rec

    rev_key, _, _, _ = human_revisions_r2_keys(iso_l, hub_lang)
    if r2_enabled:
        try:
            raw = r2_get_bytes(rev_key, api_base=api_base, token=token)
            if raw:
                ingest_jsonl(raw.decode("utf-8", errors="replace"))
        except Exception as exc:
            print(f"  [r2-warn] Could not read {rev_key}: {exc}", flush=True)

    if local_path.exists():
        ingest_jsonl(local_path.read_text(encoding="utf-8", errors="replace"))

    return by_vref


def save_human_revisions_with_r2(
    iso: str,
    by_vref: dict[str, dict[str, Any]],
    *,
    hub_lang: dict[str, Any] | None = None,
    data_root: Path | None = None,
    api_base: str = API_BASE,
    token: str | None = None,
    r2_enabled: bool = True,
) -> tuple[Path, Path]:
    """
    Write canonical `aquilla_human_revisions.jsonl` (all verified human revisions)
    and `aquilla_human_train.jsonl` (strictly non-holdout, non-cloning training slice)
    locally and mirror both to R2 in the OPSEC-appropriate lane.
    """
    iso_l = iso.strip().lower()
    lang_dir = (data_root or (ROOT / "data" / "languages")) / iso_l
    lang_dir.mkdir(parents=True, exist_ok=True)

    ordered = [by_vref[k] for k in sorted(by_vref.keys())]
    rev_path = lang_dir / "aquilla_human_revisions.jsonl"
    rev_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + ("\n" if ordered else "")
    rev_path.write_text(rev_text, encoding="utf-8")

    # Guardrail #2 & #3: training file STRICTLY excludes eval holdouts & cloning-flagged verses.
    train_rows = [
        r for r in ordered
        if r.get("training_eligible") is True
        and r.get("eval_holdout") is not True
        and r.get("cloning_flagged") is not True
    ]
    train_path = lang_dir / "aquilla_human_train.jsonl"
    train_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + ("\n" if train_rows else "")
    train_path.write_text(train_text, encoding="utf-8")

    if r2_enabled:
        rev_key, train_key, _, lane = human_revisions_r2_keys(iso_l, hub_lang)
        try:
            r2_put_bytes(
                rev_key,
                rev_text.encode("utf-8"),
                lane=lane,
                content_type="application/x-ndjson; charset=utf-8",
                license_str="Community Validated Revisions (Project Rosetta / Aquilla)",
                api_base=api_base,
                token=token,
            )
            r2_put_bytes(
                train_key,
                train_text.encode("utf-8"),
                lane=lane,
                content_type="application/x-ndjson; charset=utf-8",
                license_str="Community Validated Training Slice (Zero-Leakage)",
                api_base=api_base,
                token=token,
            )
        except Exception as exc:
            print(f"  [r2-warn] Could not mirror human revisions for {iso_l} to R2: {exc}", flush=True)

    return (rev_path, train_path)


def verse_text_hash(text: str, is_ai: bool) -> str:
    payload = f"{'ai' if is_ai else 'human'}:{text.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]
