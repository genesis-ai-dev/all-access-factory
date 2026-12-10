#!/usr/bin/env python3
"""
Shared Project Rosetta Hub MCP client + language metadata resolver.

Used by training, drafting, MTOB bootstrap, and the 24/7 GPU factory daemon to:
- Load the verified team token (~/.config/project-rosetta/token or ryder.token)
- Send heartbeats (rosetta_register_agent)
- Stream live language progress (rosetta_upsert_language, strict schema compliance)
- Record SHA-256 execution traces + sample translations (rosetta_log_trace)
- Resolve language names, regions, families, and sister pivots for any ISO-639-3 code
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CATALOGS = ROOT / "data" / "catalogs"
PANEL_PATH = ROOT / "panels" / "moonshot_10.json"
PIVOTS_DIR = ROOT / "data" / "pivots"

API_BASE = os.environ.get("ROSETTA_HUB_URL", "https://ai.frontierrnd.com").rstrip("/")
DEFAULT_AGENT_ID = "hermes-rosetta-factory"
DEFAULT_AGENT_NAME = "Hermes GPU Factory Daemon"
DEFAULT_AGENT_HARNESS = "hermes-linux-2x4090"
DEFAULT_MODEL_ID = "Qwen3-4B"

TOKEN_FILES = [
    Path.home() / ".config" / "project-rosetta" / "token",
    Path.home() / ".config" / "project-rosetta" / "ryder.token",
    Path.home() / ".config" / "project-rosetta" / "admin.token",
]

UPSERT_ALLOWED_KEYS = frozenset(
    {
        "amber_pct",
        "aquilla_url",
        "captcha_pass_pct",
        "captcha_reject_pct",
        "dmm_status",
        "elapsed_gpu_hours",
        "elapsed_wall_hours",
        "green_pct",
        "heldout_chrf",
        "iso3",
        "progress_pct",
        "red_pct",
        "stage",
        "status",
        "summary",
        "verses_ai_drafted",
        "verses_human_spine",
        "verses_per_hour",
    }
)

REGISTER_AGENT_ALLOWED_KEYS = frozenset(
    {
        "agent_harness",
        "agent_id",
        "agent_name",
        "current_iso3",
        "current_task",
        "human_name",
        "model_id",
        "status",
    }
)

LOG_TRACE_ALLOWED_KEYS = frozenset(
    {
        "action",
        "agent_id",
        "agent_name",
        "cost_usd",
        "duration_ms",
        "iso3",
        "model_id",
        "payload",
        "session_id",
        "stage",
        "status",
        "summary",
        "verses_delta",
    }
)

SISTER_PIVOT_LABELS: dict[str, tuple[str, str]] = {
    "swh": ("Swahili", "SWH"),
    "hin": ("Hindi", "HIN"),
    "ind": ("Indonesian", "IND"),
    "eng": ("English", "ENG"),
    "fra": ("French", "FRA"),
    "por": ("Portuguese", "POR"),
    "spa": ("Spanish", "SPA"),
    "arb": ("Arabic", "ARB"),
}


def _timing_ledger_path(iso3: str, run_dir: Path | None = None) -> Path:
    iso = iso3.strip().lower()
    base = run_dir or (ROOT / "runs" / f"{iso}_pilot")
    return base / "timing_ledger.json"


def get_timing_totals(iso3: str, run_dir: Path | None = None) -> tuple[float, float]:
    """Return cumulative (wall_hours, gpu_hours) recorded across stages for a language."""
    path = _timing_ledger_path(iso3, run_dir)
    if not path.exists():
        return (0.0, 0.0)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        stages = data.get("stages") or {}
        wall_s = sum(max(0.0, float(v.get("wall_s") or 0.0)) for v in stages.values() if isinstance(v, dict))
        gpu_s = sum(max(0.0, float(v.get("gpu_s") or 0.0)) for v in stages.values() if isinstance(v, dict))
        return (round(wall_s / 3600.0, 2), round(gpu_s / 3600.0, 2))
    except Exception:
        return (0.0, 0.0)


def record_stage_duration(
    iso3: str,
    stage_key: str,
    wall_seconds: float,
    gpu_seconds: float = 0.0,
    *,
    run_dir: Path | None = None,
) -> tuple[float, float]:
    """Persist a stage's measured wall/GPU seconds in timing_ledger.json and return cumulative (wall_h, gpu_h)."""
    iso = iso3.strip().lower()
    path = _timing_ledger_path(iso, run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    ledger: dict[str, Any] = {"iso3": iso, "stages": {}}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("stages"), dict):
                ledger = loaded
        except Exception:
            ledger = {"iso3": iso, "stages": {}}

    stages = ledger.setdefault("stages", {})
    prev = stages.get(stage_key) if isinstance(stages.get(stage_key), dict) else {}
    prev_wall = float(prev.get("wall_s") or 0.0)
    prev_gpu = float(prev.get("gpu_s") or 0.0)
    stages[stage_key] = {
        "wall_s": round(max(prev_wall, max(0.0, float(wall_seconds))), 3),
        "gpu_s": round(max(prev_gpu, max(0.0, float(gpu_seconds))), 3),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    ledger["updated_at"] = datetime.now(timezone.utc).isoformat()
    wall_s = sum(max(0.0, float(v.get("wall_s") or 0.0)) for v in stages.values() if isinstance(v, dict))
    gpu_s = sum(max(0.0, float(v.get("gpu_s") or 0.0)) for v in stages.values() if isinstance(v, dict))
    ledger["total_wall_hours"] = round(wall_s / 3600.0, 2)
    ledger["total_gpu_hours"] = round(gpu_s / 3600.0, 2)
    path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return (ledger["total_wall_hours"], ledger["total_gpu_hours"])


def load_team_token() -> str | None:
    """Load team/admin token from environment or ~/.config/project-rosetta/ without logging secrets."""
    for env_key in ("ROSETTA_TOKEN", "ROSETTA_ADMIN_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    for path in TOKEN_FILES:
        if path.exists():
            val = path.read_text(encoding="utf-8").strip()
            if val:
                return val
    return None


def mcp_call(
    tool: str,
    arguments: dict[str, Any],
    *,
    agent_id: str = DEFAULT_AGENT_ID,
    harness: str = DEFAULT_AGENT_HARNESS,
    api_base: str = API_BASE,
    token: str | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Call a Project Rosetta Hub MCP tool over JSON-RPC."""
    tok = token or load_team_token()
    if not tok:
        raise RuntimeError("No Project Rosetta token found in env or ~/.config/project-rosetta/")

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
            "Authorization": f"Bearer {tok}",
            "X-Rosetta-Agent": agent_id,
            "X-Rosetta-Harness": harness,
            "User-Agent": "hermes-rosetta-factory/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(f"MCP error calling {tool}: {data['error']}")
    result = data.get("result") if isinstance(data, dict) else None
    if isinstance(result, dict) and result.get("isError"):
        raise RuntimeError(f"MCP tool {tool} returned isError: {result}")
    return data


def heartbeat_agent(
    *,
    agent_id: str = DEFAULT_AGENT_ID,
    agent_name: str = DEFAULT_AGENT_NAME,
    agent_harness: str = DEFAULT_AGENT_HARNESS,
    model_id: str = DEFAULT_MODEL_ID,
    status: str = "active",
    current_iso3: str | None = None,
    current_task: str | None = None,
    api_base: str = API_BASE,
    token: str | None = None,
) -> bool:
    """Register or heartbeat an autonomous agent on the Rosetta Hub."""
    raw = {
        "agent_id": agent_id,
        "agent_name": agent_name,
        "agent_harness": agent_harness,
        "model_id": model_id,
        "status": status,
        "current_iso3": current_iso3,
        "current_task": current_task,
    }
    args = {k: v for k, v in raw.items() if k in REGISTER_AGENT_ALLOWED_KEYS and v is not None}
    try:
        mcp_call("rosetta_register_agent", args, agent_id=agent_id, harness=agent_harness, api_base=api_base, token=token)
        return True
    except Exception as exc:
        print(f"[hub-warn] heartbeat_agent({agent_id}) failed: {exc}", file=sys.stderr, flush=True)
        return False


def push_language_progress(
    iso3: str,
    *,
    agent_id: str = DEFAULT_AGENT_ID,
    api_base: str = API_BASE,
    token: str | None = None,
    **fields: Any,
) -> bool:
    """Push language status/metrics to rosetta_upsert_language with strict schema filtering."""
    args: dict[str, Any] = {"iso3": iso3.strip().lower()}
    for k, v in fields.items():
        if k in UPSERT_ALLOWED_KEYS and v is not None:
            args[k] = v
    try:
        mcp_call("rosetta_upsert_language", args, agent_id=agent_id, api_base=api_base, token=token)
        return True
    except Exception as exc:
        print(f"[hub-warn] push_language_progress({iso3}) failed: {exc}", file=sys.stderr, flush=True)
        return False


def log_trace(
    *,
    stage: str,
    action: str,
    summary: str,
    iso3: str | None = None,
    status: str = "ok",
    verses_delta: int | None = None,
    duration_ms: int | None = None,
    payload: dict[str, Any] | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    agent_id: str = DEFAULT_AGENT_ID,
    agent_name: str = DEFAULT_AGENT_NAME,
    session_id: str | None = None,
    cost_usd: float | None = None,
    api_base: str = API_BASE,
    token: str | None = None,
) -> bool:
    """Log an immutable execution trace (and optional sample translations inside payload) to R2+SQLite."""
    raw = {
        "stage": stage,
        "action": action,
        "summary": summary,
        "iso3": iso3.strip().lower() if iso3 else None,
        "status": status,
        "verses_delta": verses_delta,
        "duration_ms": duration_ms,
        "payload": payload,
        "model_id": model_id,
        "agent_id": agent_id,
        "agent_name": agent_name,
        "session_id": session_id,
        "cost_usd": cost_usd,
    }
    args = {k: v for k, v in raw.items() if k in LOG_TRACE_ALLOWED_KEYS and v is not None}
    try:
        mcp_call("rosetta_log_trace", args, agent_id=agent_id, api_base=api_base, token=token)
        return True
    except Exception as exc:
        print(f"[hub-warn] log_trace({iso3}, {stage}/{action}) failed: {exc}", file=sys.stderr, flush=True)
        return False


def _pick_existing_sister_pivot(candidates: list[str], macroarea: str = "", family_id: str = "") -> str:
    """Pick best available non-English pivot in data/pivots/, falling back cleanly."""
    clean = [str(c).strip() for c in candidates if str(c).strip()]
    for c in clean:
        if not c.startswith("eng") and (PIVOTS_DIR / f"{c}.txt").exists():
            return c
    if family_id == "indo1319" and (PIVOTS_DIR / "hin-hin2017.txt").exists():
        return "hin-hin2017"
    if (macroarea == "Africa" or family_id == "atla1278") and (PIVOTS_DIR / "swh-swhulb.txt").exists():
        return "swh-swhulb"
    if (macroarea == "Papunesia" or family_id == "aust1307") and (PIVOTS_DIR / "ind-indayt.txt").exists():
        return "ind-indayt"
    for c in clean:
        if (PIVOTS_DIR / f"{c}.txt").exists():
            return c
    return "eng-engULB"


def _pivot_labels(pivot_id: str) -> tuple[str, str]:
    prefix = pivot_id.split("-", 1)[0].lower()
    if prefix in SISTER_PIVOT_LABELS:
        return SISTER_PIVOT_LABELS[prefix]
    tag = prefix.upper()[:3] or "ENG"
    return (tag, tag)


def resolve_lang_meta(iso3: str) -> dict[str, Any]:
    """Resolve name, region, family, and available sister pivot for any ISO-639-3 code."""
    iso = iso3.strip().lower()
    cfg: dict[str, Any] = {}

    if PANEL_PATH.exists():
        panel = json.loads(PANEL_PATH.read_text(encoding="utf-8"))
        found = next((x for x in panel.get("languages", []) if str(x.get("iso3", "")).lower() == iso), None)
        if found:
            cfg = dict(found)

    manifest_path = ROOT / "data" / "languages" / iso / "seed_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    if not cfg:
        scored_path = CATALOGS / "aag_scored_candidates.json"
        if scored_path.exists():
            scored = json.loads(scored_path.read_text(encoding="utf-8"))
            for key in ("top_tier1", "top_tier2", "top_tier3"):
                for item in scored.get(key, []):
                    if str(item.get("iso3", "")).lower() == iso:
                        cfg = {
                            "iso3": iso,
                            "name": item.get("name") or manifest.get("name") or iso.upper(),
                            "glottocode": item.get("glottocode") or manifest.get("glottocode"),
                            "region": item.get("macroarea") or "Global",
                            "family": item.get("family_id") or "Unknown",
                            "primary_country": item.get("primary_country") or "Unknown",
                            "tier": 1 if "1" in str(item.get("tier", "")) else (2 if "2" in str(item.get("tier", "")) else 3),
                        }
                        break
                if cfg:
                    break

    if not cfg and (CATALOGS / "glottolog_languages.csv").exists():
        with (CATALOGS / "glottolog_languages.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if (r.get("ISO639P3code") or "").strip().lower() == iso:
                    cfg = {
                        "iso3": iso,
                        "name": r.get("Name") or manifest.get("name") or iso.upper(),
                        "glottocode": r.get("Glottocode") or manifest.get("glottocode"),
                        "region": r.get("Macroarea") or "Global",
                        "family": r.get("Family_ID") or "Unknown",
                        "primary_country": (r.get("Countries") or "Unknown").split(";")[0] or "Unknown",
                    }
                    break

    if not cfg:
        cfg = {
            "iso3": iso,
            "name": manifest.get("name") or iso.upper(),
            "glottocode": manifest.get("glottocode"),
            "region": "Global",
            "family": "Unknown",
            "primary_country": "Unknown",
        }

    manifest_pivots = list((manifest.get("sister_pivots_loaded") or {}).keys())
    panel_pivots = list(cfg.get("sister_pivots") or [])
    sister_pivot = _pick_existing_sister_pivot(
        manifest_pivots + panel_pivots,
        macroarea=str(cfg.get("region") or ""),
        family_id=str(cfg.get("family") or ""),
    )
    sister_name, sister_tag = _pivot_labels(sister_pivot)

    cfg["iso3"] = iso
    cfg.setdefault("name", iso.upper())
    cfg["sister_pivot"] = sister_pivot
    cfg["sister_name"] = sister_name
    cfg["sister_tag"] = sister_tag
    return cfg


def publish_grammar_dossier(
    iso3: str,
    lang_dir: Path | None = None,
    *,
    agent_id: str = DEFAULT_AGENT_ID,
    api_base: str = API_BASE,
    token: str | None = None,
) -> bool:
    """Publish living grammar_dossier.md + orthography/onomasticon profiles to ai.frontierrnd.com."""
    iso = iso3.strip().lower()
    ldir = lang_dir or (ROOT / "data" / "languages" / iso)
    grammar_path = ldir / "grammar_dossier.md"
    if not grammar_path.exists():
        return False
    meta = resolve_lang_meta(iso)
    ortho_path = ldir / "orthography_profile.json"
    ono_path = ldir / "onomasticon_profile.json"
    report_path = ldir / "data_utilization_report.json"

    summary_bits: list[str] = ["Updated living grammar & data-utilization synthesis"]
    if report_path.exists():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            c = rep.get("counts") or {}
            summary_bits.append(
                f"open_parallel={c.get('open_parallel_pairs', 0)}, open_lex={c.get('open_lexicon_entries', 0)}, "
                f"research_concepts={c.get('research_glossary_entries', 0)}, util={rep.get('utilization_pct', 0)}%"
            )
        except Exception:
            pass

    gram_args: dict[str, Any] = {
        "iso3": iso,
        "title": f"{meta['name']} ({iso}) Seed Grammar & Orthography Dossier",
        "summary": "; ".join(summary_bits),
        "markdown_body": grammar_path.read_text(encoding="utf-8"),
    }
    if ortho_path.exists():
        try:
            gram_args["orthography"] = json.loads(ortho_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    if ono_path.exists():
        try:
            ono_obj = json.loads(ono_path.read_text(encoding="utf-8"))
            gram_args["onomasticon"] = {
                k: ono_obj[k]
                for k in ("anchors_matched", "primary_convention", "secondary_convention", "system_ranking", "phonotactics")
                if k in ono_obj
            }
        except Exception:
            pass

    try:
        mcp_call("rosetta_publish_grammar", gram_args, agent_id=agent_id, api_base=api_base, token=token)
        return True
    except Exception as exc:
        print(f"[hub-warn] publish_grammar_dossier({iso}) failed: {exc}", file=sys.stderr, flush=True)
        return False

