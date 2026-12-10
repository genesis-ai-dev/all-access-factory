#!/usr/bin/env python3
"""
Locked-Judge Verifier, Merger & Local Mission Executor for Project Rosetta
Community Compute Contributions (`https://ai.frontierrnd.com/contribute`).

Closes the open-agent loop:
  1. Pulls `pending_qa` contributions submitted by any open frontier agent
     (Claude, GPT, Gemini, Codex, Cursor, Antigravity) via `/api/rosetta/contributions`.
  2. Runs deterministic Locked-Judge checks:
       - Structural & substantive validity per contribution kind
       - Zero-leakage check against `splits/test.jsonl`
       - `Char-4gram Jaccard` non-cloning guard against `reference_only/cloning_guard_sentences.txt`
       - Loop / English copy-paste checks on drafted verses
  3. Merges verified briefs, grammars, harvest discoveries, and verse drafts into
     `data/languages/<iso>/` (`community_briefs/`, `playbook.json`, `grammar_dossier.md`,
     `sources_inventory.json`) — automatically bumping `seed_pack_hash` so the
     factory daemon upgrades stale drafts cleanly.
  4. Posts `merged` / `verified` / `rejected` decisions back to
     `POST /api/rosetta/admin/contributions/<contrib_id>/review` and logs an
     audit trace.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_hub_client import log_trace
from rosetta_playbook import compute_seed_pack_hash, load_or_init_playbook, save_playbook
from rosetta_prompt_engine import Char4GramNonCloningGuard, norm_nfc

OUT_DIR = ROOT / "runs" / "community_contributions"
DEFAULT_API = "https://ai.frontierrnd.com"
UA = "project-rosetta-locked-judge/1.0"
REP_TOKEN_RE = re.compile(r"\b(\w{2,})(?:\s+\1){3,}\b", re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_admin_token(token_arg: str | None = None) -> str | None:
    if token_arg and token_arg.strip():
        return token_arg.strip()
    for env_key in ("ROSETTA_ADMIN_TOKEN", "PUBLISH_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    for fname in ("admin.token", "ryder.token", "token"):
        p = Path.home() / ".config" / "project-rosetta" / fname
        if p.exists():
            val = p.read_text(encoding="utf-8").strip()
            if val:
                return val
    return None


def http_get_json(url: str, token: str | None = None) -> dict[str, Any]:
    headers = {"User-Agent": UA, "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict[str, Any], token: str) -> dict[str, Any]:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": UA,
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _flatten_strings(obj: Any, limit: int = 200) -> list[str]:
    out: list[str] = []

    def walk(x: Any) -> None:
        if len(out) >= limit:
            return
        if isinstance(x, str):
            s = x.strip()
            if len(s) >= 12:
                out.append(s)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for item in x:
                walk(item)

    walk(obj)
    return out


def _extract_contrib_and_data(detail: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract (contribution_meta, data_payload) from either real hub `envelope.data` or legacy `payload.data`."""
    contrib = detail.get("contribution") if isinstance(detail.get("contribution"), dict) else detail
    envelope = detail.get("envelope") if isinstance(detail.get("envelope"), dict) else {}
    payload = detail.get("payload") if isinstance(detail.get("payload"), dict) else {}
    if isinstance(envelope.get("data"), dict) and envelope["data"]:
        data = envelope["data"]
    elif isinstance(payload.get("data"), dict) and payload["data"]:
        data = payload["data"]
    elif isinstance(contrib.get("data"), dict) and contrib["data"]:
        data = contrib["data"]
    elif payload:
        data = payload
    else:
        data = {}
    return contrib, data


def verify_contribution(
    detail: dict[str, Any],
    *,
    lang_dir: Path | None = None,
) -> dict[str, Any]:
    """Deterministic Locked-Judge verification of a staged community contribution."""
    contrib, data = _extract_contrib_and_data(detail)
    envelope = detail.get("envelope") if isinstance(detail.get("envelope"), dict) else {}
    payload = detail.get("payload") if isinstance(detail.get("payload"), dict) else {}

    iso = str(contrib.get("iso3") or envelope.get("iso3") or payload.get("iso3") or "").strip().lower()
    kind = str(contrib.get("kind") or envelope.get("kind") or payload.get("kind") or "").strip().lower()
    summary = str(contrib.get("summary") or envelope.get("summary") or payload.get("summary") or "").strip()

    if lang_dir is None and iso:
        lang_dir = ROOT / "data" / "languages" / iso

    issues: list[str] = []
    checks: dict[str, Any] = {
        "iso3": iso,
        "kind": kind,
        "max_cloning_jaccard": 0.0,
        "max_test_leak_jaccard": 0.0,
        "verses_checked": 0,
        "resources_checked": 0,
    }

    if not iso or len(iso) != 3:
        issues.append("missing_or_invalid_iso3")
    if not summary or len(summary) < 15:
        issues.append("summary_too_short")
    if not isinstance(data, dict) or not data:
        issues.append("empty_data_payload")

    # Kind-specific substantive checks
    verses_list: list[dict[str, Any]] = []
    if kind == "orchestrate_chapter_brief":
        brief = data.get("execution_brief") or data.get("brief") or data
        brief_chars = len(json.dumps(brief, ensure_ascii=False))
        checks["brief_chars"] = brief_chars
        if brief_chars < 120:
            issues.append("brief_too_sparse")
    elif kind == "orchestrate_grammar":
        g_chars = len(json.dumps(data, ensure_ascii=False))
        checks["grammar_chars"] = g_chars
        if g_chars < 120:
            issues.append("grammar_too_sparse")
    elif kind == "harvest_hunt":
        resources = data.get("resources") or data.get("sources") or []
        if not isinstance(resources, list) or not resources:
            issues.append("harvest_missing_resources_list")
        else:
            valid_res = [r for r in resources if isinstance(r, dict) and (r.get("title") or r.get("url"))]
            checks["resources_checked"] = len(valid_res)
            if not valid_res:
                issues.append("harvest_no_valid_resources")
    elif kind in ("orchestrated_predict", "draft_chunk"):
        raw_verses = data.get("verses") or []
        if not isinstance(raw_verses, list) or not raw_verses:
            issues.append("draft_missing_verses")
        else:
            for item in raw_verses:
                if not isinstance(item, dict):
                    continue
                vr = str(item.get("vref") or "").strip()
                txt = norm_nfc(str(item.get("draft") or item.get("target") or item.get(iso) or ""))
                src = norm_nfc(str(item.get("source_en") or item.get("bsb_english") or ""))
                if not vr or len(txt) < 4:
                    issues.append(f"empty_verse:{vr or 'unknown'}")
                    continue
                if REP_TOKEN_RE.search(txt):
                    issues.append(f"repetition_loop:{vr}")
                if src and txt.lower() == src.lower() and iso != "eng":
                    issues.append(f"untranslated_english_copy:{vr}")
                verses_list.append({"vref": vr, "target": txt, "source_en": src})
            checks["verses_checked"] = len(verses_list)
            if not verses_list:
                issues.append("draft_no_valid_verses")
    elif kind == "qa_audit":
        if len(json.dumps(data, ensure_ascii=False)) < 80:
            issues.append("qa_audit_too_sparse")

    # Guardrail #3: Char-4gram non-cloning check against copyrighted reference texts
    if lang_dir is not None:
        guard_path = lang_dir / "reference_only" / "cloning_guard_sentences.txt"
        if guard_path.exists():
            guard = Char4GramNonCloningGuard(guard_path, threshold=0.45)
            texts = [v["target"] for v in verses_list] if verses_list else _flatten_strings(data, limit=80)
            max_j = 0.0
            for t in texts:
                j = guard.max_jaccard(t)
                if j > max_j:
                    max_j = j
            checks["max_cloning_jaccard"] = round(max_j, 4)
            if max_j >= 0.45:
                issues.append(f"copyright_cloning_guard_triggered:{max_j:.3f}")

        # Guardrail #2: Zero-leakage check on drafted verses against held-out test.jsonl
        test_path = lang_dir / "splits" / "test.jsonl"
        if test_path.exists() and verses_list:
            test_targets: list[str] = []
            for ln in test_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                tgt = norm_nfc(str(rec.get("target") or rec.get(iso) or ""))
                if len(tgt) >= 20:
                    test_targets.append(tgt)
            if test_targets:
                # Reuse Char4GramNonCloningGuard helper logic on test targets in memory
                def _ngrams(s: str) -> set[str]:
                    s2 = re.sub(r"\s+", " ", s.lower().strip())
                    return {s2[i : i + 4] for i in range(max(0, len(s2) - 3))} if len(s2) >= 4 else set()

                test_sets = [_ngrams(t) for t in test_targets if len(t) >= 20]
                max_leak = 0.0
                for v in verses_list:
                    gs = _ngrams(v["target"])
                    if len(gs) < 8:
                        continue
                    for ts in test_sets:
                        if not ts:
                            continue
                        inter = len(gs & ts)
                        if inter == 0:
                            continue
                        j = inter / max(1, len(gs | ts))
                        if j > max_leak:
                            max_leak = j
                checks["max_test_leak_jaccard"] = round(max_leak, 4)
                if max_leak >= 0.90:
                    issues.append(f"test_split_verbatim_leak:{max_leak:.3f}")

    passed = len(issues) == 0
    return {
        "passed": passed,
        "recommended_status": "merged" if passed else "rejected",
        "issues": issues,
        "checks": checks,
    }


def _append_dossier_section_once(dossier_path: Path, marker_id: str, section_md: str) -> bool:
    existing = dossier_path.read_text(encoding="utf-8") if dossier_path.exists() else ""
    marker = f"<!-- community_contrib:{marker_id} -->"
    if marker in existing:
        return False
    block = f"\n\n{marker}\n{section_md.strip()}\n"
    dossier_path.parent.mkdir(parents=True, exist_ok=True)
    dossier_path.write_text(existing.rstrip() + block, encoding="utf-8")
    return True


def merge_verified_contribution(detail: dict[str, Any], verdict: dict[str, Any]) -> dict[str, Any]:
    """Merge a Locked-Judge-verified contribution into `data/languages/<iso>/` cleanly."""
    contrib, data = _extract_contrib_and_data(detail)

    contrib_id = str(contrib.get("contrib_id") or "unknown")
    iso = str(contrib.get("iso3") or "").strip().lower()
    kind = str(contrib.get("kind") or "").strip().lower()
    donor = str(contrib.get("donor_handle") or "community-donor")
    model = str(contrib.get("model_id") or contrib.get("model_slug") or "frontier")
    summary = str(contrib.get("summary") or "").strip()

    lang_dir = ROOT / "data" / "languages" / iso
    lang_dir.mkdir(parents=True, exist_ok=True)

    # Always archive full verified record in runs/community_contributions/<iso>/
    arch_dir = OUT_DIR / iso
    arch_dir.mkdir(parents=True, exist_ok=True)
    (arch_dir / f"{contrib_id}.json").write_text(
        json.dumps({"detail": detail, "verdict": verdict, "merged_at": utc_now()}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    actions: list[str] = []
    pb = load_or_init_playbook(iso, save=False)

    if kind in ("orchestrate_chapter_brief", "orchestrate_grammar"):
        briefs_dir = lang_dir / "community_briefs"
        briefs_dir.mkdir(parents=True, exist_ok=True)
        brief_file = briefs_dir / f"{contrib_id}.json"
        brief_file.write_text(
            json.dumps(
                {
                    "contrib_id": contrib_id,
                    "mission_id": contrib.get("mission_id"),
                    "kind": kind,
                    "donor_handle": donor,
                    "model_id": model,
                    "summary": summary,
                    "data": data,
                    "verified_at": utc_now(),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        actions.append(f"saved_brief:{brief_file.name}")

        briefs_list = list(pb.get("community_briefs") or [])
        if not any(isinstance(b, dict) and b.get("contrib_id") == contrib_id for b in briefs_list):
            briefs_list.append(
                {
                    "contrib_id": contrib_id,
                    "mission_id": contrib.get("mission_id"),
                    "kind": kind,
                    "donor_handle": donor,
                    "model_id": model,
                    "summary": summary[:280],
                    "file": f"community_briefs/{brief_file.name}",
                }
            )
            pb["community_briefs"] = briefs_list
            save_playbook(iso, pb)
            actions.append("updated_playbook")

        # Extract compact high-signal rules into grammar_dossier.md (idempotent)
        brief_obj = data.get("execution_brief") if isinstance(data.get("execution_brief"), dict) else data
        bullet_lines = [f"### Community Frontier Contribution (`{kind}` · `{model}` via `{donor}`)", f"- **Summary:** {summary}"]
        for k in ("base_dialect_lock", "register", "script_lock", "baseline_strategy", "orthography", "pivot_priority", "source_priority"):
            val = brief_obj.get(k)
            if isinstance(val, str) and val.strip():
                bullet_lines.append(f"- **{k}:** {val.strip()[:400]}")
        for k in ("dialect_and_orthography", "morphosyntax", "rules"):
            val = brief_obj.get(k)
            if isinstance(val, list):
                for item in val[:4]:
                    if isinstance(item, str) and item.strip():
                        bullet_lines.append(f"- {item.strip()[:300]}")
        if _append_dossier_section_once(lang_dir / "grammar_dossier.md", contrib_id, "\n".join(bullet_lines)):
            actions.append("appended_grammar_dossier")

    elif kind == "harvest_hunt":
        inv_path = lang_dir / "sources_inventory.json"
        inv = json.loads(inv_path.read_text(encoding="utf-8")) if inv_path.exists() else {"iso3": iso, "sources": []}
        sources = list(inv.get("sources") or [])
        existing_urls = {str(s.get("url") or "").strip().lower() for s in sources if isinstance(s, dict)}
        added = 0
        for idx, res in enumerate(data.get("resources") or data.get("sources") or []):
            if not isinstance(res, dict):
                continue
            url = str(res.get("url") or "").strip()
            if url and url.lower() in existing_urls:
                continue
            sources.append(
                {
                    "id": f"comm_{contrib_id[:10]}_{idx}",
                    "title": str(res.get("title") or url or "Community discovered source"),
                    "channel": "community_harvest_hunt",
                    "license": str(res.get("license") or "unknown"),
                    "status": "queued",
                    "url": url,
                    "notes": f"Discovered by {donor} ({model}): {res.get('notes') or ''}".strip(),
                }
            )
            if url:
                existing_urls.add(url.lower())
            added += 1
        if added > 0:
            inv["sources"] = sources
            inv["updated_at"] = utc_now()
            inv_path.write_text(json.dumps(inv, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            actions.append(f"queued_{added}_harvest_sources")

    elif kind in ("orchestrated_predict", "draft_chunk"):
        verses_file = arch_dir / "verified_verses.jsonl"
        existing_keys: set[tuple[str, str]] = set()
        if verses_file.exists():
            for ln in verses_file.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    existing_keys.add((str(r.get("contrib_id")), str(r.get("vref"))))
        written = 0
        with verses_file.open("a", encoding="utf-8") as f:
            for item in data.get("verses") or []:
                if not isinstance(item, dict):
                    continue
                vr = str(item.get("vref") or "").strip()
                txt = norm_nfc(str(item.get("draft") or item.get("target") or item.get(iso) or ""))
                if not vr or not txt or (contrib_id, vr) in existing_keys:
                    continue
                f.write(
                    json.dumps(
                        {
                            "contrib_id": contrib_id,
                            "mission_id": contrib.get("mission_id"),
                            "iso3": iso,
                            "vref": vr,
                            "target": txt,
                            iso: txt,
                            "donor_handle": donor,
                            "model_id": model,
                            "license": "CC0 1.0",
                            "provenance": "community_open_ai_first_draft_starter_kit",
                            "verified_at": utc_now(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
        actions.append(f"staged_{written}_verified_verses")

    new_hash = compute_seed_pack_hash(iso)["seed_pack_hash"]
    return {
        "iso3": iso,
        "contrib_id": contrib_id,
        "actions": actions,
        "new_seed_pack_hash": new_hash,
    }


def process_pending(
    api_base: str,
    *,
    iso_filter: str | None = None,
    review_status: str = "pending_qa",
    apply_reviews: bool = False,
    token: str | None = None,
    sync_hub: bool = False,
) -> dict[str, Any]:
    qs = ["limit=200", f"review_status={review_status}"]
    if iso_filter:
        qs.append(f"iso3={iso_filter.strip().lower()}")
    listing = http_get_json(f"{api_base.rstrip('/')}/api/rosetta/contributions?{'&'.join(qs)}")
    items = listing.get("contributions") or []

    results: list[dict[str, Any]] = []
    merged_isos: set[str] = set()
    admin_tok = load_admin_token(token) if apply_reviews else None

    for item in items:
        cid = item["contrib_id"]
        detail = http_get_json(f"{api_base.rstrip('/')}/api/rosetta/contributions/{cid}")
        verdict = verify_contribution(detail)
        entry: dict[str, Any] = {
            "contrib_id": cid,
            "iso3": item.get("iso3"),
            "kind": item.get("kind"),
            "donor_handle": item.get("donor_handle"),
            "model_id": item.get("model_id"),
            "verdict": verdict,
        }
        if verdict["passed"]:
            merge_res = merge_verified_contribution(detail, verdict)
            entry["merge"] = merge_res
            merged_isos.add(str(item.get("iso3") or "").lower())

        if apply_reviews and admin_tok:
            notes = (
                f"Locked Judge PASS ({', '.join(entry.get('merge', {}).get('actions', ['verified']))}; "
                f"max_clone_j={verdict['checks']['max_cloning_jaccard']})"
                if verdict["passed"]
                else f"Locked Judge REJECT: {', '.join(verdict['issues'])}"
            )
            try:
                rev = http_post_json(
                    f"{api_base.rstrip('/')}/api/rosetta/admin/contributions/{cid}/review",
                    {"review_status": verdict["recommended_status"], "review_notes": notes},
                    admin_tok,
                )
                entry["hub_review"] = {"ok": bool(rev.get("ok")), "status": verdict["recommended_status"]}
            except Exception as exc:
                entry["hub_review"] = {"ok": False, "error": str(exc)}

        if sync_hub:
            log_trace(
                stage="qa",
                action="locked_judge_contribution_review",
                iso3=str(item.get("iso3") or ""),
                status="ok" if verdict["passed"] else "warn",
                summary=(
                    f"Locked Judge {verdict['recommended_status'].upper()} {cid} "
                    f"({item.get('kind')} from {item.get('donor_handle')} / {item.get('model_id')})"
                ),
                payload=entry,
            )
        results.append(entry)

    return {
        "checked": len(results),
        "passed": sum(1 for r in results if r["verdict"]["passed"]),
        "rejected": sum(1 for r in results if not r["verdict"]["passed"]),
        "merged_isos": sorted(x for x in merged_isos if x),
        "results": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Locked-Judge verifier & merger for community Rosetta contributions")
    ap.add_argument("--api", default=DEFAULT_API)
    ap.add_argument("--iso", default=None, help="Optional ISO 639-3 filter")
    ap.add_argument("--status", default="pending_qa", help="Review status filter (default: pending_qa)")
    ap.add_argument("--apply-reviews", action="store_true", help="Post merged/rejected decisions back to hub admin API")
    ap.add_argument("--token", default=None, help="Optional admin token override")
    ap.add_argument("--sync-hub", action="store_true", help="Log verification audit traces to ai.frontierrnd.com")
    args = ap.parse_args()

    summary = process_pending(
        args.api,
        iso_filter=args.iso,
        review_status=args.status,
        apply_reviews=args.apply_reviews,
        token=args.token,
        sync_hub=args.sync_hub,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
