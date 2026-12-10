#!/usr/bin/env python3
"""
Sync harvested Project Rosetta corpora & transformative outputs to Cloudflare R2
(https://ai.frontierrnd.com/api/rosetta/blob/...) with strict Guardrail #2 & #3 enforcement:

1. Zero Benchmark Leakage (Guardrail #2):
   NEVER uploads `splits/test.jsonl`, `splits/dev.jsonl`, or `test.jsonl`.
2. Two-Lane Storage (Guardrail #3):
   - Open Corpus (`rosetta/corpora/<iso3>/...`): publicly inspectable text/structured files
     (`<= max_file_mb`, default 10 MB) plus `corpus_index.json`.
   - Team Reference Vault (`rosetta/reference/<iso3>/...`): `reference_only/` files
     (e.g. All-Rights-Reserved dictionaries) uploaded for authenticated team-MCP access
     ONLY (blocked from public web/anonymous download via HTTP 403).
   - Pure transformative outputs (`research_grammar_notes.md`, `synthesis_manifest.json`)
     are mirrored to `rosetta/corpora/<iso3>/transformative/` for public transparency.
   - Large or binary media files (`> max_file_mb` or `.webm`, `.mp3`, `.zip`, `.pdf`, `.jpg`, etc.)
     are NOT uploaded in bulk; instead they are indexed in `corpus_index.json["linked_original_only"]`
     with canonical `original_url`, `license`, `sha256`, and `derived_structured_keys` pointing
     to the extracted open representations already in R2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_hub_client import API_BASE, load_team_token, mcp_call

TEXT_EXTS = {
    ".json",
    ".jsonl",
    ".md",
    ".txt",
    ".log",
    ".tsv",
    ".csv",
    ".srt",
    ".usfm",
    ".xml",
    ".html",
}

BINARY_OR_MEDIA_EXTS = {
    ".zip",
    ".pdf",
    ".webm",
    ".mp4",
    ".mp3",
    ".wav",
    ".ogg",
    ".m4a",
    ".amr",
    ".jpg",
    ".jpeg",
    ".png",
    ".djvu",
    ".tar",
    ".gz",
}

TRANSFORMATIVE_PUBLIC_NAMES = {
    "research_grammar_notes.md",
    "synthesis_manifest.json",
}

BLOCKED_FILENAMES = {".DS_Store", "Thumbs.db"}
BLOCKED_SUFFIXES = {".pyc", ".gguf", ".tmp"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_blocked_leakage_rel(rel_posix: str) -> bool:
    low = rel_posix.lower().lstrip("/")
    if low in ("splits/test.jsonl", "splits/dev.jsonl", "test.jsonl"):
        return True
    if low.endswith("/splits/test.jsonl") or low.endswith("/splits/dev.jsonl"):
        return True
    if "/__pycache__/" in f"/{low}/" or low.startswith("__pycache__/"):
        return True
    name = Path(low).name
    if name in BLOCKED_FILENAMES or any(low.endswith(s) for s in BLOCKED_SUFFIXES):
        return True
    return False


def _load_json_safe(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _guess_source_provenance(
    rel_posix: str,
    sources: list[dict[str, Any]],
) -> tuple[str | None, str | None]:
    low = rel_posix.lower()
    if low.startswith("raw/archive_org/"):
        for s in sources:
            if "archive" in str(s.get("channel") or "").lower() or "archive.org" in str(s.get("url") or "").lower():
                return (s.get("url"), s.get("license") or "Public Domain (Pre-1928)")
        parts = rel_posix.split("/")
        for part in parts:
            if part.startswith("in.ernet.dli."):
                item_id = part.split("_")[0]
                return (f"https://archive.org/details/{item_id}", "Public Domain (Pre-1928)")
        return ("https://archive.org", "Public Domain (Pre-1928)")

    if low.startswith("raw/commons/") or "openspeaks" in low:
        for s in sources:
            if "commons" in str(s.get("channel") or "").lower():
                return (s.get("url"), s.get("license") or "CC BY-SA 4.0")
        return ("https://commons.wikimedia.org", "CC BY-SA 4.0")

    if low.startswith("raw/hf_audio/") or "hf_mit_" in low:
        for s in sources:
            if "hugging face" in str(s.get("channel") or "").lower() and "audio" in str(s.get("modality") or "").lower():
                return (s.get("url"), s.get("license") or "MIT")
        return ("https://huggingface.co", "MIT")

    if low.startswith("raw/opus/"):
        return ("https://opus.nlpl.eu/", "OPUS / Open")

    if low.startswith("raw/door43/") or low.startswith("raw/en_obs/"):
        return ("https://git.door43.org/", "CC BY-SA 4.0")

    if low.startswith("reference_only/"):
        for s in sources:
            if "reference" in str(s.get("status") or "") or "copyright" in str(s.get("license") or "").lower():
                if "lexicon" in low and "lexicon" in str(s.get("id") or "").lower():
                    return (s.get("url"), s.get("license"))
                if "dict" in low and "dict" in str(s.get("id") or "").lower():
                    return (s.get("url"), s.get("license"))
        for s in sources:
            if s.get("url") and ("reference" in str(s.get("status") or "") or "cc by-nc" in str(s.get("license") or "").lower()):
                return (s.get("url"), s.get("license"))
        return (None, "Reference / Non-Redistributable")

    if "udhr" in low:
        return ("https://www.ohchr.org/en/universal-declaration-of-human-rights", "UN Public Domain")
    if "wiktionary" in low:
        return ("https://en.wiktionary.org", "CC BY-SA 4.0")
    if "ebible" in low or "seed_scripture" in low:
        return ("https://ebible.org", "CC BY-SA / Open")
    return (None, "Open / Research")


def _find_derived_structured_keys(
    rel_posix: str,
    iso: str,
    uploaded_open_keys: set[str],
) -> list[str]:
    low = rel_posix.lower()
    candidates: list[str] = []
    # Specific paired extractions (e.g. .webm -> .webm.en.srt; pages/leaf -> *_djvu.txt)
    srt_cand = f"rosetta/corpora/{iso}/{rel_posix}.en.srt"
    if srt_cand in uploaded_open_keys:
        candidates.append(srt_cand)

    if low.startswith("raw/archive_org/"):
        for k in sorted(uploaded_open_keys):
            if k.startswith(f"rosetta/corpora/{iso}/raw/archive_org/") and k.endswith(".txt"):
                candidates.append(k)
    elif low.startswith("raw/opus/"):
        for tail in ("seed_parallel.jsonl", "seed_monolingual.txt", "opus_purity_report.json"):
            k = f"rosetta/corpora/{iso}/{tail}"
            if k in uploaded_open_keys:
                candidates.append(k)
    elif low.startswith("raw/door43/"):
        for tail in ("seed_scripture.jsonl", "seed_parallel.jsonl", "lexicon.tsv"):
            k = f"rosetta/corpora/{iso}/{tail}"
            if k in uploaded_open_keys:
                candidates.append(k)

    for tail in ("seed_parallel.jsonl", "seed_scripture.jsonl", "lexicon.tsv", "grammar_dossier.md"):
        k = f"rosetta/corpora/{iso}/{tail}"
        if k in uploaded_open_keys and k not in candidates:
            candidates.append(k)
    return candidates[:8]


def plan_language_sync(
    iso3: str,
    *,
    lang_dir: Path | None = None,
    max_file_mb: float = 10.0,
) -> dict[str, Any]:
    """Build deterministic R2 upload & corpus_index.json plan without mutating network state."""
    iso = iso3.strip().lower()
    ldir = lang_dir or (ROOT / "data" / "languages" / iso)
    if not ldir.exists():
        raise FileNotFoundError(f"Language directory does not exist: {ldir}")

    max_bytes = int(max_file_mb * 1024 * 1024)
    inv_raw = _load_json_safe(ldir / "sources_inventory.json")
    sources: list[dict[str, Any]] = []
    if isinstance(inv_raw, dict):
        sources = [s for s in (inv_raw.get("sources") or []) if isinstance(s, dict)]
    elif isinstance(inv_raw, list):
        sources = [s for s in inv_raw if isinstance(s, dict)]

    uploads: list[dict[str, Any]] = []
    open_files_meta: list[dict[str, Any]] = []
    linked_only_raw: list[dict[str, Any]] = []
    reference_sources_meta: list[dict[str, Any]] = []
    skipped_blocked: list[str] = []

    all_files = sorted(p for p in ldir.rglob("*") if p.is_file())
    for p in all_files:
        rel_posix = p.relative_to(ldir).as_posix()
        if is_blocked_leakage_rel(rel_posix):
            skipped_blocked.append(rel_posix)
            continue

        ext = p.suffix.lower()
        size_bytes = p.stat().st_size
        file_sha = sha256_file(p)
        orig_url, lic = _guess_source_provenance(rel_posix, sources)

        if rel_posix.startswith("reference_only/"):
            sub_rel = rel_posix[len("reference_only/") :]
            ref_key = f"rosetta/reference/{iso}/{sub_rel}"
            public_mirror_key: str | None = None

            if ext in TEXT_EXTS and size_bytes <= max_bytes:
                uploads.append(
                    {
                        "path": p,
                        "r2_key": ref_key,
                        "lane": "reference_vault",
                        "sha256": file_sha,
                        "size_bytes": size_bytes,
                        "source_url": orig_url,
                        "license": lic or "Reference Only",
                    }
                )
                if p.name in TRANSFORMATIVE_PUBLIC_NAMES:
                    public_mirror_key = f"rosetta/corpora/{iso}/transformative/{p.name}"
                    uploads.append(
                        {
                            "path": p,
                            "r2_key": public_mirror_key,
                            "lane": "open_corpus",
                            "sha256": file_sha,
                            "size_bytes": size_bytes,
                            "source_url": orig_url,
                            "license": "CC0 1.0 (Transformative Linguistic Notes)",
                        }
                    )

            reference_sources_meta.append(
                {
                    "rel_path": rel_posix,
                    "lane": "reference_vault",
                    "size_bytes": size_bytes,
                    "sha256": file_sha,
                    "license": lic or "All Rights Reserved / Reference Only",
                    "original_url": orig_url,
                    "vault_r2_key_present": ext in TEXT_EXTS and size_bytes <= max_bytes,
                    "transformative_public_key": public_mirror_key,
                }
            )
            continue

        # Open corpus lane
        if ext in TEXT_EXTS and size_bytes <= max_bytes:
            open_key = f"rosetta/corpora/{iso}/{rel_posix}"
            uploads.append(
                {
                    "path": p,
                    "r2_key": open_key,
                    "lane": "open_corpus",
                    "sha256": file_sha,
                    "size_bytes": size_bytes,
                    "source_url": orig_url,
                    "license": lic or "Open / CC BY-SA",
                }
            )
            open_files_meta.append(
                {
                    "rel_path": rel_posix,
                    "r2_key": open_key,
                    "size_bytes": size_bytes,
                    "sha256": file_sha,
                    "original_url": orig_url,
                    "license": lic or "Open / CC BY-SA",
                }
            )
        else:
            reason = (
                "binary_or_media_artifact"
                if ext in BINARY_OR_MEDIA_EXTS or ext not in TEXT_EXTS
                else f"exceeds_{max_file_mb}mb_threshold"
            )
            linked_only_raw.append(
                {
                    "local_rel_path": rel_posix,
                    "size_bytes": size_bytes,
                    "sha256": file_sha,
                    "reason": reason,
                    "original_url": orig_url,
                    "license": lic,
                }
            )

    uploaded_open_keys = {u["r2_key"] for u in uploads if u["lane"] == "open_corpus"}
    linked_original_only = [
        {
            **item,
            "derived_structured_keys": _find_derived_structured_keys(
                item["local_rel_path"], iso, uploaded_open_keys
            ),
        }
        for item in linked_only_raw
    ]

    corpus_index = {
        "schema": "project-rosetta-corpus-index/v1",
        "iso3": iso,
        "generated_at": utc_now(),
        "policy": {
            "open_lane_prefix": f"rosetta/corpora/{iso}/",
            "reference_vault_prefix": f"rosetta/reference/{iso}/",
            "reference_vault_access": "team_mcp_only",
            "zero_leakage_excluded": sorted(set(skipped_blocked)),
        },
        "open_files": open_files_meta,
        "linked_original_only": linked_original_only,
        "reference_sources": reference_sources_meta,
        "sources_inventory_summary": [
            {
                "id": s.get("id"),
                "title": s.get("title"),
                "channel": s.get("channel"),
                "license": s.get("license"),
                "status": s.get("status"),
                "url": s.get("url"),
                "records": s.get("records", 0),
                "notes": s.get("notes"),
            }
            for s in sources
        ],
    }

    return {
        "iso3": iso,
        "lang_dir": ldir,
        "uploads": uploads,
        "corpus_index": corpus_index,
        "sources_inventory": sources,
        "skipped_blocked": skipped_blocked,
    }


def upload_blob_bytes(
    api_base: str,
    token: str,
    key: str,
    data: bytes,
    *,
    sha256: str,
    lane: str,
    source_url: str | None = None,
    license_str: str | None = None,
) -> dict[str, Any]:
    rel = key[len("rosetta/") :] if key.startswith("rosetta/") else key
    url = f"{api_base.rstrip('/')}/api/rosetta/blob/{rel}"
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Content-SHA256": sha256,
        "X-Rosetta-Lane": lane,
        "Content-Type": "application/octet-stream",
        "User-Agent": "project-rosetta-corpus-sync/1.0",
    }
    if source_url:
        headers["X-Rosetta-Source-Url"] = source_url[:500]
    if license_str:
        headers["X-Rosetta-License"] = license_str[:200]
    last_exc: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, data=data, method="PUT", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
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


def _map_inventory_status(raw_status: str, license_str: str | None) -> str:
    st = (raw_status or "").strip().lower()
    if st in ("verified", "verified_open"):
        return "verified"
    if st in ("quarantined", "quarantined_dialect", "rejected_dialect"):
        return "quarantined"
    if st == "reference_synthesized":
        return "reference_synthesized"
    if st in ("reference_research", "reference_only", "quarantined_license"):
        return "reference_only"
    if license_str and "copyright" in license_str.lower():
        return "reference_only"
    return "cataloged"


def sync_language(
    iso3: str,
    *,
    api_base: str = API_BASE,
    token: str | None = None,
    max_file_mb: float = 10.0,
    dry_run: bool = False,
    register_resources: bool = True,
    agent_id: str = "rosetta-corpus-sync",
) -> dict[str, Any]:
    iso = iso3.strip().lower()
    plan = plan_language_sync(iso, max_file_mb=max_file_mb)
    index_bytes = json.dumps(plan["corpus_index"], indent=2, ensure_ascii=False).encode("utf-8")
    index_sha = hashlib.sha256(index_bytes).hexdigest()
    index_key = f"rosetta/corpora/{iso}/corpus_index.json"

    if dry_run:
        return {
            "iso3": iso,
            "dry_run": True,
            "upload_count": len(plan["uploads"]) + 1,
            "open_files": len(plan["corpus_index"]["open_files"]),
            "linked_original_only": len(plan["corpus_index"]["linked_original_only"]),
            "reference_sources": len(plan["corpus_index"]["reference_sources"]),
            "skipped_blocked": len(plan["skipped_blocked"]),
        }

    tok = token or load_team_token()
    if not tok:
        raise RuntimeError("No Project Rosetta team/admin token found in env or ~/.config/project-rosetta/")

    uploaded = 0
    total_bytes = 0
    for item in plan["uploads"]:
        data = Path(item["path"]).read_bytes()
        upload_blob_bytes(
            api_base,
            tok,
            item["r2_key"],
            data,
            sha256=item["sha256"],
            lane=item["lane"],
            source_url=item.get("source_url"),
            license_str=item.get("license"),
        )
        uploaded += 1
        total_bytes += len(data)

    upload_blob_bytes(
        api_base,
        tok,
        index_key,
        index_bytes,
        sha256=index_sha,
        lane="open_corpus",
        license_str="CC0 1.0 (Corpus Provenance Index)",
    )
    uploaded += 1
    total_bytes += len(index_bytes)

    if register_resources:
        open_keys = {f["r2_key"] for f in plan["corpus_index"]["open_files"]}
        # Register master corpus index resource
        mcp_call(
            "rosetta_publish_resource",
            {
                "id": f"res_{iso}_corpus_index",
                "iso3": iso,
                "source_layer": "corpus_index",
                "title": f"{iso.upper()} Cloud Corpus Index & Provenance Manifest",
                "license": "Mixed (Open Corpus + Linked Originals + Team Reference Vault)",
                "record_count": (
                    len(plan["corpus_index"]["open_files"])
                    + len(plan["corpus_index"]["linked_original_only"])
                    + len(plan["corpus_index"]["reference_sources"])
                ),
                "status": "verified",
                "r2_key": index_key,
                "sha256": index_sha,
                "notes": (
                    f"{len(plan['corpus_index']['open_files'])} open files in R2, "
                    f"{len(plan['corpus_index']['linked_original_only'])} large/binary originals linked with derived structured keys, "
                    f"{len(plan['corpus_index']['reference_sources'])} team-vault reference entries."
                ),
            },
            agent_id=agent_id,
            api_base=api_base,
            token=tok,
        )

        # Update core seed resources with real R2 keys when present
        seed_scripture_key = f"rosetta/corpora/{iso}/seed_scripture.jsonl"
        if seed_scripture_key in open_keys:
            match = next(f for f in plan["corpus_index"]["open_files"] if f["r2_key"] == seed_scripture_key)
            scrip_count = sum(
                1
                for ln in (plan["lang_dir"] / "seed_scripture.jsonl").open("r", encoding="utf-8", errors="replace")
                if ln.strip()
            )
            mcp_call(
                "rosetta_publish_resource",
                {
                    "id": f"res_{iso}_scripture",
                    "iso3": iso,
                    "source_layer": "scripture",
                    "title": f"{iso.upper()} Open Scripture Seed",
                    "url": match.get("original_url") or "https://ebible.org",
                    "license": match.get("license") or "CC BY-SA / Open",
                    "record_count": scrip_count,
                    "status": "verified",
                    "r2_key": seed_scripture_key,
                    "sha256": match["sha256"],
                },
                agent_id=agent_id,
                api_base=api_base,
                token=tok,
            )

        lex_key = f"rosetta/corpora/{iso}/lexicon.tsv"
        if lex_key in open_keys:
            match = next(f for f in plan["corpus_index"]["open_files"] if f["r2_key"] == lex_key)
            lex_lines = max(0, sum(1 for _ in (plan["lang_dir"] / "lexicon.tsv").open("r", encoding="utf-8", errors="replace")) - 1)
            mcp_call(
                "rosetta_publish_resource",
                {
                    "id": f"res_{iso}_lexicon",
                    "iso3": iso,
                    "source_layer": "lexicon",
                    "title": f"{iso.upper()} Bilingual Lexicon (TSV)",
                    "license": "CC BY-SA / Open",
                    "record_count": lex_lines,
                    "status": "verified",
                    "r2_key": lex_key,
                    "sha256": match["sha256"],
                },
                agent_id=agent_id,
                api_base=api_base,
                token=tok,
            )

        transformative_notes_key = f"rosetta/corpora/{iso}/transformative/research_grammar_notes.md"
        for src in plan["sources_inventory"]:
            sid = str(src.get("id") or "").strip()
            if not sid:
                continue
            mapped_status = _map_inventory_status(str(src.get("status") or ""), src.get("license"))
            res_id = sid if sid.startswith("res_") else f"res_{iso}_{sid}"[:64]
            res_r2: str | None = None
            if mapped_status == "reference_synthesized" and transformative_notes_key in open_keys:
                res_r2 = transformative_notes_key
            elif mapped_status == "verified":
                res_r2 = index_key
            args_pub: dict[str, Any] = {
                "id": res_id,
                "iso3": iso,
                "source_layer": str(src.get("modality") or src.get("channel") or "corpus").lower().replace(" ", "_")[:40],
                "title": str(src.get("title") or sid),
                "url": src.get("url"),
                "license": src.get("license"),
                "record_count": int(src.get("records") or 0),
                "status": mapped_status,
                "notes": src.get("notes"),
            }
            if res_r2:
                args_pub["r2_key"] = res_r2
            args_pub = {k: v for k, v in args_pub.items() if v is not None}
            mcp_call(
                "rosetta_publish_resource",
                args_pub,
                agent_id=agent_id,
                api_base=api_base,
                token=tok,
            )

    return {
        "iso3": iso,
        "dry_run": False,
        "uploaded_files": uploaded,
        "uploaded_bytes": total_bytes,
        "index_key": index_key,
        "open_files": len(plan["corpus_index"]["open_files"]),
        "linked_original_only": len(plan["corpus_index"]["linked_original_only"]),
        "reference_sources": len(plan["corpus_index"]["reference_sources"]),
        "skipped_blocked": len(plan["skipped_blocked"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Sync local harvested Rosetta corpora to R2 (two-lane + zero-leakage)")
    ap.add_argument("--iso", action="append", default=[], help="ISO 639-3 code (repeatable)")
    ap.add_argument("--all", action="store_true", help="Sync all directories under data/languages/")
    ap.add_argument("--api-base", default=API_BASE)
    ap.add_argument("--token", default=None)
    ap.add_argument("--max-file-mb", type=float, default=10.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-resources", action="store_true")
    args = ap.parse_args()

    isos: list[str] = [x.strip().lower() for x in args.iso if x.strip()]
    if args.all:
        langs_dir = ROOT / "data" / "languages"
        if langs_dir.exists():
            for d in sorted(langs_dir.iterdir()):
                if d.is_dir() and d.name not in isos:
                    isos.append(d.name.lower())

    if not isos:
        raise SystemExit("Pass --iso <iso3> or --all.")

    results = []
    for iso in isos:
        res = sync_language(
            iso,
            api_base=args.api_base,
            token=args.token,
            max_file_mb=args.max_file_mb,
            dry_run=args.dry_run,
            register_resources=not args.skip_resources,
        )
        results.append(res)
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
