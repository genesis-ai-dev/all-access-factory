#!/usr/bin/env python3
"""
Declarative Language Playbook, Content-Addressed Seed Pack Hashing, Model
Resolution, and Zero-Leakage Support-Pair Loader for Project Rosetta.

Solves four structural issues across all-access-factory:
  1. Declarative `data/languages/<iso>/playbook.json` so open agents (Neon,
     Claude, Codex, Qwen, community compute donors) update language strategy,
     dialects, loanwords, pivots, and base models as data rather than editing
     one-off Python scripts.
  2. Content-addressed `seed_pack_hash` over `(train.jsonl + lexicon.tsv +
     research_glossary.tsv + grammar_dossier.md + onomasticon_profile.json +
     playbook.json + community_briefs + base_model)` so enriching a language's
     data automatically invalidates stale drafts while preventing duplicate
     hub spam when nothing changed. (NEVER reads `splits/test.jsonl`.)
  3. Model resolver supporting swappable local GGUF engines (`qwen3-4b`,
     `qwen4-35b-a3b`, `ternary-bonsai-27b`, or explicit path).
  4. Universal `load_open_support_pairs(iso)` fallback (`seed_scripture.jsonl`
     -> `splits/train.jsonl` -> `seed_parallel.jsonl`) so OPUS-seeded languages
     (`mai`, `fuv`, `mui`) never crash 7-layer QA, repair, or shunt audits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_hub_client import resolve_lang_meta
from rosetta_prompt_engine import norm_nfc

DEFAULT_MODEL_ALIASES: dict[str, list[Path]] = {
    "qwen3-4b": [
        ROOT / "runs" / "mgh_pilot" / "checkpoints" / "qwen3_4b_q4_k_m.gguf",
        Path("/home/clear/frontierrnd/all-access-factory/runs/mgh_pilot/checkpoints/qwen3_4b_q4_k_m.gguf"),
    ],
    "qwen4-35b-a3b": [
        Path("/home/clear/models/qwen4-35b-a3b/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"),
    ],
    "qwen4": [
        Path("/home/clear/models/qwen4-35b-a3b/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"),
    ],
    "ternary-bonsai-27b": [
        Path("/home/clear/models/ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"),
    ],
}

DEFAULT_ALIASES_BY_ISO: dict[str, dict[str, Any]] = {
    "gju": {
        "aliases": ["Gojri", "Gujari", "Gujri", "Gujuri", "گوجری", "गोजरी"],
        "homonym_blocklist": ["khandeshi", "ahirani", "khn"],
        "dialects": ["western_ajk_hazara", "eastern_jk_himachal"],
        "scripts": ["Roman-Translit", "Arab-Nastaliq", "Deva"],
        "accepted_loanwords": ["migration", "research", "ngo", "national", "park", "mulk", "gunah"],
        "mtob_max_verses": 300,
    },
    "bjn": {
        "aliases": ["Banjar", "Banjarese", "Bahasa Banjar"],
        "homonym_blocklist": ["minangkabau", "min"],
        "dialects": ["banjar_kuala", "banjar_hulu"],
        "scripts": ["Latn"],
        "accepted_loanwords": [],
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_model_gguf(model_spec: str | None) -> Path:
    """Resolve a model alias, env override, or explicit path to a GGUF file."""
    spec = (model_spec or os.environ.get("ROSETTA_BASE_GGUF") or "qwen3-4b").strip()
    explicit = Path(spec).expanduser()
    if explicit.exists():
        return explicit

    key = spec.lower()
    if key in DEFAULT_MODEL_ALIASES:
        for cand in DEFAULT_MODEL_ALIASES[key]:
            if cand.exists():
                return cand
        return DEFAULT_MODEL_ALIASES[key][0]

    # Search known model directories by filename
    search_roots = [
        ROOT / "runs" / "mgh_pilot" / "checkpoints",
        Path("/home/clear/models"),
    ]
    for sr in search_roots:
        if sr.exists():
            for match in sr.rglob(spec):
                if match.is_file():
                    return match

    # Safe default
    return DEFAULT_MODEL_ALIASES["qwen3-4b"][0]


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_or_init_playbook(iso: str, *, save: bool = True) -> dict[str, Any]:
    """Load `data/languages/<iso>/playbook.json`, initializing missing fields cleanly."""
    iso = iso.strip().lower()
    lang_dir = ROOT / "data" / "languages" / iso
    pb_path = lang_dir / "playbook.json"
    existing = _read_json_safe(pb_path)

    meta = resolve_lang_meta(iso)
    ono = _read_json_safe(lang_dir / "onomasticon_profile.json")
    defaults = DEFAULT_ALIASES_BY_ISO.get(iso, {})

    pivots: list[str] = []
    if meta.get("sister_pivot"):
        pivots.append(str(meta["sister_pivot"]))
    if "eng-engULB" not in pivots:
        pivots.append("eng-engULB")

    playbook: dict[str, Any] = {
        "schema_version": 1,
        "iso3": iso,
        "name": existing.get("name") or meta.get("name") or iso.upper(),
        "aliases": existing.get("aliases") or defaults.get("aliases") or [meta.get("name") or iso.upper()],
        "homonym_blocklist": existing.get("homonym_blocklist") or defaults.get("homonym_blocklist") or [],
        "dialects": existing.get("dialects") or defaults.get("dialects") or [],
        "scripts": existing.get("scripts") or defaults.get("scripts") or [],
        "accepted_loanwords": existing.get("accepted_loanwords") or defaults.get("accepted_loanwords") or [],
        "onomasticon_convention": existing.get("onomasticon_convention") or ono.get("primary_convention") or "unknown",
        "pivots": existing.get("pivots") or pivots,
        "models": {
            "draft_gguf": (existing.get("models") or {}).get("draft_gguf") or "qwen3-4b",
            "orchestrated_predict_gguf": (existing.get("models") or {}).get("orchestrated_predict_gguf") or "qwen4-35b-a3b",
            "qlora_base_snap": (existing.get("models") or {}).get("qlora_base_snap"),
        },
        "strategy": {
            "qlora_threshold_pairs": int((existing.get("strategy") or {}).get("qlora_threshold_pairs") or 500),
            "mtob_max_verses": int(
                (existing.get("strategy") or {}).get("mtob_max_verses")
                or defaults.get("mtob_max_verses")
                or 300
            ),
            "enable_repair_v2": bool((existing.get("strategy") or {}).get("enable_repair_v2", True)),
            "max_repair_verses": int((existing.get("strategy") or {}).get("max_repair_verses") or 1500),
        },
        "community_briefs": existing.get("community_briefs") or [],
        "updated_at": existing.get("updated_at") or utc_now(),
    }

    # Preserve any custom agent-authored keys
    for k, v in existing.items():
        if k not in playbook:
            playbook[k] = v

    if save and lang_dir.exists() and not pb_path.exists():
        save_playbook(iso, playbook)

    return playbook


def save_playbook(iso: str, playbook: dict[str, Any]) -> Path:
    iso = iso.strip().lower()
    lang_dir = ROOT / "data" / "languages" / iso
    lang_dir.mkdir(parents=True, exist_ok=True)
    playbook["updated_at"] = utc_now()
    pb_path = lang_dir / "playbook.json"
    pb_path.write_text(json.dumps(playbook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return pb_path


def _file_sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_seed_pack_hash(iso: str, *, base_model: str | None = None) -> dict[str, Any]:
    """Compute a deterministic content hash over all open/training seed inputs.

    Strictly excludes `splits/test.jsonl` and `splits/dev.jsonl` (zero leakage).
    """
    iso = iso.strip().lower()
    lang_dir = ROOT / "data" / "languages" / iso
    pb = load_or_init_playbook(iso, save=False)
    model_id = (base_model or (pb.get("models") or {}).get("draft_gguf") or "qwen3-4b").strip()

    components: dict[str, str] = {"base_model": model_id}
    tracked_files = [
        ("train_jsonl", lang_dir / "splits" / "train.jsonl"),
        ("aquilla_human_train_jsonl", lang_dir / "aquilla_human_train.jsonl"),
        ("lexicon_tsv", lang_dir / "lexicon.tsv"),
        ("research_glossary_tsv", lang_dir / "reference_only" / "research_glossary.tsv"),
        ("grammar_dossier_md", lang_dir / "grammar_dossier.md"),
        ("onomasticon_json", lang_dir / "onomasticon_profile.json"),
    ]
    for label, p in tracked_files:
        digest = _file_sha256(p)
        if digest:
            components[label] = digest

    # Canonical playbook hash excluding mutable `updated_at`
    pb_stable = {k: v for k, v in pb.items() if k != "updated_at"}
    components["playbook_json"] = hashlib.sha256(
        json.dumps(pb_stable, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    briefs_dir = lang_dir / "community_briefs"
    if briefs_dir.exists():
        for bp in sorted(briefs_dir.glob("*.json")):
            digest = _file_sha256(bp)
            if digest:
                components[f"brief:{bp.name}"] = digest

    combined = hashlib.sha256(
        json.dumps(components, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return {
        "iso3": iso,
        "seed_pack_hash": combined[:16],
        "seed_pack_sha256": combined,
        "base_model": model_id,
        "components": components,
    }


def _read_pair_jsonl(path: Path, iso: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for idx, ln in enumerate(f):
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            src = norm_nfc(r.get("source_en") or r.get("en") or r.get("source") or "")
            tgt = norm_nfc(r.get("target") or r.get(iso) or r.get("tgt") or "")
            if not src or not tgt:
                continue
            out = dict(r)
            out["source_en"] = src
            out["target"] = tgt
            out[iso] = tgt
            if "source_sister" not in out:
                out["source_sister"] = norm_nfc(r.get("source_swh") or r.get("sister") or "")
            if not out.get("vref"):
                out["vref"] = f"PAIR_{idx + 1}"
            rows.append(out)
    return rows


def load_open_support_pairs(
    iso: str,
    *,
    min_pairs: int = 6,
) -> tuple[list[dict[str, Any]], str]:
    """Load Lane 1 open parallel support pairs with safe OPUS/train fallback.

    Order:
      1. `seed_scripture.jsonl` (when >= min_pairs)
      2. `splits/train.jsonl` (strict zero-leakage; handles OPUS-seeded langs like mai/fuv/mui)
      3. `seed_parallel.jsonl` (capped at 15,000 rows to stay fast)
      4. Combined non-empty union across available files
    """
    iso = iso.strip().lower()
    lang_dir = ROOT / "data" / "languages" / iso
    candidates = [
        ("seed_scripture.jsonl", lang_dir / "seed_scripture.jsonl"),
        ("splits/train.jsonl", lang_dir / "splits" / "train.jsonl"),
        ("seed_parallel.jsonl", lang_dir / "seed_parallel.jsonl"),
    ]
    best_rows: list[dict[str, Any]] = []
    best_src = "none"
    for label, path in candidates:
        rows = _read_pair_jsonl(path, iso)
        if len(rows) >= min_pairs:
            return rows[:15000], label
        if len(rows) > len(best_rows):
            best_rows = rows
            best_src = label
    return best_rows, best_src


def read_run_manifest(run_dir: Path) -> dict[str, Any]:
    return _read_json_safe(run_dir / "run_manifest.json")


def write_run_manifest_stage(
    run_dir: Path,
    stage: str,
    seed_pack_hash: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_run_manifest(run_dir)
    stages = dict(manifest.get("stages") or {})
    entry: dict[str, Any] = {
        "seed_pack_hash": seed_pack_hash,
        "at": utc_now(),
    }
    if extra:
        entry.update(extra)
    stages[stage] = entry
    manifest["stages"] = stages
    manifest["latest_seed_pack_hash"] = seed_pack_hash
    manifest["updated_at"] = utc_now()
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def stage_matches_hash(run_dir: Path, stage: str, seed_pack_hash: str) -> bool:
    manifest = read_run_manifest(run_dir)
    entry = (manifest.get("stages") or {}).get(stage)
    return bool(isinstance(entry, dict) and entry.get("seed_pack_hash") == seed_pack_hash)


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect or initialize declarative Rosetta language playbooks")
    ap.add_argument("--iso", default=None, help="Specific ISO 639-3 code (or omit with --init-all)")
    ap.add_argument("--init-all", action="store_true", help="Initialize playbook.json for all data/languages/* dirs")
    args = ap.parse_args()

    isos: list[str] = []
    if args.iso:
        isos = [args.iso.strip().lower()]
    elif args.init_all:
        langs_dir = ROOT / "data" / "languages"
        if langs_dir.exists():
            isos = sorted(d.name.lower() for d in langs_dir.iterdir() if d.is_dir() and len(d.name) == 3)
    else:
        ap.error("Provide --iso <iso3> or --init-all")

    for iso in isos:
        pb = load_or_init_playbook(iso, save=True)
        h = compute_seed_pack_hash(iso)
        pairs, src = load_open_support_pairs(iso)
        print(
            f"[{iso}] {pb['name']} | hash={h['seed_pack_hash']} | model={h['base_model']} | "
            f"support={len(pairs):,} ({src}) | pivots={pb['pivots']}"
        )


if __name__ == "__main__":
    main()
