#!/usr/bin/env python3
"""
Chapter Task Exporter & Human-Edit-Safe Aquilla Pusher for Anglish Bible.

Usage:
  1. Export undrafted chapters for cloud-model workflow drafting:
     python3 scripts/prepare_and_push_anglish.py --prepare-chapters --files "SBL Greek NT (grc_sbl)"
     (or --all-files to scale across all 26 NT files)

  2. Push drafted & QA-passed verses safely to Aquilla (never overwrites non-empty target cells):
     python3 scripts/prepare_and_push_anglish.py --push-drafted --jsonl runs/anglish_pilot/mrk_1pe_drafted.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import aquilla_mcp_push as amp
from anglish_qa_engine import AnglishQAEngine, GREEK_WORD_RE

PID = "3c4a6438-b27e-44a4-b2dc-07299554950c"
LANE_ID = "86c4e1d7"
ALL_NT_PATH = ROOT / "runs" / "anglish_pilot" / "all_nt_cells.json"
BSB_VREF_PATH = ROOT / "data" / "pivots" / "bsb_vref_map.json"
OUT_TASKS_PATH = ROOT / "runs" / "anglish_pilot" / "chapter_tasks.json"


def parse_book_chap(vref: str) -> tuple[str, int]:
    m = re.match(r"^([A-Z0-9]+)\s+(\d+):", (vref or "").strip().upper())
    if m:
        return m.group(1), int(m.group(2))
    return "UNK", 0


def fetch_live_terms(mcp: amp.AquillaMCPClient) -> list[dict[str, Any]]:
    terms: list[dict[str, Any]] = []
    cursor = None
    while True:
        args: dict[str, Any] = {"projectId": PID, "limit": 200}
        if cursor:
            args["cursor"] = cursor
        page = mcp.call_tool("list_terms", args)
        batch = page.get("terms") or page.get("data") or page.get("items") or []
        terms.extend(batch)
        cursor = page.get("nextCursor")
        if not cursor or not batch:
            break
    return [t for t in terms if t.get("status") == "active" and not t.get("deletedAt")]


def match_terms_for_greek(src_greek: str, compiled_terms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    src_words = {w.lower() for w in GREEK_WORD_RE.findall(src_greek)}
    src_lower = src_greek.lower()
    hits = []
    for ct in compiled_terms:
        matched = False
        if " " in ct["sourceTerm"]:
            matched = any(f in src_lower for f in ct["forms_lower"])
        else:
            matched = bool(src_words & ct["forms_lower"])
        if matched:
            hits.append({
                "sourceTerm": ct["sourceTerm"],
                "preferred": ct["preferred"],
                "admitted": ct["admitted"],
                "forbidden": ct["forbidden"],
            })
    return hits


def prepare_chapters(file_filter: list[str] | None, all_files: bool, out_tasks_path: Path = OUT_TASKS_PATH) -> None:
    if not ALL_NT_PATH.exists():
        raise FileNotFoundError(f"Missing {ALL_NT_PATH}")
    data = json.loads(ALL_NT_PATH.read_text(encoding="utf-8"))
    bsb = json.loads(BSB_VREF_PATH.read_text(encoding="utf-8")) if BSB_VREF_PATH.exists() else {}

    tok = amp.load_aquilla_token(require_org=True)
    mcp = amp.AquillaMCPClient(tok)
    live_terms = fetch_live_terms(mcp)
    qa = AnglishQAEngine(terms=live_terms)

    chapters: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    anchors_by_file: dict[str, list[dict[str, str]]] = defaultdict(list)
    global_validated_anchors: list[dict[str, str]] = []

    # Collect project-wide validated anchors first so empty books still match the exact Aquilla voice
    for f in data.get("files", []):
        for c in f.get("cells", []):
            tgt = (c.get("target") or "").strip()
            if tgt and c.get("validated") and len(global_validated_anchors) < 12:
                global_validated_anchors.append({
                    "vref": c["canonicalRef"],
                    "greek": c["source"],
                    "target": tgt,
                    "validated": True,
                })

    for f in data.get("files", []):
        fname = f["fileName"]
        fid = f["fileId"]
        if not all_files and file_filter and fname not in file_filter:
            continue
        for c in f.get("cells", []):
            tgt = (c.get("target") or "").strip()
            if tgt:
                if len(anchors_by_file[fname]) < 12:
                    anchors_by_file[fname].append({
                        "vref": c["canonicalRef"],
                        "greek": c["source"],
                        "target": tgt,
                        "validated": bool(c.get("validated")),
                    })
                continue
            if c.get("type") != "verse" or not (c.get("source") or "").strip():
                continue
            vref = c.get("canonicalRef") or ""
            book, chap = parse_book_chap(vref)
            matched = match_terms_for_greek(c["source"], qa.compiled_terms)
            chapters[(fid, fname, book, chap)].append({
                "cellId": c["cellId"],
                "vref": vref,
                "greek": c["source"],
                "bsb_en": bsb.get(vref.upper(), ""),
                "matched_terms": matched,
                "seq": c.get("sequenceIndex") or 0,
            })

    chapter_list = []
    for (fid, fname, book, chap), verses in sorted(chapters.items(), key=lambda x: (x[0][1], x[0][2], x[0][3])):
        verses.sort(key=lambda v: v["seq"])
        chap_terms: dict[str, dict[str, Any]] = {}
        for v in verses:
            for mt in v["matched_terms"]:
                chap_terms[mt["sourceTerm"]] = mt
        file_anchors = list(anchors_by_file.get(fname, []))
        if len(file_anchors) < 6:
            seen_v = {a["vref"] for a in file_anchors}
            for ga in global_validated_anchors:
                if ga["vref"] not in seen_v:
                    file_anchors.append(ga)
                    seen_v.add(ga["vref"])
                if len(file_anchors) >= 8:
                    break
        chapter_list.append({
            "fileId": fid,
            "fileName": fname,
            "book": book,
            "chapter": chap,
            "verse_count": len(verses),
            "anchors": file_anchors[:8],
            "chapter_terms": list(chap_terms.values()),
            "verses": verses,
        })

    out_tasks_path.parent.mkdir(parents=True, exist_ok=True)
    out_tasks_path.write_text(
        json.dumps({"projectId": PID, "laneId": LANE_ID, "chapters": chapter_list}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    total_v = sum(c["verse_count"] for c in chapter_list)
    print(f"[PREPARE] Wrote {len(chapter_list)} chapters ({total_v} undrafted verses) to {out_tasks_path}")


def push_drafted(jsonl_path: Path, batch_size: int = 150, dry_run: bool = False) -> None:
    records = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[PUSH] Loaded {len(records)} drafted verses from {jsonl_path}")

    tok = amp.load_aquilla_token(require_org=True)
    mcp = amp.AquillaMCPClient(tok)

    # Group by fileId and read live target cells to protect EVERY existing translation
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_file[r["fileId"]].append(r)

    commands: list[dict[str, Any]] = []
    skipped_existing = 0
    for fid, recs in by_file.items():
        live_nonempty: set[str] = set()
        cursor = None
        while True:
            args: dict[str, Any] = {"projectId": PID, "fileId": fid, "lane": LANE_ID, "limit": 500}
            if cursor:
                args["cursor"] = cursor
            page = mcp.call_tool("read_content", args)
            batch = page.get("data", page.get("cells", []))
            for c in batch:
                if c.get("side") == "target" and (c.get("value") or "").strip():
                    cid = c.get("cellId") or c.get("id")
                    if cid:
                        live_nonempty.add(cid)
            cursor = page.get("nextCursor")
            if not cursor or not batch:
                break

        for r in recs:
            cid = r["cellId"]
            val = (r.get("target") or "").strip()
            if not val:
                continue
            if cid in live_nonempty:
                skipped_existing += 1
                continue
            commands.append({
                "kind": "SetTranslation",
                "fileId": fid,
                "cellId": cid,
                "laneId": LANE_ID,
                "value": val,
                "externalAiDraft": {
                    "model": "Antigravity Cloud (Project Rosetta Anglish)",
                    "provider": "project-rosetta",
                },
            })

    print(f"[PUSH] Prepared {len(commands)} SetTranslation writes (skipped_existing_human={skipped_existing})")
    if dry_run or not commands:
        return

    committed = 0
    use_ext_ai = True
    for start in range(0, len(commands), batch_size):
        chunk = commands[start:start + batch_size]
        if not use_ext_ai:
            chunk = [{k: v for k, v in c.items() if k != "externalAiDraft"} for c in chunk]
        try:
            prep = mcp.call_tool("prepare_translations", {"projectId": PID, "commands": chunk})
        except Exception as exc:
            if "externalAiDraft" in str(exc) or "additional" in str(exc).lower():
                use_ext_ai = False
                stripped = [{k: v for k, v in c.items() if k != "externalAiDraft"} for c in chunk]
                prep = mcp.call_tool("prepare_translations", {"projectId": PID, "commands": stripped})
            else:
                raise
        cs_id = prep.get("changesetId")
        digest = prep.get("digest")
        if prep.get("mode") == "ask":
            raise RuntimeError(f"Ask mode triggered: {prep.get('approvalUrl')}")
        if not cs_id or not digest:
            raise RuntimeError(f"Unexpected prepare response: {prep}")
        conf = mcp.call_tool("confirm_changeset", {"projectId": PID, "changesetId": cs_id, "digest": digest})
        committed += len(chunk)
        print(f"  [COMMITTED] batch={start // batch_size + 1} writes={len(chunk)} cum={committed} status={conf.get('status')}")

    try:
        qual = mcp.call_tool("read_quality", {"projectId": PID, "lane": LANE_ID})
        print("\n=== LIVE AQUILLA QUALITY AFTER PUSH ===")
        print(json.dumps({k: qual.get(k) for k in ("projectId", "laneId", "projectHealth", "healthCellCount", "coverage", "fileCount") if isinstance(qual, dict)}, indent=2))
    except Exception as e:
        print(f"\nread_quality note (verses already committed): {str(e)[:250]}")
    try:
        tc = mcp.call_tool("read_term_consistency", {"projectId": PID, "lane": LANE_ID})
        print("TERM_CONSISTENCY:", json.dumps(tc, indent=2)[:1500])
    except Exception as e:
        print("read_term_consistency note:", str(e)[:250])


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare Anglish chapters & push drafted verses safely to Aquilla")
    ap.add_argument("--prepare-chapters", action="store_true")
    ap.add_argument("--files", nargs="*", default=["SBL Greek NT (grc_sbl)"])
    ap.add_argument("--all-files", action="store_true")
    ap.add_argument("--out-tasks", default=str(OUT_TASKS_PATH))
    ap.add_argument("--push-drafted", action="store_true")
    ap.add_argument("--jsonl", default=str(ROOT / "runs" / "anglish_pilot" / "mrk_1pe_drafted.jsonl"))
    ap.add_argument("--batch-size", type=int, default=150)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.prepare_chapters:
        prepare_chapters(args.files, args.all_files, Path(args.out_tasks))
    elif args.push_drafted:
        push_drafted(Path(args.jsonl), batch_size=args.batch_size, dry_run=args.dry_run)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
