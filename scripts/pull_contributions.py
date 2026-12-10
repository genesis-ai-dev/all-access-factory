#!/usr/bin/env python3
"""
Pull community compute contributions staged on https://ai.frontierrnd.com into
all-access-factory/runs/community_contributions/ for 7-layer QA, Char-4gram
non-cloning checks, and LoRA/Aquilla promotion.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "runs" / "community_contributions"


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "project-rosetta-puller/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="https://ai.frontierrnd.com")
    parser.add_argument("--iso", default=None, help="Optional ISO 639-3 filter")
    parser.add_argument("--status", default=None, help="Optional review_status filter (e.g. pending_qa, verified)")
    args = parser.parse_args()

    qs = ["limit=200"]
    if args.iso:
        qs.append(f"iso3={args.iso.lower()}")
    if args.status:
        qs.append(f"review_status={args.status}")

    listing = get_json(f"{args.api.rstrip('/')}/api/rosetta/contributions?{'&'.join(qs)}")
    items = listing.get("contributions", [])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in items:
        cid = item["contrib_id"]
        detail = get_json(f"{args.api.rstrip('/')}/api/rosetta/contributions/{cid}")
        grouped[(item["iso3"], item["kind"])].append(detail)

    for (iso3, kind), records in sorted(grouped.items()):
        iso_dir = OUT_DIR / iso3
        iso_dir.mkdir(parents=True, exist_ok=True)
        out_file = iso_dir / f"{kind}.jsonl"
        with out_file.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} {kind} contributions -> {out_file}")

    print(f"Total pulled: {len(items)} contributions.")


if __name__ == "__main__":
    main()
