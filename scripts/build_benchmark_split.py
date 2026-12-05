#!/usr/bin/env python3
"""Build strict zero-leakage train/dev/test splits for a harvested Language Seed Pack.

- For Scripture pairs: splits strictly by WHOLE CHAPTER (never verse-level random split!),
  preventing adjacent-verse leakage.
- For general parallel pairs (OPUS): splits deterministically by SHA-256 hash of source text
  after deduplication so train/dev/test have zero overlapping source strings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def stable_bucket(key: str) -> float:
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", required=True)
    args = ap.parse_args()

    iso = args.iso.strip().lower()
    lang_dir = ROOT / "data" / "languages" / iso
    par_path = lang_dir / "seed_parallel.jsonl"
    if not par_path.exists():
        raise SystemExit(f"Missing {par_path}; run harvest_language.py --iso {iso} first.")

    rows = [json.loads(ln) for ln in par_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scripture_by_chap: dict[str, list[dict[str, Any]]] = defaultdict(list)
    general_rows: list[dict[str, Any]] = []

    for r in rows:
        if r.get("domain") == "scripture" and r.get("vref"):
            # Chapter key e.g. "MRK 1"
            chap_key = r["vref"].split(":")[0]
            scripture_by_chap[chap_key].append(r)
        else:
            general_rows.append(r)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    dev_chaps: list[str] = []
    test_chaps: list[str] = []

    # Hold out whole chapters for dev (10%) and test (10%), minimum 1 chapter each if >= 5 chapters
    chaps = sorted(scripture_by_chap.keys())
    split_policy = "whole_chapter" if len(chaps) >= 5 else ("mtob_pericope_holdout" if chaps else "general_only")
    if len(chaps) >= 5:
        for ch in chaps:
            b = stable_bucket(f"{iso}:chap:{ch}")
            if b < 0.10:
                splits["test"].extend(scripture_by_chap[ch])
                test_chaps.append(ch)
            elif b < 0.20:
                splits["dev"].extend(scripture_by_chap[ch])
                dev_chaps.append(ch)
            else:
                splits["train"].extend(scripture_by_chap[ch])
        # Guarantee non-empty dev/test if hash luck left one empty
        if not test_chaps and chaps:
            ch = chaps[-1]
            splits["train"] = [r for r in splits["train"] if r.get("vref", "").split(":")[0] != ch]
            splits["test"].extend(scripture_by_chap[ch])
            test_chaps.append(ch)
        if not dev_chaps and len(chaps) >= 2:
            ch = chaps[-2]
            splits["train"] = [r for r in splits["train"] if r.get("vref", "").split(":")[0] != ch]
            splits["dev"].extend(scripture_by_chap[ch])
            dev_chaps.append(ch)
    elif chaps:
        # Low-data / MTOB pericope holdout: group multi-dialect variants by vref so zero verse leakage occurs
        by_vref: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ch in chaps:
            for r in scripture_by_chap[ch]:
                by_vref[r["vref"]].append(r)

        def vref_sort_key(vr: str) -> tuple[str, int, int]:
            parts = vr.replace(":", " ").split()
            bk = parts[0] if parts else vr
            cnum = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            vnum = int(parts[2].split("-")[0]) if len(parts) > 2 and parts[2].split("-")[0].isdigit() else 0
            return (bk, cnum, vnum)

        ordered_vrefs = sorted(by_vref.keys(), key=vref_sort_key)
        n_v = len(ordered_vrefs)
        if n_v >= 12:
            test_k = max(3, round(n_v * 0.20))
            dev_k = max(2, round(n_v * 0.10)) if n_v >= 20 else 1
            test_vrefs = set(ordered_vrefs[-test_k:])
            dev_vrefs = set(ordered_vrefs[-(test_k + dev_k):-test_k]) if dev_k > 0 else set()
            for vr in ordered_vrefs:
                if vr in test_vrefs:
                    splits["test"].extend(by_vref[vr])
                elif vr in dev_vrefs:
                    splits["dev"].extend(by_vref[vr])
                else:
                    splits["train"].extend(by_vref[vr])
            if test_vrefs:
                test_chaps.append(f"pericope:{min(test_vrefs, key=vref_sort_key)}..{max(test_vrefs, key=vref_sort_key)}")
            if dev_vrefs:
                dev_chaps.append(f"pericope:{min(dev_vrefs, key=vref_sort_key)}..{max(dev_vrefs, key=vref_sort_key)}")
        else:
            for vr in ordered_vrefs:
                splits["train"].extend(by_vref[vr])

    # General parallel pairs: hash by normalized source_en so zero string leakage
    low_gen = len(general_rows) < 100
    test_thresh = 0.15 if low_gen else 0.05
    dev_thresh = 0.25 if low_gen else 0.10
    for r in general_rows:
        b = stable_bucket(f"{iso}:gen:{r['source_en'].strip().lower()}")
        if b < test_thresh and len([x for x in splits["test"] if x.get("domain") != "scripture"]) < 500:
            splits["test"].append(r)
        elif b < dev_thresh and len([x for x in splits["dev"] if x.get("domain") != "scripture"]) < 500:
            splits["dev"].append(r)
        else:
            splits["train"].append(r)

    if low_gen and len(general_rows) >= 10:
        gen_test = [x for x in splits["test"] if x.get("domain") != "scripture"]
        if len(gen_test) < 2:
            need = 2 - len(gen_test)
            moved = 0
            new_train: list[dict[str, Any]] = []
            for r in splits["train"]:
                if moved < need and r.get("domain") != "scripture":
                    splits["test"].append(r)
                    moved += 1
                else:
                    new_train.append(r)
            splits["train"] = new_train

    # Zero-leakage assertion: verify zero overlap of source_en between train and dev/test
    train_srcs = {r["source_en"].strip().lower() for r in splits["train"] if r.get("source_en")}
    for name in ("dev", "test"):
        before = len(splits[name])
        splits[name] = [r for r in splits[name] if r.get("source_en", "").strip().lower() not in train_srcs]
        dropped = before - len(splits[name])
        if dropped:
            print(f"  [HYGIENE] Removed {dropped} duplicate source_en rows from {name} for strict zero leakage.")

    split_dir = lang_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "iso3": iso,
        "split_policy": split_policy,
        "dev_scripture_chapters": dev_chaps,
        "test_scripture_chapters": test_chaps,
        "counts": {},
    }
    for name, items in splits.items():
        p = split_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        sc = sum(1 for x in items if x.get("domain") == "scripture")
        summary["counts"][name] = {"total": len(items), "scripture": sc, "general": len(items) - sc}

    (split_dir / "split_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Built zero-leakage splits for {iso}: {json.dumps(summary['counts'])}")
    print(f"  Held-out dev chapters ({len(dev_chaps)}): {dev_chaps[:8]}")
    print(f"  Held-out test chapters ({len(test_chaps)}): {test_chaps[:8]}")


if __name__ == "__main__":
    main()
