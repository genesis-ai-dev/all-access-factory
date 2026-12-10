#!/usr/bin/env python3
"""Orthogonal Independent-Model Blind MTOB Back-Translator (`rosetta_blind_auditor`).

Breaks single-model-family self-verification circularity by prompting an independent
OpenAI-compatible LLM endpoint (e.g., Qwen4-35B-A3B on :5801) with STRICTLY BLIND
evidence ONLY:
  - Target-language verse text
  - 5 target-side human exemplars from `train.jsonl` (retrieved solely by target text)
  - Compact `grammar_dossier.md`
  - Target-token lexicon hints

NEVER exposes `vref`, `book`, `source_en`, or `source_sister` to the blind auditor.
Gracefully skips with `status="skipped_no_endpoint"` when the endpoint is unreachable.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_falsification import check_english_role_parity, extract_proper_entities, simple_chrf
from rosetta_hub_client import resolve_lang_meta
from rosetta_prompt_engine import AQU2727Retriever, load_compact_grammar_notes, norm_nfc, tokenize


def _extract_json_obj(raw: str) -> dict[str, Any]:
    txt = raw.strip()
    # Strip <think>...</think> if reasoning model emits chain of thought
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL | re.IGNORECASE).strip()
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {"literal_en": txt, "entities": [], "polarity": "unknown", "propositions": []}


def build_blind_auditor_prompt(
    target_text: str,
    target_name: str,
    iso: str,
    exemplars: Sequence[dict[str, Any]],
    grammar_notes: str = "",
    tgt_lex_hints: Sequence[tuple[str, str]] = (),
) -> str:
    """Construct a STRICTLY BLIND prompt (no vref, no book, no source_en, no sister)."""
    lines = [
        f"You are an independent linguistic field analyst decoding a single {target_name} ({iso}) sentence.",
        "You have NEVER seen the source text or reference location. Do NOT guess missing words from memory.",
        "Translate literally what is actually written in the target sentence and extract its semantic skeleton.",
        "",
    ]
    if grammar_notes:
        lines.append(f"GRAMMAR NOTES:\n{grammar_notes[:600].strip()}\n")
    if tgt_lex_hints:
        lines.append("TARGET GLOSSARY HINTS: " + "; ".join(f"{t}={e}" for t, e in tgt_lex_hints[:10]) + "\n")
    if exemplars:
        lines.append("HUMAN PARALLEL EXEMPLARS (for orthography & morphology reference):")
        for ex in exemplars:
            lines.append(f"- {iso.upper()}: {norm_nfc(ex.get('target', ''))}")
            lines.append(f"  EN: {norm_nfc(ex.get('source_en', ''))}")
        lines.append("")
    lines.extend([
        f"TARGET SENTENCE ({iso.upper()}): {norm_nfc(target_text)}",
        "",
        "Return ONLY valid JSON with keys:",
        '  {"literal_en": "...", "entities": ["..."], "polarity": "affirmative|negative", "propositions": [{"agent": "...", "action": "...", "patient": "..."}]}',
    ])
    return "\n".join(lines)


def _load_target_lexicon_index(lang_dir: Path) -> dict[str, list[str]]:
    lex_path = lang_dir / "lexicon.tsv"
    idx: dict[str, list[str]] = {}
    if not lex_path.exists():
        return idx
    import csv

    with lex_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            s = norm_nfc(row.get("source_en") or "")
            t = norm_nfc(row.get("target") or "").lower()
            if s and t:
                idx.setdefault(t, [])
                if s not in idx[t] and len(idx[t]) < 3:
                    idx[t].append(s)
    return idx


def _detect_model_id(endpoint_url: str, requested: str = "auto", timeout: int = 5) -> str:
    if requested and requested != "auto":
        return requested
    base = endpoint_url.split("/v1/")[0].rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/v1/models", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("data") or []
            if models:
                return str(models[0].get("id") or "default")
    except Exception:
        pass
    return "default"


def _endpoint_reachable(endpoint_url: str, timeout: int = 3) -> bool:
    base = endpoint_url.split("/v1/")[0].rstrip("/")
    for suffix in ("/health", "/v1/models"):
        try:
            with urllib.request.urlopen(f"{base}{suffix}", timeout=timeout) as resp:
                if 200 <= resp.status < 500:
                    return True
        except Exception:
            continue
    return False


def call_openai_chat(
    endpoint_url: str,
    model_id: str,
    prompt: str,
    *,
    timeout: int = 45,
    max_tokens: int = 240,
) -> str:
    payload = json.dumps({
        "model": model_id,
        "messages": [
            {"role": "system", "content": "You are a precise linguistic decoder. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        endpoint_url,
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


def run_blind_audit(
    iso: str,
    qa_jsonl: Path,
    *,
    endpoint: str = "http://127.0.0.1:5801/v1/chat/completions",
    model: str = "auto",
    sample_n: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    iso = iso.strip().lower()
    if not _endpoint_reachable(endpoint):
        return {
            "status": "skipped_no_endpoint",
            "endpoint": endpoint,
            "iso3": iso,
        }

    lang_meta = resolve_lang_meta(iso)
    lang_dir = ROOT / "data" / "languages" / iso
    train_path = lang_dir / "splits" / "train.jsonl"
    scrip_path = lang_dir / "seed_scripture.jsonl"
    if train_path.exists():
        train_rows = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    elif scrip_path.exists():
        train_rows = [json.loads(ln) for ln in scrip_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        train_rows = []

    rows = [json.loads(ln) for ln in qa_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ai_rows = [r for r in rows if r.get("provenance") != "human_open_ebible" and (r.get("target") or r.get(iso) or r.get("mgh"))]
    if not ai_rows:
        return {"status": "skipped_no_ai_rows", "iso3": iso}

    rng = random.Random(seed)
    sub = ai_rows if len(ai_rows) <= sample_n else rng.sample(ai_rows, sample_n)

    rev_ret = AQU2727Retriever(train_rows, key_field="target") if train_rows else None
    grammar_notes = load_compact_grammar_notes(lang_dir, max_chars=600)
    tgt_lex = _load_target_lexicon_index(lang_dir)
    model_id = _detect_model_id(endpoint, model)

    ind_chrfs: list[float] = []
    rev_chrfs: list[float] = []
    role_checked = 0
    role_passed = 0
    ent_total = 0
    ent_recovered = 0
    records: list[dict[str, Any]] = []

    for r in sub:
        tgt = norm_nfc(r.get("target") or r.get(iso) or r.get("mgh") or "")
        src_en = norm_nfc(r.get("source_en") or "")
        rev_bt = norm_nfc(r.get("bt_en") or "")
        ex = rev_ret.retrieve(tgt, k=5) if rev_ret else []
        hints = []
        for tw in tokenize(tgt):
            if tw in tgt_lex:
                hints.append((tw, "/".join(tgt_lex[tw])))
        prompt = build_blind_auditor_prompt(
            tgt,
            lang_meta["name"],
            iso,
            ex,
            grammar_notes=grammar_notes,
            tgt_lex_hints=hints,
        )
        try:
            raw = call_openai_chat(endpoint, model_id, prompt)
            parsed = _extract_json_obj(raw)
        except Exception as exc:
            parsed = {"literal_en": "", "error": str(exc)}

        lit_en = norm_nfc(str(parsed.get("literal_en") or ""))
        ind_ch = simple_chrf(lit_en, src_en) if lit_en else 0.0
        rev_ch = simple_chrf(rev_bt, src_en) if rev_bt else 0.0
        ind_chrfs.append(ind_ch)
        if rev_bt:
            rev_chrfs.append(rev_ch)

        rp = check_english_role_parity(src_en, lit_en)
        if rp["checked"]:
            role_checked += 1
            if not rp["role_swapped"]:
                role_passed += 1

        src_ents = extract_proper_entities(src_en)
        if src_ents:
            ent_total += len(src_ents)
            lit_low = lit_en.lower()
            ent_recovered += sum(1 for e in src_ents if e.lower() in lit_low)

        records.append({
            "vref": r.get("vref", ""),
            "ind_bt_chrf": round(ind_ch, 2),
            "rev_lora_bt_chrf": round(rev_ch, 2),
            "independent_literal_en": lit_en[:200],
            "polarity": parsed.get("polarity"),
            "role_parity": rp,
        })

    mean_ind = round(statistics.mean(ind_chrfs), 2) if ind_chrfs else 0.0
    mean_rev = round(statistics.mean(rev_chrfs), 2) if rev_chrfs else None
    gap = round(mean_rev - mean_ind, 2) if mean_rev is not None else None
    return {
        "status": "ok",
        "iso3": iso,
        "endpoint": endpoint,
        "model": model_id,
        "n_audited": len(sub),
        "independent_bt_chrf": mean_ind,
        "rev_lora_bt_chrf": mean_rev,
        "self_verification_gap": gap,
        "independent_role_parity_pct": round(100.0 * role_passed / role_checked, 2) if role_checked else None,
        "role_checked_n": role_checked,
        "entity_recovery_pct": round(100.0 * ent_recovered / ent_total, 2) if ent_total else None,
        "samples": records[:8],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Orthogonal independent-model blind MTOB auditor")
    ap.add_argument("--iso", required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:5801/v1/chat/completions")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--sample-n", type=int, default=100)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    res = run_blind_audit(
        args.iso,
        args.corpus,
        endpoint=args.endpoint,
        model=args.model,
        sample_n=args.sample_n,
    )
    out = args.out or (args.corpus.parent / "blind_auditor_report.json")
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[blind-auditor:{args.iso}] status={res.get('status')} -> {out}", flush=True)


if __name__ == "__main__":
    main()
