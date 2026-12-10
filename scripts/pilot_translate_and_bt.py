#!/usr/bin/env python3
"""Fast parallel inference harness for Pilot #1 (`mgh` Makhuwa-Meetto) using
llama-server on GPU 1 (`chantless_2.10gb.gguf` + trained GGUF LoRA, ~3.0 GB VRAM, 8 parallel slots).

Modes:
  --mode eval-test         : Zero-leakage eval on 1,028 held-out test verses (37 chapters: GEN + NT)
  --mode draft-ot          : Draft all 21,432 missing OT verses (37 books) -> whole_bible_v1.jsonl
  --mode backtranslate-all : Blind reverse back-translation (mgh -> en, ZERO vref!) on all 30,952 verses
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rosetta_hub_client import (
    get_timing_totals,
    heartbeat_agent,
    log_trace,
    push_language_progress,
    record_stage_duration,
    resolve_lang_meta,
)
from rosetta_playbook import resolve_model_gguf
from rosetta_prompt_engine import (
    AQU2727Retriever,
    Char4GramNonCloningGuard,
    ResearchGlossaryIndex,
    StatisticalSubwordIBM1,
    build_forward_prompt,
    build_reverse_prompt,
    load_compact_grammar_notes,
    norm_nfc,
)

ROOT = Path(__file__).resolve().parent.parent
LLAMA_SERVER = Path("/home/clear/bin/prism-llama/llama-server")
BASE_GGUF = ROOT / "runs" / "mgh_pilot" / "checkpoints" / "qwen3_4b_q4_k_m.gguf"


def _char_ngrams(text: str, n: int) -> Counter[str]:
    s = re.sub(r"\s+", " ", norm_nfc(text).strip())
    if len(s) < n:
        return Counter()
    return Counter(s[i : i + n] for i in range(len(s) - n + 1))


def compute_chrf_score(hyps: list[str], refs: list[str], max_n: int = 6, beta: float = 2.0) -> float:
    """Pure-Python corpus chrF score (0-100 scale) with zero external dependencies."""
    if not hyps or len(hyps) != len(refs):
        return 0.0
    beta2 = beta * beta
    n_scores: list[float] = []
    for n in range(1, max_n + 1):
        matches = 0
        hyp_total = 0
        ref_total = 0
        for h, r in zip(hyps, refs):
            hc = _char_ngrams(h, n)
            rc = _char_ngrams(r, n)
            hyp_total += sum(hc.values())
            ref_total += sum(rc.values())
            for g, cnt in hc.items():
                if g in rc:
                    matches += min(cnt, rc[g])
        prec = matches / hyp_total if hyp_total else 0.0
        rec = matches / ref_total if ref_total else 0.0
        if prec + rec == 0.0:
            n_scores.append(0.0)
        else:
            f = (1.0 + beta2) * prec * rec / (beta2 * prec + rec)
            n_scores.append(f)
    return round(100.0 * sum(n_scores) / len(n_scores), 2)


class LlamaServerContext:
    def __init__(
        self,
        lora_gguf: Path | None,
        port: int = 18081,
        parallel: int = 8,
        gpu: str = "1",
        base_gguf: Path | None = None,
    ):
        self.lora_gguf = lora_gguf
        self.port = port
        self.parallel = parallel
        self.gpu = gpu
        self.base_gguf = base_gguf or BASE_GGUF
        self.proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> "LlamaServerContext":
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.gpu
        ctx_total = max(16384, self.parallel * 2048)
        cmd = [
            str(LLAMA_SERVER),
            "--model", str(self.base_gguf),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--n-gpu-layers", "99",
            "--ctx-size", str(ctx_total),
            "--parallel", str(self.parallel),
            "--flash-attn", "on",
            "--cont-batching",
        ]
        if self.lora_gguf is not None:
            cmd.extend(["--lora", str(self.lora_gguf)])
        log_dir = self.lora_gguf.parent if self.lora_gguf is not None else (ROOT / "runs")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"llama_server_{self.port}.log"
        label = self.lora_gguf.name if self.lora_gguf is not None else f"base:{self.base_gguf.name}"
        self._log_f = log_path.open("wb")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self._log_f, stderr=subprocess.STDOUT)
        url = f"http://127.0.0.1:{self.port}/health"
        t0 = time.time()
        while time.time() - t0 < 120:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}); see {log_path}")
            try:
                with urllib.request.urlopen(url, timeout=2) as r:
                    if r.status == 200:
                        print(f"  [OK] llama-server ready on :{self.port} (GPU {self.gpu}) with {label} ({time.time()-t0:.1f}s)", flush=True)
                        return self
            except Exception:
                time.sleep(1.0)
        raise TimeoutError(f"llama-server did not become healthy on :{self.port}")

    def complete(
        self,
        prompt: str,
        *,
        stop: list[str],
        max_tokens: int = 180,
        temperature: float = 0.0,
        repeat_penalty: float = 1.08,
        seed: int = 42,
    ) -> str:
        payload = json.dumps({
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "top_p": 0.92 if temperature > 0 else 1.0,
            "repeat_penalty": repeat_penalty,
            "stop": stop,
            "seed": seed,
            "cache_prompt": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                res = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError:
            # Fallback for exceptionally long verses: trim prompt from the left to preserve target
            short_payload = json.loads(payload.decode("utf-8"))
            short_payload["prompt"] = short_payload["prompt"][-3200:]
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/completion",
                data=json.dumps(short_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req2, timeout=120) as r:
                res = json.loads(r.read().decode("utf-8"))
        txt = res.get("content", "")
        txt = re.sub(r"</?(?:translation|english)>.*$", "", txt, flags=re.DOTALL | re.IGNORECASE)
        return norm_nfc(txt)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if hasattr(self, "_log_f"):
            self._log_f.close()


def load_canonical_pivots(sister_pivot: str = "swh-swhulb") -> tuple[list[str], dict[str, str], dict[str, str]]:
    vrefs = (ROOT / "data" / "catalogs" / "vref.txt").read_text(encoding="utf-8").splitlines()
    eng_lines = (ROOT / "data" / "pivots" / "eng-engULB.txt").read_text(encoding="utf-8").splitlines()
    sister_path = ROOT / "data" / "pivots" / f"{sister_pivot}.txt"
    if not sister_path.exists():
        sister_path = ROOT / "data" / "pivots" / "eng-engULB.txt"
    sister_lines = sister_path.read_text(encoding="utf-8").splitlines()
    canon: list[str] = []
    eng_map: dict[str, str] = {}
    sister_map: dict[str, str] = {}
    for v, e, s in zip(vrefs, eng_lines, sister_lines):
        e = norm_nfc(e)
        s = norm_nfc(s)
        if e:
            canon.append(v.strip())
            eng_map[v.strip()] = e
            sister_map[v.strip()] = s
    return canon, eng_map, sister_map


def _row_vref(r: dict[str, Any], idx: int) -> str:
    vr = str(r.get("vref") or "").strip()
    return vr if vr else f"GEN_PAR:{idx + 1}"


def _row_book(r: dict[str, Any], vr: str) -> str:
    bk = str(r.get("book") or "").strip()
    if bk:
        return bk
    if " " in vr and ":" in vr:
        return vr.split()[0]
    return str(r.get("domain") or "general").strip() or "general"


def run_eval_test(iso: str, run_dir: Path, port: int, parallel: int, gpu: str = "1", sync_hub: bool = False) -> None:
    lang_meta = resolve_lang_meta(iso)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_rows = [json.loads(l) for l in (ROOT / "data/languages" / iso / "splits/train.jsonl").read_text().splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in (ROOT / "data/languages" / iso / "splits/test.jsonl").read_text().splitlines() if l.strip()]

    fwd_ret = AQU2727Retriever(train_rows, key_field="source_en")
    rev_ret = AQU2727Retriever(train_rows, key_field="target")
    ibm1 = StatisticalSubwordIBM1(n_iter=4).fit([r["source_en"] for r in train_rows], [r["target"] for r in train_rows])

    fwd_gguf = run_dir / "checkpoints" / f"{iso}_fwd.gguf"
    rev_gguf = run_dir / "checkpoints" / f"{iso}_rev.gguf"

    print(f"\n=== Zero-Leakage Held-Out Eval on {len(test_rows)} verses for {lang_meta['name']} ({iso}) ===", flush=True)
    if sync_hub:
        heartbeat_agent(current_iso3=iso, current_task=f"Running held-out eval ({len(test_rows)}v)", status="active")

    # 1. Forward translate all held-out test verses
    fwd_prompts = []
    for r in test_rows:
        ex = fwd_ret.retrieve(r["source_en"], k=5)
        gloss = ibm1.glossary_hints(r["source_en"], max_terms=8)
        fwd_prompts.append(
            build_forward_prompt(
                r["source_en"],
                r.get("source_sister", ""),
                ex,
                gloss,
                target_name=lang_meta["name"],
                target_iso=iso,
                sister_name=lang_meta["sister_name"],
                sister_tag=lang_meta["sister_tag"],
            )
        )

    hyp_tgt = [""] * len(test_rows)
    t0 = time.time()
    with LlamaServerContext(fwd_gguf, port=port, parallel=parallel, gpu=gpu) as srv:
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futs = {
                pool.submit(srv.complete, p, stop=["</translation>", "\n"], max_tokens=180, temperature=0.0): i
                for i, p in enumerate(fwd_prompts)
            }
            done = 0
            for f in as_completed(futs):
                i = futs[f]
                hyp_tgt[i] = f.result()
                done += 1
                if done % 200 == 0 or done == len(test_rows):
                    print(f"  [eval-fwd] {done}/{len(test_rows)} ({done/max(time.time()-t0,0.1):.1f} v/s)", flush=True)

    # 2. Blind reverse back-translate BOTH human gold AND AI hyp!
    bt_gold = [""] * len(test_rows)
    bt_hyp = [""] * len(test_rows)
    t1 = time.time()
    with LlamaServerContext(rev_gguf, port=port, parallel=parallel, gpu=gpu) as srv:
        jobs: list[tuple[str, int, str]] = []
        for i, r in enumerate(test_rows):
            ex_g = rev_ret.retrieve(r["target"], k=5)
            jobs.append(("gold", i, build_reverse_prompt(r["target"], ex_g, target_name=lang_meta["name"], target_iso=iso)))
            ex_h = rev_ret.retrieve(hyp_tgt[i], k=5)
            jobs.append(("hyp", i, build_reverse_prompt(hyp_tgt[i], ex_h, target_name=lang_meta["name"], target_iso=iso)))

        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futs = {
                pool.submit(srv.complete, p, stop=["</english>", "\n"], max_tokens=180, temperature=0.0): (kind, idx)
                for kind, idx, p in jobs
            }
            done = 0
            for f in as_completed(futs):
                kind, idx = futs[f]
                if kind == "gold":
                    bt_gold[idx] = f.result()
                else:
                    bt_hyp[idx] = f.result()
                done += 1
                if done % 400 == 0 or done == len(jobs):
                    print(f"  [eval-rev-bt] {done}/{len(jobs)} ({done/max(time.time()-t1,0.1):.1f} v/s)", flush=True)

    gold_refs = [r["target"] for r in test_rows]
    en_refs = [r["source_en"] for r in test_rows]
    fwd_chrf = compute_chrf_score(hyp_tgt, gold_refs)
    bt_gold_chrf = compute_chrf_score(bt_gold, en_refs)
    bt_hyp_chrf = compute_chrf_score(bt_hyp, en_refs)

    scrip_idx = [i for i, r in enumerate(test_rows) if r.get("domain") == "scripture" or bool(r.get("vref"))]
    gen_idx = [i for i in range(len(test_rows)) if i not in set(scrip_idx)]
    scripture_chrf = compute_chrf_score([hyp_tgt[i] for i in scrip_idx], [gold_refs[i] for i in scrip_idx]) if scrip_idx else None
    general_chrf = compute_chrf_score([hyp_tgt[i] for i in gen_idx], [gold_refs[i] for i in gen_idx]) if gen_idx else None

    out_path = run_dir / f"eval_test_{len(test_rows)}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(test_rows):
            vr = _row_vref(r, i)
            bk = _row_book(r, vr)
            dom = str(r.get("domain") or ("scripture" if r.get("vref") else "general"))
            stat_gold = ibm1.literal_backtranslate(r["target"])
            stat_hyp = ibm1.literal_backtranslate(hyp_tgt[i])
            rec = {
                "vref": vr,
                "book": bk,
                "domain": dom,
                "source_en": r["source_en"],
                "source_sister": r.get("source_sister", ""),
                "gold_target": r["target"],
                "hyp_target": hyp_tgt[i],
                f"gold_{iso}": r["target"],
                f"hyp_{iso}": hyp_tgt[i],
                "bt_gold_en": bt_gold[i],
                "bt_hyp_en": bt_hyp[i],
                "stat_bt_gold": stat_gold["literal_en"],
                "stat_bt_hyp": stat_hyp["literal_en"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary_path = run_dir / "eval_summary.json"
    summary_data = {
        "iso3": iso,
        "test_verses": len(test_rows),
        "scripture_verses": len(scrip_idx),
        "general_pairs": len(gen_idx),
        "heldout_chrf": fwd_chrf,
        "scripture_chrf": scripture_chrf,
        "general_chrf": general_chrf,
        "bt_gold_en_chrf": bt_gold_chrf,
        "bt_hyp_en_chrf": bt_hyp_chrf,
    }
    summary_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
    print(
        f"Saved held-out eval receipts -> {out_path} "
        f"(heldout chrF={fwd_chrf}, scripture={scripture_chrf}, general={general_chrf}, BT hyp->EN chrF={bt_hyp_chrf})",
        flush=True,
    )

    eval_elapsed_s = time.time() - t0
    wall_h, gpu_h = record_stage_duration(iso, "eval_test", eval_elapsed_s, gpu_seconds=eval_elapsed_s, run_dir=run_dir)
    if sync_hub:
        samples = [
            {
                "vref": _row_vref(test_rows[idx], idx),
                "domain": str(test_rows[idx].get("domain") or ("scripture" if test_rows[idx].get("vref") else "general")),
                "en": test_rows[idx]["source_en"],
                "gold": test_rows[idx]["target"],
                "target": hyp_tgt[idx],
                "bt": bt_hyp[idx],
            }
            for idx in range(min(3, len(test_rows)))
        ]
        push_language_progress(
            iso,
            stage="eval_complete",
            status="active",
            progress_pct=62.0,
            heldout_chrf=fwd_chrf,
            elapsed_wall_hours=wall_h,
            elapsed_gpu_hours=gpu_h,
            summary=(
                f"Zero-leakage held-out eval on {len(test_rows)} items: "
                f"chrF={fwd_chrf:.2f} (scripture={scripture_chrf}, general={general_chrf}, BT chrF={bt_hyp_chrf:.2f})."
            ),
        )
        log_trace(
            stage="qa",
            action="heldout_eval",
            iso3=iso,
            status="ok",
            duration_ms=int(eval_elapsed_s * 1000),
            summary=f"Held-out eval {iso}: chrF={fwd_chrf:.2f} over {len(test_rows)} items",
            payload={**summary_data, "sample_verses": samples},
        )


def run_draft_ot(iso: str, run_dir: Path, port: int, parallel: int, gpu: str = "1", sync_hub: bool = False) -> None:
    lang_meta = resolve_lang_meta(iso)
    lang_dir = ROOT / "data" / "languages" / iso
    run_dir.mkdir(parents=True, exist_ok=True)
    human_rows = [json.loads(l) for l in (lang_dir / "seed_scripture.jsonl").read_text().splitlines() if l.strip()]
    human_by_vref = {r["vref"]: r["target"] for r in human_rows}
    canon_vrefs, eng_map, sister_map = load_canonical_pivots(lang_meta["sister_pivot"])

    missing_vrefs = [v for v in canon_vrefs if v not in human_by_vref]
    print(f"\n=== Drafting {len(missing_vrefs):,} missing verses to complete {len(canon_vrefs):,}-verse {lang_meta['name']} ({iso}) Whole Bible ===", flush=True)

    fwd_ret = AQU2727Retriever(human_rows, key_field="source_en")
    ibm1 = StatisticalSubwordIBM1(n_iter=4).fit([r["source_en"] for r in human_rows], [r["target"] for r in human_rows])
    glossary_idx = ResearchGlossaryIndex(
        lang_dir / "lexicon.tsv",
        lang_dir / "reference_only" / "research_glossary.tsv",
    )
    cloning_guard = Char4GramNonCloningGuard(lang_dir / "reference_only" / "cloning_guard_sentences.txt", threshold=0.35)
    grammar_notes = load_compact_grammar_notes(lang_dir, max_chars=900) or None
    from rosetta_prompt_engine import load_shunt_context

    shunt_ctx = load_shunt_context(run_dir)
    fwd_gguf = run_dir / "checkpoints" / f"{iso}_fwd.gguf"

    ckpt_path = run_dir / "draft_ot_ckpt.jsonl"
    done_map: dict[str, str] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_map[r["vref"]] = r.get("target") or r.get(iso) or r.get("mgh") or ""
        print(f"  Resuming from checkpoint: {len(done_map):,} already drafted.", flush=True)

    if sync_hub:
        heartbeat_agent(current_iso3=iso, current_task=f"Drafting Whole Bible ({len(done_map):,}/{len(missing_vrefs):,})", status="active")

    todo = [v for v in missing_vrefs if v not in done_map]
    if todo:
        t0 = time.time()
        with LlamaServerContext(fwd_gguf, port=port, parallel=parallel, gpu=gpu) as srv:
            # Process in book/chunk batches of 400 for clean resumable checkpoints
            batch_size = 400
            with ckpt_path.open("a", encoding="utf-8") as ckpt_f:
                for start in range(0, len(todo), batch_size):
                    chunk = todo[start:start + batch_size]
                    prompts = []
                    for vr in chunk:
                        en = eng_map[vr]
                        sis = sister_map.get(vr, "")
                        ex = fwd_ret.retrieve(en, k=5)
                        gloss = list(ibm1.glossary_hints(en, max_terms=6))
                        if glossary_idx.total_entries > 0:
                            seen_src = {g[0].lower() for g in gloss}
                            for src_h, tgt_h in glossary_idx.lookup(en, limit=4):
                                if src_h.lower() not in seen_src:
                                    gloss.append((src_h, tgt_h))
                                    seen_src.add(src_h.lower())
                        bk = vr.split(" ", 1)[0].strip() if vr else ""
                        shunt_gloss, shunt_note = shunt_ctx.verse_guidance(
                            vr, book=bk, source_en=en
                        )
                        merged_gloss = list(gloss[:10])
                        if shunt_gloss:
                            seen_src = {s.lower() for s, _ in shunt_gloss}
                            merged_gloss = shunt_gloss + [
                                (s, t) for s, t in merged_gloss if s.lower() not in seen_src
                            ]
                        prompts.append(
                            (
                                vr,
                                build_forward_prompt(
                                    en,
                                    sis,
                                    ex,
                                    merged_gloss[:12],
                                    target_name=lang_meta["name"],
                                    target_iso=iso,
                                    sister_name=lang_meta["sister_name"],
                                    sister_tag=lang_meta["sister_tag"],
                                    grammar_notes=grammar_notes,
                                    repair_note=shunt_note,
                                ),
                            )
                        )

                    with ThreadPoolExecutor(max_workers=parallel) as pool:
                        futs = {
                            pool.submit(srv.complete, p, stop=["</translation>", "\n"], max_tokens=190, temperature=0.0): vr
                            for vr, p in prompts
                        }
                        for f in as_completed(futs):
                            vr = futs[f]
                            txt = f.result()
                            ok_clean, _j = cloning_guard.check(txt)
                            if not ok_clean:
                                en = eng_map[vr]
                                re_p = build_forward_prompt(
                                    en,
                                    sister_map.get(vr, ""),
                                    fwd_ret.retrieve(en, k=5),
                                    ibm1.glossary_hints(en, max_terms=6),
                                    target_name=lang_meta["name"],
                                    target_iso=iso,
                                    sister_name=lang_meta["sister_name"],
                                    sister_tag=lang_meta["sister_tag"],
                                    grammar_notes=grammar_notes,
                                    repair_note="Use natural fresh phrasing rather than copying dictionary example wording.",
                                )
                                txt = srv.complete(re_p, stop=["</translation>", "\n"], max_tokens=190, temperature=0.2) or txt
                            done_map[vr] = txt
                            ckpt_f.write(json.dumps({"vref": vr, "target": txt, iso: txt}, ensure_ascii=False) + "\n")
                    ckpt_f.flush()
                    completed = start + len(chunk)
                    elapsed_s = max(time.time() - t0, 0.1)
                    rate = completed / elapsed_s
                    eta_min = (len(todo) - completed) / max(rate, 0.1) / 60.0
                    print(
                        f"  [draft-ot] {len(done_map):,}/{len(missing_vrefs):,} ({rate:.1f} v/s, ETA {eta_min:.1f} min, last={chunk[-1]})",
                        flush=True,
                    )
                    if sync_hub:
                        pct = 62.0 + 23.0 * (len(done_map) / max(len(missing_vrefs), 1))
                        base_wall_h, base_gpu_h = get_timing_totals(iso, run_dir)
                        cur_h = elapsed_s / 3600.0
                        heartbeat_agent(
                            current_iso3=iso,
                            current_task=f"Drafting verses ({len(done_map):,}/{len(missing_vrefs):,}, last {chunk[-1]})",
                            status="active",
                        )
                        push_language_progress(
                            iso,
                            stage="drafting_bible",
                            status="active",
                            progress_pct=round(min(85.0, pct), 1),
                            verses_human_spine=len(human_by_vref),
                            verses_ai_drafted=len(done_map),
                            elapsed_wall_hours=round(base_wall_h + cur_h, 2),
                            elapsed_gpu_hours=round(base_gpu_h + cur_h, 2),
                            verses_per_hour=round(rate * 3600.0, 1),
                            summary=f"Drafting {lang_meta['name']} ({iso}) Whole Bible: {len(done_map):,}/{len(missing_vrefs):,} AI verses ({rate:.1f} v/s, last={chunk[-1]}).",
                        )
                        sample_vrefs = chunk[:3]
                        log_trace(
                            stage="draft",
                            action="draft_batch",
                            iso3=iso,
                            status="running",
                            verses_delta=len(chunk),
                            summary=f"Drafted {len(done_map):,}/{len(missing_vrefs):,} {iso} verses (last={chunk[-1]})",
                            payload={
                                "sample_verses": [
                                    {"vref": svr, "en": eng_map.get(svr, ""), "target": done_map.get(svr, "")}
                                    for svr in sample_vrefs
                                ]
                            },
                        )

        draft_elapsed_s = time.time() - t0
        wall_h, gpu_h = record_stage_duration(iso, "draft_ot", draft_elapsed_s, gpu_seconds=draft_elapsed_s, run_dir=run_dir)
        if sync_hub:
            push_language_progress(
                iso,
                elapsed_wall_hours=wall_h,
                elapsed_gpu_hours=gpu_h,
            )

    # Assemble unified whole_bible_v1.jsonl
    out_path = run_dir / "whole_bible_v1.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for vr in canon_vrefs:
            if vr in human_by_vref:
                tgt_txt = human_by_vref[vr]
                prov = "human_open_ebible"
            else:
                tgt_txt = done_map.get(vr, "")
                prov = "ai_draft_v1"
            f.write(json.dumps({
                "vref": vr,
                "book": vr.split()[0],
                "source_en": eng_map[vr],
                "source_sister": sister_map.get(vr, ""),
                "target": tgt_txt,
                iso: tgt_txt,
                "provenance": prov,
            }, ensure_ascii=False) + "\n")
    print(f"Assembled complete {len(canon_vrefs):,}-verse Whole Bible -> {out_path}", flush=True)


def run_backtranslate_all(iso: str, run_dir: Path, port: int, parallel: int, gpu: str = "1", sync_hub: bool = False) -> None:
    lang_meta = resolve_lang_meta(iso)
    wb_path = run_dir / "whole_bible_v1.jsonl"
    rows = [json.loads(l) for l in wb_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    human_rows = [json.loads(l) for l in (ROOT / "data/languages" / iso / "seed_scripture.jsonl").read_text().splitlines() if l.strip()]

    rev_ret = AQU2727Retriever(human_rows, key_field="target")
    rev_gguf = run_dir / "checkpoints" / f"{iso}_rev.gguf"

    ckpt_path = run_dir / "bt_all_ckpt.jsonl"
    bt_map: dict[str, str] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                bt_map[r["vref"]] = r["bt_en"]
        print(f"  Resuming blind back-translation: {len(bt_map):,} already done.", flush=True)

    todo = [r for r in rows if r["vref"] not in bt_map]
    print(f"\n=== Blind Reverse Back-Translation (ZERO vref) on {len(todo):,} / {len(rows):,} verses ===", flush=True)
    if todo:
        t0 = time.time()
        with LlamaServerContext(rev_gguf, port=port, parallel=parallel, gpu=gpu) as srv:
            batch_size = 500
            with ckpt_path.open("a", encoding="utf-8") as ckpt_f:
                for start in range(0, len(todo), batch_size):
                    chunk = todo[start:start + batch_size]
                    prompts = []
                    for r in chunk:
                        vr = r["vref"]
                        chap = vr.split(":")[0]
                        tgt_val = r.get("target") or r.get(iso) or r.get("mgh") or ""
                        ex = rev_ret.retrieve(tgt_val, k=5, exclude_vref=vr, exclude_chapter=chap)
                        prompts.append((vr, build_reverse_prompt(tgt_val, ex, target_name=lang_meta["name"], target_iso=iso)))

                    with ThreadPoolExecutor(max_workers=parallel) as pool:
                        futs = {
                            pool.submit(srv.complete, p, stop=["</english>", "\n"], max_tokens=190, temperature=0.0): vr
                            for vr, p in prompts
                        }
                        for f in as_completed(futs):
                            vr = futs[f]
                            txt = f.result()
                            bt_map[vr] = txt
                            ckpt_f.write(json.dumps({"vref": vr, "bt_en": txt}, ensure_ascii=False) + "\n")
                    ckpt_f.flush()
                    completed = start + len(chunk)
                    rate = completed / max(time.time() - t0, 0.1)
                    eta_min = (len(todo) - completed) / max(rate, 0.1) / 60.0
                    print(
                        f"  [bt-all] {len(bt_map):,}/{len(rows):,} ({rate:.1f} v/s, ETA {eta_min:.1f} min, last={chunk[-1]['vref']})",
                        flush=True,
                    )
                    if sync_hub:
                        pct = 85.0 + 10.0 * (len(bt_map) / max(len(rows), 1))
                        base_wall_h, base_gpu_h = get_timing_totals(iso, run_dir)
                        cur_h = (time.time() - t0) / 3600.0
                        heartbeat_agent(
                            current_iso3=iso,
                            current_task=f"Blind back-translation ({len(bt_map):,}/{len(rows):,})",
                            status="active",
                        )
                        push_language_progress(
                            iso,
                            stage="backtranslating_qa",
                            status="active",
                            progress_pct=round(min(95.0, pct), 1),
                            elapsed_wall_hours=round(base_wall_h + cur_h, 2),
                            elapsed_gpu_hours=round(base_gpu_h + cur_h, 2),
                            verses_per_hour=round(rate * 3600.0, 1),
                            summary=f"Blind back-translating {lang_meta['name']} ({iso}): {len(bt_map):,}/{len(rows):,} verses ({rate:.1f} v/s).",
                        )

        bt_elapsed_s = time.time() - t0
        wall_h, gpu_h = record_stage_duration(iso, "backtranslate_all", bt_elapsed_s, gpu_seconds=bt_elapsed_s, run_dir=run_dir)
        if sync_hub:
            push_language_progress(
                iso,
                elapsed_wall_hours=wall_h,
                elapsed_gpu_hours=gpu_h,
            )

    out_path = run_dir / "whole_bible_v1_bt.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            r["bt_en"] = bt_map.get(r["vref"], "")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote complete Whole-Bible Blind Back-Translations -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", default="mgh")
    ap.add_argument("--mode", choices=["eval-test", "draft-ot", "backtranslate-all"], required=True)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--base-model", default=None, help="Optional GGUF model alias or path (e.g. qwen3-4b, qwen4-35b-a3b)")
    ap.add_argument("--sync-hub", action="store_true")
    args = ap.parse_args()

    global BASE_GGUF
    if args.base_model:
        BASE_GGUF = resolve_model_gguf(args.base_model)
        print(f"Using configured base GGUF: {BASE_GGUF}", flush=True)

    iso = args.iso.strip().lower()
    run_dir = args.run_dir or (ROOT / "runs" / f"{iso}_pilot")

    if args.mode == "eval-test":
        run_eval_test(iso, run_dir, args.port, args.parallel, gpu=args.gpu, sync_hub=args.sync_hub)
    elif args.mode == "draft-ot":
        run_draft_ot(iso, run_dir, args.port, args.parallel, gpu=args.gpu, sync_hub=args.sync_hub)
    elif args.mode == "backtranslate-all":
        run_backtranslate_all(iso, run_dir, args.port, args.parallel, gpu=args.gpu, sync_hub=args.sync_hub)


if __name__ == "__main__":
    main()
