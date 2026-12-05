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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mgh_prompt_engine import (
    AQU2727Retriever,
    StatisticalSubwordIBM1,
    build_forward_prompt,
    build_reverse_prompt,
    norm_nfc,
)

ROOT = Path(__file__).resolve().parent.parent
LLAMA_SERVER = Path("/home/clear/bin/prism-llama/llama-server")
BASE_GGUF = ROOT / "runs" / "mgh_pilot" / "checkpoints" / "qwen3_4b_q4_k_m.gguf"


class LlamaServerContext:
    def __init__(self, lora_gguf: Path, port: int = 18081, parallel: int = 8, gpu: str = "1"):
        self.lora_gguf = lora_gguf
        self.port = port
        self.parallel = parallel
        self.gpu = gpu
        self.proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> "LlamaServerContext":
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.gpu
        ctx_total = max(16384, self.parallel * 2048)
        cmd = [
            str(LLAMA_SERVER),
            "--model", str(BASE_GGUF),
            "--lora", str(self.lora_gguf),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--n-gpu-layers", "99",
            "--ctx-size", str(ctx_total),
            "--parallel", str(self.parallel),
            "--flash-attn", "on",
            "--cont-batching",
        ]
        log_path = self.lora_gguf.parent / f"llama_server_{self.port}.log"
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
                        print(f"  [OK] llama-server ready on :{self.port} with {self.lora_gguf.name} ({time.time()-t0:.1f}s)", flush=True)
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


def load_canonical_pivots() -> tuple[list[str], dict[str, str], dict[str, str]]:
    vrefs = (ROOT / "data" / "catalogs" / "vref.txt").read_text(encoding="utf-8").splitlines()
    eng_lines = (ROOT / "data" / "pivots" / "eng-engULB.txt").read_text(encoding="utf-8").splitlines()
    swh_lines = (ROOT / "data" / "pivots" / "swh-swhulb.txt").read_text(encoding="utf-8").splitlines()
    canon: list[str] = []
    eng_map: dict[str, str] = {}
    swh_map: dict[str, str] = {}
    for v, e, s in zip(vrefs, eng_lines, swh_lines):
        e = norm_nfc(e)
        s = norm_nfc(s)
        if e:
            canon.append(v.strip())
            eng_map[v.strip()] = e
            swh_map[v.strip()] = s
    return canon, eng_map, swh_map


def run_eval_test(iso: str, run_dir: Path, port: int, parallel: int) -> None:
    train_rows = [json.loads(l) for l in (ROOT / "data/languages" / iso / "splits/train.jsonl").read_text().splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in (ROOT / "data/languages" / iso / "splits/test.jsonl").read_text().splitlines() if l.strip()]

    fwd_ret = AQU2727Retriever(train_rows, key_field="source_en")
    rev_ret = AQU2727Retriever(train_rows, key_field="target")
    ibm1 = StatisticalSubwordIBM1(n_iter=4).fit([r["source_en"] for r in train_rows], [r["target"] for r in train_rows])

    fwd_gguf = run_dir / "checkpoints" / f"{iso}_fwd.gguf"
    rev_gguf = run_dir / "checkpoints" / f"{iso}_rev.gguf"

    print(f"\n=== Zero-Leakage Held-Out Eval on {len(test_rows)} verses (37 chapters: OT GEN + NT) ===", flush=True)
    # 1. Forward translate all 1,028 held-out test verses
    fwd_prompts = []
    for r in test_rows:
        ex = fwd_ret.retrieve(r["source_en"], k=5)
        gloss = ibm1.glossary_hints(r["source_en"], max_terms=8)
        fwd_prompts.append(build_forward_prompt(r["source_en"], r.get("source_sister", ""), ex, gloss))

    hyp_mgh = [""] * len(test_rows)
    t0 = time.time()
    with LlamaServerContext(fwd_gguf, port=port, parallel=parallel) as srv:
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futs = {
                pool.submit(srv.complete, p, stop=["</translation>", "\n"], max_tokens=180, temperature=0.0): i
                for i, p in enumerate(fwd_prompts)
            }
            done = 0
            for f in as_completed(futs):
                i = futs[f]
                hyp_mgh[i] = f.result()
                done += 1
                if done % 200 == 0 or done == len(test_rows):
                    print(f"  [eval-fwd] {done}/{len(test_rows)} ({done/max(time.time()-t0,0.1):.1f} v/s)", flush=True)

    # 2. Blind reverse back-translate BOTH human gold MGH AND AI hyp MGH!
    bt_gold = [""] * len(test_rows)
    bt_hyp = [""] * len(test_rows)
    t1 = time.time()
    with LlamaServerContext(rev_gguf, port=port, parallel=parallel) as srv:
        jobs: list[tuple[str, int, str]] = []
        for i, r in enumerate(test_rows):
            ex_g = rev_ret.retrieve(r["target"], k=5)
            jobs.append(("gold", i, build_reverse_prompt(r["target"], ex_g)))
            ex_h = rev_ret.retrieve(hyp_mgh[i], k=5)
            jobs.append(("hyp", i, build_reverse_prompt(hyp_mgh[i], ex_h)))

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

    out_path = run_dir / "eval_test_1028.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(test_rows):
            stat_gold = ibm1.literal_backtranslate(r["target"])
            stat_hyp = ibm1.literal_backtranslate(hyp_mgh[i])
            rec = {
                "vref": r["vref"],
                "book": r.get("book", r["vref"].split()[0]),
                "source_en": r["source_en"],
                "source_sister": r.get("source_sister", ""),
                "gold_mgh": r["target"],
                "hyp_mgh": hyp_mgh[i],
                "bt_gold_en": bt_gold[i],
                "bt_hyp_en": bt_hyp[i],
                "stat_bt_gold": stat_gold["literal_en"],
                "stat_bt_hyp": stat_hyp["literal_en"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Saved held-out eval receipts -> {out_path}", flush=True)


def run_draft_ot(iso: str, run_dir: Path, port: int, parallel: int) -> None:
    # For production OT drafting, use ALL 9,535 human gold verses as retrieval & glossary pool!
    # (The LoRA itself was trained strictly on train.jsonl; using full human retrieval pool maximizes OT lexical coverage.)
    human_rows = [json.loads(l) for l in (ROOT / "data/languages" / iso / "seed_scripture.jsonl").read_text().splitlines() if l.strip()]
    human_by_vref = {r["vref"]: r["target"] for r in human_rows}
    canon_vrefs, eng_map, swh_map = load_canonical_pivots()

    missing_vrefs = [v for v in canon_vrefs if v not in human_by_vref]
    print(f"\n=== Drafting {len(missing_vrefs):,} missing OT verses to complete {len(canon_vrefs):,}-verse {iso} Whole Bible ===", flush=True)

    fwd_ret = AQU2727Retriever(human_rows, key_field="source_en")
    ibm1 = StatisticalSubwordIBM1(n_iter=4).fit([r["source_en"] for r in human_rows], [r["target"] for r in human_rows])
    fwd_gguf = run_dir / "checkpoints" / f"{iso}_fwd.gguf"

    ckpt_path = run_dir / "draft_ot_ckpt.jsonl"
    done_map: dict[str, str] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_map[r["vref"]] = r["mgh"]
        print(f"  Resuming from checkpoint: {len(done_map):,} already drafted.", flush=True)

    todo = [v for v in missing_vrefs if v not in done_map]
    if todo:
        t0 = time.time()
        with LlamaServerContext(fwd_gguf, port=port, parallel=parallel) as srv:
            # Process in book/chunk batches of 400 for clean resumable checkpoints
            batch_size = 400
            with ckpt_path.open("a", encoding="utf-8") as ckpt_f:
                for start in range(0, len(todo), batch_size):
                    chunk = todo[start:start + batch_size]
                    prompts = []
                    for vr in chunk:
                        en = eng_map[vr]
                        swh = swh_map.get(vr, "")
                        ex = fwd_ret.retrieve(en, k=5)
                        gloss = ibm1.glossary_hints(en, max_terms=8)
                        prompts.append((vr, build_forward_prompt(en, swh, ex, gloss)))

                    with ThreadPoolExecutor(max_workers=parallel) as pool:
                        futs = {
                            pool.submit(srv.complete, p, stop=["</translation>", "\n"], max_tokens=190, temperature=0.0): vr
                            for vr, p in prompts
                        }
                        for f in as_completed(futs):
                            vr = futs[f]
                            txt = f.result()
                            done_map[vr] = txt
                            ckpt_f.write(json.dumps({"vref": vr, "mgh": txt}, ensure_ascii=False) + "\n")
                    ckpt_f.flush()
                    completed = start + len(chunk)
                    rate = completed / max(time.time() - t0, 0.1)
                    eta_min = (len(todo) - completed) / max(rate, 0.1) / 60.0
                    print(
                        f"  [draft-ot] {len(done_map):,}/{len(missing_vrefs):,} ({rate:.1f} v/s, ETA {eta_min:.1f} min, last={chunk[-1]})",
                        flush=True,
                    )

    # Assemble unified 30,952-verse whole_bible_v1.jsonl
    out_path = run_dir / "whole_bible_v1.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for vr in canon_vrefs:
            if vr in human_by_vref:
                mgh_txt = human_by_vref[vr]
                prov = "human_open_ebible"
            else:
                mgh_txt = done_map.get(vr, "")
                prov = "ai_draft_v1"
            f.write(json.dumps({
                "vref": vr,
                "book": vr.split()[0],
                "source_en": eng_map[vr],
                "source_swh": swh_map.get(vr, ""),
                "mgh": mgh_txt,
                "provenance": prov,
            }, ensure_ascii=False) + "\n")
    print(f"Assembled complete {len(canon_vrefs):,}-verse Whole Bible -> {out_path}", flush=True)


def run_backtranslate_all(iso: str, run_dir: Path, port: int, parallel: int) -> None:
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
        with LlamaServerContext(rev_gguf, port=port, parallel=parallel) as srv:
            batch_size = 500
            with ckpt_path.open("a", encoding="utf-8") as ckpt_f:
                for start in range(0, len(todo), batch_size):
                    chunk = todo[start:start + batch_size]
                    prompts = []
                    for r in chunk:
                        vr = r["vref"]
                        chap = vr.split(":")[0]
                        ex = rev_ret.retrieve(r["mgh"], k=5, exclude_vref=vr, exclude_chapter=chap)
                        prompts.append((vr, build_reverse_prompt(r["mgh"], ex)))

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
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "mgh_pilot")
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--parallel", type=int, default=8)
    args = ap.parse_args()

    if args.mode == "eval-test":
        run_eval_test(args.iso, args.run_dir, args.port, args.parallel)
    elif args.mode == "draft-ot":
        run_draft_ot(args.iso, args.run_dir, args.port, args.parallel)
    elif args.mode == "backtranslate-all":
        run_backtranslate_all(args.iso, args.run_dir, args.port, args.parallel)


if __name__ == "__main__":
    main()
