#!/usr/bin/env python3
"""Train BOTH Pilot #1 Qwen3-4B 4-bit QLoRA adapters on GPU 1 (< 5.2 GB VRAM!)
and export them to GGUF LoRAs for ultra-fast llama-server inference:
  1. mgh_fwd_lora: (EN + SWH + Glossary + 6 AQU-2727 exemplars) -> MGH
  2. mgh_rev_lora: BLIND (MGH ONLY + 6 AQU-2727 exemplars, ZERO vref) -> EN

Trained strictly on `data/languages/mgh/splits/train.jsonl` (7,531 human verses)
with zero leakage from dev (33 chapters) or test (37 chapters).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if "--gpu" in sys.argv:
    _gi = sys.argv.index("--gpu")
    if _gi + 1 < len(sys.argv):
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[_gi + 1]

import torch
if not hasattr(torch.nn.Module, "set_submodule"):
    def _set_submodule(self: torch.nn.Module, target: str, module: torch.nn.Module) -> None:
        atoms = target.split(".")
        parent = self.get_submodule(".".join(atoms[:-1])) if len(atoms) > 1 else self
        setattr(parent, atoms[-1], module)
    torch.nn.Module.set_submodule = _set_submodule  # type: ignore[attr-defined]

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rosetta_hub_client import heartbeat_agent, log_trace, push_language_progress, resolve_lang_meta
from rosetta_prompt_engine import (
    AQU2727Retriever,
    StatisticalSubwordIBM1,
    build_forward_prompt,
    build_reverse_prompt,
    norm_nfc,
)

ROOT = Path(__file__).resolve().parent.parent
QWEN3_4B_SNAP = "/home/clear/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
CONVERT_LORA_PY = Path("/home/clear/llama.cpp/convert_lora_to_gguf.py")


def build_training_examples(
    train_rows: list[dict[str, Any]],
    direction: str,
    retriever: AQU2727Retriever,
    ibm1: StatisticalSubwordIBM1 | None,
    lang_meta: dict[str, Any],
    k_shot: int = 5,
) -> list[tuple[str, str]]:
    examples: list[tuple[str, str]] = []
    target_name = lang_meta["name"]
    target_iso = lang_meta["iso3"]
    sister_name = lang_meta["sister_name"]
    sister_tag = lang_meta["sister_tag"]
    for r in train_rows:
        vr = r.get("vref", "")
        chap = vr.split(":")[0] if vr else None
        if direction == "fwd":
            ex = retriever.retrieve(r["source_en"], k=k_shot, exclude_vref=vr, exclude_chapter=chap)
            gloss = ibm1.glossary_hints(r["source_en"], max_terms=8) if ibm1 else []
            prompt = build_forward_prompt(
                r["source_en"],
                r.get("source_sister", ""),
                ex,
                gloss,
                target_name=target_name,
                target_iso=target_iso,
                sister_name=sister_name,
                sister_tag=sister_tag,
            )
            completion = norm_nfc(r["target"]) + "</translation>"
        else:
            ex = retriever.retrieve(r["target"], k=k_shot, exclude_vref=vr, exclude_chapter=chap)
            prompt = build_reverse_prompt(
                r["target"],
                ex,
                target_name=target_name,
                target_iso=target_iso,
            )
            completion = norm_nfc(r["source_en"]) + "</english>"
        examples.append((prompt, completion))
    return examples


def train_one_lora(
    iso: str,
    direction: str,
    examples: list[tuple[str, str]],
    out_dir: Path,
    *,
    steps: int = 450,
    grad_accum: int = 16,
    lr: float = 2e-4,
    max_seq_len: int = 768,
    seed: int = 42,
    step_cb: Any = None,
) -> Path:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Training {direction.upper()} QLoRA ({steps} opt steps x {grad_accum} accum = {steps*grad_accum} samples) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(QWEN3_4B_SNAP, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        QWEN3_4B_SNAP,
        quantization_config=bnb,
        device_map={"": 0},  # respects CUDA_VISIBLE_DEVICES
        local_files_only=True,
        attn_implementation="sdpa",
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Use 8-bit AdamW if bitsandbytes exposes it to stay super slim on VRAM
    try:
        import bitsandbytes as bnb_mod
        opt = bnb_mod.optim.PagedAdamW8bit(model.parameters(), lr=lr, weight_decay=0.01)
        print("  Optimizer: PagedAdamW8bit", flush=True)
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        print("  Optimizer: torch.optim.AdamW", flush=True)

    rng = random.Random(seed)
    order = list(range(len(examples)))
    rng.shuffle(order)
    cursor = 0

    def next_item() -> tuple[str, str]:
        nonlocal cursor
        if cursor >= len(order):
            rng.shuffle(order)
            cursor = 0
        idx = order[cursor]
        cursor += 1
        return examples[idx]

    model.train()
    opt.zero_grad(set_to_none=True)
    running_loss = 0.0
    log_steps = 25
    warmup = max(20, steps // 12)

    for step in range(1, steps + 1):
        # Cosine LR schedule with linear warmup
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(steps - warmup, 1)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        step_loss = 0.0
        for _ in range(grad_accum):
            prompt, comp = next_item()
            p_ids = tok.encode(prompt, add_special_tokens=False)
            c_ids = tok.encode(comp, add_special_tokens=False) + [tok.eos_token_id]
            # Truncate prompt from the LEFT if needed so target completion + recent exemplars stay intact
            max_p = max_seq_len - len(c_ids)
            if max_p < 64:
                c_ids = c_ids[:192]
                max_p = max_seq_len - len(c_ids)
            if len(p_ids) > max_p:
                p_ids = p_ids[-max_p:]

            input_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=model.device)
            labels = torch.tensor([[-100] * len(p_ids) + c_ids], dtype=torch.long, device=model.device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, labels=labels)
                loss = out.loss / grad_accum
            loss.backward()
            step_loss += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        running_loss += step_loss

        if step % log_steps == 0 or step == steps:
            avg_l = running_loss / (log_steps if step % log_steps == 0 else (step % log_steps))
            running_loss = 0.0
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            elapsed = time.time() - t0
            print(
                f"  [{direction}] step {step:4d}/{steps} | loss={avg_l:.4f} | lr={cur_lr:.2e} | peak_vram={vram_gb:.2f} GB | {elapsed:.0f}s",
                flush=True,
            )
            if step_cb is not None and (step % 50 == 0 or step == steps):
                try:
                    step_cb(step, steps, avg_l, elapsed)
                except Exception:
                    pass

    peft_dir = out_dir / f"peft_{direction}"
    model.save_pretrained(str(peft_dir))
    tok.save_pretrained(str(peft_dir))
    print(f"  [SAVED] PEFT adapter -> {peft_dir} ({time.time() - t0:.0f}s total)", flush=True)

    # Clean VRAM immediately
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()

    # Convert PEFT LoRA -> GGUF LoRA for llama-server!
    gguf_out = out_dir / f"{iso}_{direction}.gguf"
    env = os.environ.copy()
    env["PYTHONPATH"] = "/home/clear/llama.cpp/gguf-py:" + env.get("PYTHONPATH", "")
    cmd = [
        sys.executable,
        str(CONVERT_LORA_PY),
        "--base", QWEN3_4B_SNAP,
        "--outtype", "f16",
        "--outfile", str(gguf_out),
        str(peft_dir),
    ]
    print(f"  [CONVERT] Exporting GGUF LoRA -> {gguf_out} ...", flush=True)
    subprocess.run(cmd, env=env, check=True)
    print(f"  [OK] GGUF LoRA ready: {gguf_out} ({gguf_out.stat().st_size / (1024**2):.1f} MB)", flush=True)
    return gguf_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", default="mgh")
    ap.add_argument("--fwd-steps", type=int, default=450)
    ap.add_argument("--rev-steps", type=int, default=350)
    ap.add_argument("--direction", choices=["both", "fwd", "rev"], default="both")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--gpu", default=None, help="CUDA device id (sets CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--sync-hub", action="store_true", help="Stream live training progress to ai.frontierrnd.com")
    args = ap.parse_args()

    iso = args.iso.strip().lower()
    out_dir = args.out_dir or (ROOT / "runs" / f"{iso}_pilot" / "checkpoints")
    lang_meta = resolve_lang_meta(iso)

    train_path = ROOT / "data" / "languages" / iso / "splits" / "train.jsonl"
    train_rows = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"Loaded {len(train_rows):,} strictly zero-leakage training verses for {lang_meta['name']} ({iso}) from {train_path}", flush=True)

    if args.sync_hub:
        heartbeat_agent(current_iso3=iso, current_task=f"Training QLoRA ({args.direction}) on GPU", status="active")
        push_language_progress(
            iso,
            stage="training_qlora",
            status="active",
            progress_pct=45.0,
            verses_human_spine=len(train_rows),
            summary=f"Training {lang_meta['name']} ({iso}) QLoRA ({args.direction}) on {len(train_rows):,} train pairs.",
        )

    print("Fitting AQU-2727 retrievers + StatisticalSubwordIBM1 strictly on train.jsonl...", flush=True)
    t_fit = time.time()
    fwd_ret = AQU2727Retriever(train_rows, key_field="source_en")
    rev_ret = AQU2727Retriever(train_rows, key_field="target")
    ibm1 = StatisticalSubwordIBM1(n_iter=4).fit(
        [r["source_en"] for r in train_rows],
        [r["target"] for r in train_rows],
    )
    print(f"  Fitted retrievers + IBM1 in {time.time() - t_fit:.1f}s", flush=True)

    if args.direction in ("both", "fwd"):
        print(f"Materializing forward training prompts ({lang_meta['sister_name']} -> {lang_meta['name']})...", flush=True)
        fwd_ex = build_training_examples(train_rows, "fwd", fwd_ret, ibm1, lang_meta, k_shot=5)
        t_dir = time.time()

        def _fwd_cb(step: int, total: int, avg_l: float, elapsed: float) -> None:
            if not args.sync_hub:
                return
            pct = 45.0 + 7.0 * (step / max(total, 1))
            heartbeat_agent(current_iso3=iso, current_task=f"Training FWD QLoRA ({step}/{total}, loss={avg_l:.2f})", status="active")
            push_language_progress(
                iso,
                stage="training_qlora",
                status="active",
                progress_pct=round(pct, 1),
                elapsed_gpu_hours=round(elapsed / 3600.0, 2),
                summary=f"Training {lang_meta['name']} ({iso}) FWD QLoRA step {step}/{total} (loss={avg_l:.3f}).",
            )

        fwd_gguf = train_one_lora(iso, "fwd", fwd_ex, out_dir, steps=args.fwd_steps, step_cb=_fwd_cb)
        if args.sync_hub:
            push_language_progress(
                iso,
                stage="training_qlora",
                status="active",
                progress_pct=52.0,
                summary=f"Forward QLoRA ready for {lang_meta['name']} ({iso}) ({fwd_gguf.name}).",
            )
            log_trace(
                stage="train_lora",
                action="train_fwd_qlora",
                iso3=iso,
                status="ok",
                duration_ms=int((time.time() - t_dir) * 1000),
                summary=f"Trained {iso} forward QLoRA ({args.fwd_steps} steps on {len(train_rows):,} train pairs)",
                payload={"gguf": fwd_gguf.name, "steps": args.fwd_steps, "train_pairs": len(train_rows)},
            )

    if args.direction in ("both", "rev"):
        print("Materializing BLIND reverse back-translation prompts...", flush=True)
        rev_ex = build_training_examples(train_rows, "rev", rev_ret, None, lang_meta, k_shot=5)
        t_dir = time.time()

        def _rev_cb(step: int, total: int, avg_l: float, elapsed: float) -> None:
            if not args.sync_hub:
                return
            pct = 52.0 + 6.0 * (step / max(total, 1))
            heartbeat_agent(current_iso3=iso, current_task=f"Training REV QLoRA ({step}/{total}, loss={avg_l:.2f})", status="active")
            push_language_progress(
                iso,
                stage="training_qlora",
                status="active",
                progress_pct=round(pct, 1),
                elapsed_gpu_hours=round(elapsed / 3600.0, 2),
                summary=f"Training {lang_meta['name']} ({iso}) REV QLoRA step {step}/{total} (loss={avg_l:.3f}).",
            )

        rev_gguf = train_one_lora(iso, "rev", rev_ex, out_dir, steps=args.rev_steps, step_cb=_rev_cb)
        if args.sync_hub:
            push_language_progress(
                iso,
                stage="lora_ready",
                status="active",
                progress_pct=58.0,
                summary=f"Dual QLoRAs ready for {lang_meta['name']} ({iso}); starting held-out eval & Whole-Bible drafting.",
            )
            log_trace(
                stage="train_lora",
                action="train_rev_qlora",
                iso3=iso,
                status="ok",
                duration_ms=int((time.time() - t_dir) * 1000),
                summary=f"Trained {iso} reverse QLoRA ({args.rev_steps} steps)",
                payload={"gguf": rev_gguf.name, "steps": args.rev_steps, "train_pairs": len(train_rows)},
            )


if __name__ == "__main__":
    main()
