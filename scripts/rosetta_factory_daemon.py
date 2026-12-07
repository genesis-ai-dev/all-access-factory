#!/usr/bin/env python3
"""
Continuous 24/7 GPU Factory Daemon for Project Rosetta (hermes-linux 2x RTX 4090).

Runs nonstop through the active language queue (plus newly harvested languages),
safely shares GPUs with other active jobs (`nvidia-smi` free VRAM aware), routes:
- Low-resource `< 500` train pairs -> `MTOB_BOOTSTRAP` (`mtob_draft_starter.py`)
- High-resource `>= 500` train pairs -> Dual QLoRA (`train_pilot_loras.py`)
  -> Zero-leakage held-out eval (`eval-test`)
  -> Full OT / missing-verse Bible drafting (`draft-ot`)
  -> Blind reverse back-translation (`backtranslate-all`)
Streams heartbeats, live metrics, and sample translations to https://ai.frontierrnd.com.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from rosetta_hub_client import (
    DEFAULT_AGENT_ID,
    heartbeat_agent,
    log_trace,
    publish_grammar_dossier,
    push_language_progress,
    resolve_lang_meta,
)

STATE_PATH = ROOT / "runs" / "factory_daemon_state.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def query_gpu_free_vram() -> list[tuple[str, int, int]]:
    """Return list of (gpu_idx, free_mb, total_mb) from nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
    except Exception as exc:
        print(f"[daemon-warn] nvidia-smi unavailable ({exc}); assuming GPU 0 fallback", flush=True)
        return [("0", 8000, 24564)]

    gpus: list[tuple[str, int, int]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            try:
                gpus.append((parts[0], int(float(parts[1])), int(float(parts[2]))))
            except ValueError:
                continue
    return gpus


def pick_best_gpu(min_free_mb: int) -> tuple[str, int] | None:
    """Return (gpu_id, free_mb) with highest free VRAM meeting min_free_mb, or None."""
    gpus = query_gpu_free_vram()
    if not gpus:
        return None
    best = max(gpus, key=lambda g: g[1])
    if best[1] >= min_free_mb:
        return (best[0], best[1])
    return None


def wait_for_gpu(
    min_free_mb: int,
    *,
    task_label: str,
    iso: str | None = None,
    poll_seconds: int = 30,
    sync_hub: bool = True,
) -> str:
    while True:
        choice = pick_best_gpu(min_free_mb)
        if choice is not None:
            gpu_id, free_mb = choice
            print(f"[gpu] Selected GPU {gpu_id} ({free_mb:,} MiB free >= {min_free_mb:,} MiB) for {task_label}", flush=True)
            return gpu_id
        gpus = query_gpu_free_vram()
        summary = ", ".join(f"GPU{i}:{f}MiB" for i, f, _ in gpus)
        print(f"[gpu] Waiting {poll_seconds}s for >= {min_free_mb:,} MiB free VRAM ({summary}) for {task_label}", flush=True)
        if sync_hub:
            heartbeat_agent(
                current_iso3=iso,
                current_task=f"Waiting for VRAM ({summary}) before {task_label}",
                status="idle",
            )
        time.sleep(poll_seconds)


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for ln in f if ln.strip())


def run_step(cmd: list[str], label: str) -> None:
    print(f"[exec:{label}] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = utc_now()
    state["gpus"] = [{"gpu": idx, "free_mb": f, "total_mb": t} for idx, f, t in query_gpu_free_vram()]
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def ensure_language_prepared(iso: str, args: argparse.Namespace) -> int:
    """Ensure Phase 1 harvest + zero-leakage splits exist; return train pair count."""
    lang_dir = ROOT / "data" / "languages" / iso
    train_path = lang_dir / "splits" / "train.jsonl"
    if not train_path.exists() or count_lines(train_path) == 0:
        meta = resolve_lang_meta(iso)
        print(f"\n[prepare] Harvesting + building zero-leakage splits for {meta['name']} ({iso})...", flush=True)
        if not args.no_sync:
            heartbeat_agent(current_iso3=iso, current_task=f"Harvesting & splitting {meta['name']}", status="active")
        cmd = [args.python_bin, str(SCRIPTS_DIR / "launch_language.py"), "--iso", iso, "--mode", "harvest_and_prove"]
        if args.no_sync:
            cmd.append("--no-sync")
        run_step(cmd, f"prepare-{iso}")
    return count_lines(train_path)


def ensure_data_exhausted(iso: str, args: argparse.Namespace, sync_hub: bool) -> None:
    """Pre-Draft Data-Exhaustion Gate: audit open & reference utilization before training/drafting."""
    audit_cmd = [args.python_bin, str(SCRIPTS_DIR / "audit_data_utilization.py"), "--iso", iso]
    try:
        run_step(audit_cmd, f"audit-{iso}")
    except Exception as exc:
        print(f"[audit-warn] {iso}: {exc}", flush=True)
        return

    report_path = ROOT / "data" / "languages" / iso / "data_utilization_report.json"
    if not report_path.exists():
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report.get("needs_enrichment"):
        return

    meta = resolve_lang_meta(iso)
    print(
        f"[enrichment-gate] {iso}: needs_enrichment=True (pending={report.get('pending_source_ids')}); "
        "running creative_harvest + synthesize_reference_knowledge before drafting...",
        flush=True,
    )
    if sync_hub:
        heartbeat_agent(current_iso3=iso, current_task=f"Enriching open+reference sources for {meta['name']}", status="active")
    if (SCRIPTS_DIR / "creative_harvest.py").exists():
        try:
            run_step([args.python_bin, str(SCRIPTS_DIR / "creative_harvest.py"), "--iso", iso], f"creative-{iso}")
        except Exception as exc:
            print(f"[enrichment-warn] creative_harvest({iso}): {exc}", flush=True)
    if (SCRIPTS_DIR / "synthesize_reference_knowledge.py").exists() and report.get("reference_sources_pending", 0) > 0:
        try:
            run_step([args.python_bin, str(SCRIPTS_DIR / "synthesize_reference_knowledge.py"), "--iso", iso], f"synth-{iso}")
        except Exception as exc:
            print(f"[enrichment-warn] synthesize({iso}): {exc}", flush=True)
    try:
        run_step(audit_cmd, f"reaudit-{iso}")
    except Exception:
        pass
    if sync_hub:
        publish_grammar_dossier(iso, ROOT / "data" / "languages" / iso)
        if report_path.exists():
            rep2 = json.loads(report_path.read_text(encoding="utf-8"))
            log_trace(
                stage="harvest",
                action="data_exhaustion_gate",
                iso3=iso,
                status="ok",
                summary=(
                    f"Data exhaustion gate for {meta['name']} ({iso}): utilization={rep2.get('utilization_pct')}%, "
                    f"open_parallel={rep2.get('counts', {}).get('open_parallel_pairs', 0)}, "
                    f"research_concepts={rep2.get('counts', {}).get('research_glossary_entries', 0)}"
                ),
                payload=rep2,
            )


def _maybe_run_shunt_audit(
    iso: str,
    args: argparse.Namespace,
    sync_hub: bool,
    draft_path: Path,
) -> None:
    """Run Macro Shunting audit by default unless `--skip-shunt-audit` is set; non-fatal on missing Node/WASM."""
    if getattr(args, "skip_shunt_audit", False):
        return
    if not draft_path.exists():
        return
    run_dir = ROOT / "runs" / f"{iso}_pilot"
    plan_path = run_dir / "shunt_plan.json"
    brief_path = run_dir / "shunt_brief.md"
    if (
        plan_path.exists()
        and brief_path.exists()
        and plan_path.stat().st_mtime >= draft_path.stat().st_mtime
    ):
        return
    shunt_cmd = [
        args.python_bin,
        str(SCRIPTS_DIR / "rosetta_shunt_controller.py"),
        "--iso", iso,
        "--mode", "audit-shunt",
    ]
    if sync_hub:
        shunt_cmd.append("--sync-hub")
    try:
        run_step(shunt_cmd, f"shunt-audit-{iso}")
    except Exception as exc:
        print(f"[shunt-audit-warn] {iso}: non-fatal shunt audit error ({exc})", flush=True)


def maybe_sync_to_aquilla(iso: str, args: argparse.Namespace) -> None:
    """Push completed drafts into Aquilla if an Aquilla token + project exist (human-edit-safe)."""
    cred_dir = Path.home() / ".config" / "project-rosetta"
    has_org = (cred_dir / "aquilla_org_token.json").exists()
    has_tok = has_org or (cred_dir / "aquilla_token.json").exists()
    if not has_tok:
        return
    reg_path = ROOT / "data" / "aquilla_projects.json"
    pid = None
    if reg_path.exists():
        try:
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            pid = (reg.get("projects") or {}).get(iso, {}).get("project_id")
        except Exception:
            pid = None
    if not pid and has_org:
        try:
            run_step(
                [args.python_bin, str(SCRIPTS_DIR / "aquilla_mcp_push.py"), "--ensure-project", "--iso", iso],
                f"aquilla-ensure-{iso}",
            )
            if reg_path.exists():
                reg = json.loads(reg_path.read_text(encoding="utf-8"))
                pid = (reg.get("projects") or {}).get(iso, {}).get("project_id")
        except Exception as exc:
            print(f"[aquilla-warn] ensure-project({iso}): {exc}", flush=True)
            return
    if not pid:
        return
    try:
        run_step(
            [
                args.python_bin,
                str(SCRIPTS_DIR / "aquilla_mcp_push.py"),
                "--push-translations",
                "--project-id",
                pid,
                "--iso",
                iso,
            ],
            f"aquilla-push-{iso}",
        )
    except Exception as exc:
        print(f"[aquilla-warn] push({iso}->{pid}): {exc}", flush=True)


def process_language(iso: str, args: argparse.Namespace, state: dict[str, Any]) -> str:
    iso = iso.strip().lower()
    meta = resolve_lang_meta(iso)
    sync_hub = not args.no_sync
    run_dir = ROOT / "runs" / f"{iso}_pilot"
    ckpt_dir = run_dir / "checkpoints"

    state["current_iso"] = iso
    save_state(state)

    train_count = ensure_language_prepared(iso, args)
    ensure_data_exhausted(iso, args, sync_hub)
    train_count = count_lines(ROOT / "data" / "languages" / iso / "splits" / "train.jsonl")
    if train_count == 0:
        msg = f"No zero-leakage parallel pairs found yet for {meta['name']} ({iso}); needs corpus harvest."
        print(f"[skip] {msg}", flush=True)
        if sync_hub:
            push_language_progress(iso, stage="needs_corpus", status="queued", progress_pct=15.0, summary=msg)
            log_trace(stage="harvest", action="needs_corpus", iso3=iso, status="warn", summary=msg)
        return "needs_corpus"

    # Regime A: Low-resource MTOB Bootstrap (< 500 parallel pairs)
    if train_count < 500:
        wb_path = run_dir / "whole_bible_v1.jsonl"
        ckpt_count = count_lines(run_dir / "mtob_draft_ckpt.jsonl")
        if ckpt_count >= args.mtob_max_verses and wb_path.exists():
            print(f"[done] {iso}: MTOB starter already has {ckpt_count} AI verses; skipping GPU re-run.", flush=True)
            _maybe_run_shunt_audit(iso, args, sync_hub, wb_path)
            maybe_sync_to_aquilla(iso, args)
            return "mtob_complete"

        gpu = wait_for_gpu(
            args.min_vram_infer,
            task_label=f"mtob-starter:{iso}",
            iso=iso,
            poll_seconds=args.poll_seconds,
            sync_hub=sync_hub,
        )
        cmd = [
            args.python_bin,
            str(SCRIPTS_DIR / "mtob_draft_starter.py"),
            "--iso", iso,
            "--max-verses", str(args.mtob_max_verses),
            "--port", str(args.port),
            "--parallel", str(args.parallel),
            "--gpu", gpu,
        ]
        if getattr(args, "skip_shunt_audit", False):
            cmd.append("--skip-shunt-audit")
        if sync_hub:
            cmd.append("--sync-hub")
        run_step(cmd, f"mtob-{iso}")
        _maybe_run_shunt_audit(iso, args, sync_hub, wb_path)
        maybe_sync_to_aquilla(iso, args)
        return "mtob_complete"

    # Regime B: Full Dual QLoRA + Held-Out Eval + Whole-Bible Draft + Blind BT (>= 500 pairs)
    fwd_gguf = ckpt_dir / f"{iso}_fwd.gguf"
    rev_gguf = ckpt_dir / f"{iso}_rev.gguf"
    if not (fwd_gguf.exists() and rev_gguf.exists()):
        gpu = wait_for_gpu(
            args.min_vram_qlora,
            task_label=f"train-qlora:{iso}",
            iso=iso,
            poll_seconds=args.poll_seconds,
            sync_hub=sync_hub,
        )
        cmd = [
            args.python_bin,
            str(SCRIPTS_DIR / "train_pilot_loras.py"),
            "--iso", iso,
            "--gpu", gpu,
        ]
        if sync_hub:
            cmd.append("--sync-hub")
        run_step(cmd, f"qlora-{iso}")

    eval_summary = run_dir / "eval_summary.json"
    if not eval_summary.exists():
        gpu = wait_for_gpu(
            args.min_vram_infer,
            task_label=f"eval-test:{iso}",
            iso=iso,
            poll_seconds=args.poll_seconds,
            sync_hub=sync_hub,
        )
        cmd = [
            args.python_bin,
            str(SCRIPTS_DIR / "pilot_translate_and_bt.py"),
            "--iso", iso,
            "--mode", "eval-test",
            "--port", str(args.port),
            "--parallel", str(args.parallel),
            "--gpu", gpu,
        ]
        if sync_hub:
            cmd.append("--sync-hub")
        run_step(cmd, f"eval-{iso}")

    wb_path = run_dir / "whole_bible_v1.jsonl"
    if not wb_path.exists() or count_lines(wb_path) < 30000:
        gpu = wait_for_gpu(
            args.min_vram_infer,
            task_label=f"draft-ot:{iso}",
            iso=iso,
            poll_seconds=args.poll_seconds,
            sync_hub=sync_hub,
        )
        cmd = [
            args.python_bin,
            str(SCRIPTS_DIR / "pilot_translate_and_bt.py"),
            "--iso", iso,
            "--mode", "draft-ot",
            "--port", str(args.port),
            "--parallel", str(args.parallel),
            "--gpu", gpu,
        ]
        if sync_hub:
            cmd.append("--sync-hub")
        run_step(cmd, f"draft-{iso}")

    bt_path = run_dir / "whole_bible_v1_bt.jsonl"
    if not bt_path.exists() or count_lines(bt_path) < 30000:
        gpu = wait_for_gpu(
            args.min_vram_infer,
            task_label=f"backtranslate-all:{iso}",
            iso=iso,
            poll_seconds=args.poll_seconds,
            sync_hub=sync_hub,
        )
        cmd = [
            args.python_bin,
            str(SCRIPTS_DIR / "pilot_translate_and_bt.py"),
            "--iso", iso,
            "--mode", "backtranslate-all",
            "--port", str(args.port),
            "--parallel", str(args.parallel),
            "--gpu", gpu,
        ]
        if sync_hub:
            cmd.append("--sync-hub")
        run_step(cmd, f"bt-{iso}")

    if sync_hub:
        human_count = count_lines(ROOT / "data" / "languages" / iso / "seed_scripture.jsonl")
        total_lines = count_lines(wb_path)
        ai_count = max(0, total_lines - human_count)
        push_language_progress(
            iso,
            stage="whole_bible_drafted",
            status="active",
            progress_pct=96.0,
            verses_human_spine=human_count,
            verses_ai_drafted=ai_count,
            summary=f"Completed Dual QLoRA Whole Bible + Blind BT for {meta['name']} ({iso}): {human_count:,} human + {ai_count:,} AI verses.",
        )
        log_trace(
            stage="qa",
            action="whole_bible_complete",
            iso3=iso,
            status="ok",
            summary=f"Whole Bible + Blind BT finished for {meta['name']} ({iso})",
            payload={"human_verses": human_count, "ai_verses": ai_count, "total_verses": total_lines},
        )
    _maybe_run_shunt_audit(iso, args, sync_hub, wb_path)
    maybe_sync_to_aquilla(iso, args)
    return "whole_bible_complete"


def discover_queue(base_queue: list[str]) -> list[str]:
    """Return configured queue plus any extra prepared data/languages/* directories."""
    ordered = [x.strip().lower() for x in base_queue if x.strip()]
    seen = set(ordered)
    langs_dir = ROOT / "data" / "languages"
    if langs_dir.exists():
        for d in sorted(langs_dir.iterdir()):
            iso = d.name.strip().lower()
            if d.is_dir() and len(iso) == 3 and iso not in seen and iso != "mgh":
                ordered.append(iso)
                seen.add(iso)
    return ordered


def main() -> None:
    ap = argparse.ArgumentParser(description="Continuous 24/7 Project Rosetta GPU factory daemon")
    ap.add_argument("--queue", default="gju,kde,taj,bjn,mai,fuv,mui,btm")
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--mtob-max-verses", type=int, default=100)
    ap.add_argument("--poll-seconds", type=int, default=30)
    ap.add_argument("--min-vram-infer", type=int, default=4500)
    ap.add_argument("--min-vram-qlora", type=int, default=7500)
    ap.add_argument("--python-bin", default=sys.executable)
    ap.add_argument("--once", action="store_true", help="Run one full pass over queue and exit")
    ap.add_argument("--no-sync", action="store_true", help="Disable hub syncing")
    ap.add_argument(
        "--skip-shunt-audit",
        action="store_true",
        help="Disable automatic Macro Shunting audit (rosetta_shunt_controller.py --mode audit-shunt)",
    )
    ap.add_argument(
        "--enable-shunt-audit",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = ap.parse_args()

    base_queue = [q.strip().lower() for q in args.queue.split(",") if q.strip()]
    state: dict[str, Any] = {
        "pid": os.getpid(),
        "started_at": utc_now(),
        "agent_id": DEFAULT_AGENT_ID,
        "queue": base_queue,
        "current_iso": None,
        "results": {},
        "errors": {},
        "cycles": 0,
    }
    save_state(state)

    sync_hub = not args.no_sync
    if sync_hub:
        heartbeat_agent(
            current_iso3=base_queue[0] if base_queue else None,
            current_task=f"24/7 Factory Daemon started ({','.join(base_queue)})",
            status="active",
        )

    while True:
        state["cycles"] += 1
        queue = discover_queue(base_queue)
        state["queue"] = queue
        save_state(state)

        for iso in queue:
            try:
                outcome = process_language(iso, args, state)
                state["results"][iso] = {"outcome": outcome, "at": utc_now()}
                state["errors"].pop(iso, None)
            except Exception as exc:
                tb = traceback.format_exc(limit=8)
                print(f"[daemon-error] {iso}: {exc}\n{tb}", flush=True)
                state["errors"][iso] = {"error": str(exc), "at": utc_now()}
                if sync_hub:
                    log_trace(
                        stage="qa",
                        action="daemon_language_error",
                        iso3=iso,
                        status="fail",
                        summary=f"Daemon error on {iso}: {exc}",
                        payload={"traceback": tb[-1500:]},
                    )
            finally:
                state["current_iso"] = None
                save_state(state)

        if args.once:
            if sync_hub:
                heartbeat_agent(current_task="Single pass complete (--once)", status="idle")
            print("[daemon] Completed --once pass; exiting cleanly.", flush=True)
            break

        if sync_hub:
            heartbeat_agent(
                current_task=f"Cycle {state['cycles']} complete; polling {args.poll_seconds}s for new work",
                status="idle",
            )
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
