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
from rosetta_playbook import (
    compute_seed_pack_hash,
    load_or_init_playbook,
    stage_matches_hash,
    write_run_manifest_stage,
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


def _maybe_run_repair_v2(
    iso: str,
    args: argparse.Namespace,
    sync_hub: bool,
    playbook: dict[str, Any],
    seed_hash: str,
) -> bool:
    """Run Layer 6 Closed-Loop Monotonic Repair (v1 -> v2) once qa_audit_v1 is ready."""
    if getattr(args, "skip_repair", False):
        return False
    strat = playbook.get("strategy") or {}
    if not strat.get("enable_repair_v2", True):
        return False

    run_dir = ROOT / "runs" / f"{iso}_pilot"
    qa_v1 = run_dir / "qa_audit_v1.jsonl"
    v2_bt = run_dir / "whole_bible_v2_bt.jsonl"
    qa_v2_sum = run_dir / "qa_audit_v2_summary.json"
    if not qa_v1.exists():
        return False
    if v2_bt.exists() and qa_v2_sum.exists() and v2_bt.stat().st_mtime >= qa_v1.stat().st_mtime:
        return False

    fwd_gguf = run_dir / "checkpoints" / f"{iso}_fwd.gguf"
    rev_gguf = run_dir / "checkpoints" / f"{iso}_rev.gguf"
    if not (fwd_gguf.exists() and rev_gguf.exists()):
        return False

    max_repair = int(strat.get("max_repair_verses") or getattr(args, "max_repair", 1500))
    base_model = (playbook.get("models") or {}).get("draft_gguf") or "qwen3-4b"
    gpu = wait_for_gpu(
        args.min_vram_infer,
        task_label=f"repair-v2:{iso}",
        iso=iso,
        poll_seconds=args.poll_seconds,
        sync_hub=sync_hub,
    )
    cmd = [
        args.python_bin,
        str(SCRIPTS_DIR / "autonomous_repair_and_export.py"),
        "--iso", iso,
        "--run-dir", str(run_dir),
        "--max-repair", str(max_repair),
        "--port", str(args.port),
        "--parallel", str(args.parallel),
        "--gpu", gpu,
        "--base-model", str(base_model),
    ]
    if sync_hub:
        cmd.append("--sync-hub")
    try:
        run_step(cmd, f"repair-v2-{iso}")
        write_run_manifest_stage(run_dir, "repair_v2", seed_hash, {"max_repair": max_repair, "base_model": base_model})
        return True
    except Exception as exc:
        print(f"[repair-warn] {iso}: non-fatal Layer 6 repair error ({exc})", flush=True)
        return False


def _maybe_process_community_contributions(args: argparse.Namespace, sync_hub: bool) -> bool:
    """Pull, Locked-Judge verify, and merge pending_qa community contributions from hub."""
    if getattr(args, "skip_community_contributions", False):
        return False
    script = SCRIPTS_DIR / "process_community_contributions.py"
    if not script.exists():
        return False
    cmd = [args.python_bin, str(script), "--apply-reviews"]
    if sync_hub:
        cmd.append("--sync-hub")
    try:
        out = subprocess.check_output(cmd, cwd=str(ROOT), text=True, timeout=180)
        parsed = json.loads(out) if out.strip().startswith("{") else {}
        checked = int(parsed.get("checked") or 0)
        passed = int(parsed.get("passed") or 0)
        if checked > 0:
            print(
                f"[community] Locked Judge processed {checked} pending_qa contributions "
                f"(passed={passed}, merged_isos={parsed.get('merged_isos')})",
                flush=True,
            )
            return True
    except Exception as exc:
        print(f"[community-warn] non-fatal contribution check error ({exc})", flush=True)
    return False


def _maybe_run_qa_and_captcha(
    iso: str,
    args: argparse.Namespace,
    sync_hub: bool,
    bt_path: Path,
) -> bool:
    """Run 7-layer QA + Objective Falsification CAPTCHA v2 automatically after back-translation."""
    if not bt_path.exists():
        return False
    did_work = False
    run_dir = ROOT / "runs" / f"{iso}_pilot"
    qa_jsonl = run_dir / "qa_audit_v1.jsonl"
    qa_sum = run_dir / "qa_audit_v1_summary.json"
    captcha_rep = run_dir / "rosetta_captcha_report.json"

    if not getattr(args, "skip_qa", False):
        need_qa = (
            not qa_jsonl.exists()
            or not qa_sum.exists()
            or qa_jsonl.stat().st_mtime < bt_path.stat().st_mtime
        )
        if need_qa:
            qa_cmd = [
                args.python_bin,
                str(SCRIPTS_DIR / "autonomous_qa_engine.py"),
                "--iso", iso,
                "--mode", "audit-bible",
                "--run-dir", str(run_dir),
                "--input", bt_path.name,
                "--out-prefix", "qa_audit_v1",
            ]
            if sync_hub:
                qa_cmd.append("--sync-hub")
            try:
                run_step(qa_cmd, f"qa-{iso}")
                did_work = True
            except Exception as exc:
                print(f"[qa-warn] {iso}: non-fatal QA audit error ({exc})", flush=True)

    if not getattr(args, "skip_captcha", False) and qa_jsonl.exists():
        need_captcha = (
            not captcha_rep.exists()
            or captcha_rep.stat().st_mtime < qa_jsonl.stat().st_mtime
        )
        if need_captcha:
            cap_cmd = [
                args.python_bin,
                str(SCRIPTS_DIR / "rosetta_captcha.py"),
                "--iso", iso,
                "--qa-jsonl", str(qa_jsonl),
                "--sample-n", "2000",
            ]
            blind_url = getattr(args, "blind_auditor_url", None)
            if blind_url:
                cap_cmd.extend([
                    "--blind-auditor-url", str(blind_url),
                    "--blind-sample-n", str(getattr(args, "blind_sample_n", 80)),
                ])
            if sync_hub:
                cap_cmd.append("--sync-hub")
            try:
                run_step(cap_cmd, f"captcha-{iso}")
                did_work = True
            except Exception as exc:
                print(f"[captcha-warn] {iso}: non-fatal CAPTCHA error ({exc})", flush=True)
    return did_work


def maybe_sync_to_aquilla(iso: str, args: argparse.Namespace) -> None:
    """Reconcile drafts with R2 and run bidirectional Aquilla <-> Rosetta sync (human-edit-safe)."""
    sync_script = SCRIPTS_DIR / "aquilla_rosetta_sync.py"
    cred_dir = Path.home() / ".config" / "project-rosetta"
    has_org = (cred_dir / "aquilla_org_token.json").exists()
    has_tok = has_org or (cred_dir / "aquilla_token.json").exists()

    if sync_script.exists():
        cmd = [args.python_bin, str(sync_script), "--once", "--iso", iso]
        if has_org:
            cmd.append("--ensure-projects")
        if not has_tok:
            # Still mirror freshly drafted verses to R2 even without an Aquilla token.
            cmd.extend(["--no-pull", "--no-push"])
        try:
            run_step(cmd, f"aquilla-r2-sync-{iso}")
        except Exception as exc:
            print(f"[aquilla-warn] bidirectional sync({iso}): {exc}", flush=True)
        return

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


def _maybe_filter_opus(iso: str, args: argparse.Namespace) -> None:
    """Filter OPUS slices on human-spine purity before QLoRA training when not yet audited."""
    lang_dir = ROOT / "data" / "languages" / iso
    report_path = lang_dir / "opus_purity_report.json"
    fwd_gguf = ROOT / "runs" / f"{iso}_pilot" / "checkpoints" / f"{iso}_fwd.gguf"
    if report_path.exists() or fwd_gguf.exists():
        return
    if not (lang_dir / "seed_parallel.jsonl").exists():
        return
    try:
        run_step(
            [
                args.python_bin,
                str(SCRIPTS_DIR / "filter_opus_with_fastnat.py"),
                "--iso", iso,
                "--apply",
                "--rebuild-splits",
            ],
            f"opus-purity-{iso}",
        )
    except Exception as exc:
        print(f"[opus-purity-warn] {iso}: non-fatal OPUS filter error ({exc})", flush=True)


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
    _maybe_filter_opus(iso, args)
    playbook = load_or_init_playbook(iso, save=True)
    base_model = (playbook.get("models") or {}).get("draft_gguf") or "qwen3-4b"
    qlora_threshold = int((playbook.get("strategy") or {}).get("qlora_threshold_pairs") or 500)
    mtob_target_verses = max(
        int(args.mtob_max_verses),
        int((playbook.get("strategy") or {}).get("mtob_max_verses") or 100),
    )
    seed_hash = compute_seed_pack_hash(iso, base_model=base_model)["seed_pack_hash"]

    train_count = count_lines(ROOT / "data" / "languages" / iso / "splits" / "train.jsonl")
    if train_count == 0:
        msg = f"No zero-leakage parallel pairs found yet for {meta['name']} ({iso}); needs corpus harvest."
        print(f"[skip] {msg}", flush=True)
        if sync_hub and not stage_matches_hash(run_dir, "needs_corpus_logged", seed_hash):
            push_language_progress(iso, stage="needs_corpus", status="queued", progress_pct=15.0, summary=msg)
            log_trace(stage="harvest", action="needs_corpus", iso3=iso, status="warn", summary=msg)
            write_run_manifest_stage(run_dir, "needs_corpus_logged", seed_hash)
        return "needs_corpus"

    # Regime A: Low-resource MTOB Bootstrap (< qlora_threshold parallel pairs)
    if train_count < qlora_threshold:
        wb_path = run_dir / "whole_bible_v1.jsonl"
        ckpt_count = count_lines(run_dir / "mtob_draft_ckpt.jsonl")
        hash_fresh = stage_matches_hash(run_dir, "mtob_draft", seed_hash)
        if hash_fresh and ckpt_count >= mtob_target_verses and wb_path.exists():
            _maybe_run_shunt_audit(iso, args, sync_hub, wb_path)
            if not stage_matches_hash(run_dir, "aquilla_pushed", seed_hash):
                maybe_sync_to_aquilla(iso, args)
                write_run_manifest_stage(run_dir, "aquilla_pushed", seed_hash)
            return "mtob_up_to_date"

        if not hash_fresh and ckpt_count > 0:
            print(
                f"[upgrade] {iso}: seed_pack_hash changed ({seed_hash}); re-running MTOB starter ({mtob_target_verses}v, model={base_model})",
                flush=True,
            )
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
            "--max-verses", str(mtob_target_verses),
            "--port", str(args.port),
            "--parallel", str(args.parallel),
            "--gpu", gpu,
            "--base-model", str(base_model),
        ]
        if getattr(args, "skip_shunt_audit", False):
            cmd.append("--skip-shunt-audit")
        if sync_hub:
            cmd.append("--sync-hub")
        run_step(cmd, f"mtob-{iso}")
        _maybe_run_shunt_audit(iso, args, sync_hub, wb_path)
        maybe_sync_to_aquilla(iso, args)
        write_run_manifest_stage(run_dir, "aquilla_pushed", seed_hash)
        return "mtob_upgraded"

    # Regime B: Full Dual QLoRA + Held-Out Eval + Whole-Bible Draft + Blind BT + QA + Repair (>= 500 pairs)
    did_work = False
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
        write_run_manifest_stage(run_dir, "qlora_train", seed_hash)
        did_work = True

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
            "--base-model", str(base_model),
        ]
        if sync_hub:
            cmd.append("--sync-hub")
        run_step(cmd, f"eval-{iso}")
        did_work = True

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
            "--base-model", str(base_model),
        ]
        if sync_hub:
            cmd.append("--sync-hub")
        run_step(cmd, f"draft-{iso}")
        did_work = True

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
            "--base-model", str(base_model),
        ]
        if sync_hub:
            cmd.append("--sync-hub")
        run_step(cmd, f"bt-{iso}")
        did_work = True

    # Log whole_bible_complete to hub ONCE per seed_pack_hash (stops infinite trace spam!)
    if sync_hub and (did_work or not stage_matches_hash(run_dir, "hub_complete_logged", seed_hash)):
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
            payload={"human_verses": human_count, "ai_verses": ai_count, "total_verses": total_lines, "seed_pack_hash": seed_hash},
        )
        write_run_manifest_stage(run_dir, "hub_complete_logged", seed_hash)

    qa_did = _maybe_run_qa_and_captcha(iso, args, sync_hub, bt_path)
    did_work = did_work or qa_did
    _maybe_run_shunt_audit(iso, args, sync_hub, wb_path)
    rep_did = _maybe_run_repair_v2(iso, args, sync_hub, playbook, seed_hash)
    did_work = did_work or rep_did
    if did_work or not stage_matches_hash(run_dir, "aquilla_pushed", seed_hash):
        maybe_sync_to_aquilla(iso, args)
        write_run_manifest_stage(run_dir, "aquilla_pushed", seed_hash)
    return "whole_bible_updated" if did_work else "whole_bible_up_to_date"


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
        "--skip-qa",
        action="store_true",
        help="Disable automatic 7-Layer QA audit after backtranslate-all",
    )
    ap.add_argument(
        "--skip-captcha",
        action="store_true",
        help="Disable automatic Objective Falsification CAPTCHA v2 after QA audit",
    )
    ap.add_argument(
        "--skip-repair",
        action="store_true",
        help="Disable automatic Layer 6 closed-loop monotonic repair (v1 -> v2)",
    )
    ap.add_argument(
        "--max-repair",
        type=int,
        default=1500,
        help="Default max RED/hard-defect verses per language for Layer 6 repair",
    )
    ap.add_argument(
        "--skip-community-contributions",
        action="store_true",
        help="Disable pulling & Locked-Judge verifying pending_qa community contributions",
    )
    ap.add_argument(
        "--blind-auditor-url",
        default=None,
        help="Optional independent OpenAI-compatible LLM endpoint for blind MTOB auditing (e.g. http://127.0.0.1:5801/v1/chat/completions)",
    )
    ap.add_argument(
        "--blind-sample-n",
        type=int,
        default=80,
        help="Number of AI verses per language to sample for independent blind auditing",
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
        cycle_did_work = _maybe_process_community_contributions(args, sync_hub)
        queue = discover_queue(base_queue)
        state["queue"] = queue
        save_state(state)

        for iso in queue:
            try:
                outcome = process_language(iso, args, state)
                if outcome not in ("mtob_up_to_date", "whole_bible_up_to_date", "needs_corpus"):
                    cycle_did_work = True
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

        sleep_s = args.poll_seconds if cycle_did_work else max(args.poll_seconds, 180)
        if sync_hub:
            heartbeat_agent(
                current_task=f"Cycle {state['cycles']} complete; polling {sleep_s}s for new work",
                status="idle",
            )
        time.sleep(sleep_s)


if __name__ == "__main__":
    main()
