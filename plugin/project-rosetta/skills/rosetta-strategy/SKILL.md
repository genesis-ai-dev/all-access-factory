---
name: rosetta-strategy
description: End-to-end Project Rosetta workflow for autonomous 66-book Bible translation across unmet 2033 ETEN All-Access Goal languages, including the one-click Rosetta Launcher, 12-source harvesting, Dual QLoRA drafting, 7-layer QA, Pre-Owner Proof Path, and DMM ownership handoff. Use when working on Project Rosetta, launching a new language, Moonshot 10, all-access-factory, or ETEN AAGs.
---

# Project Rosetta Strategy

Execute Frontier R&D's autonomous full-Bible pipeline while working in public on `https://ai.frontierrnd.com`.

## Instant Launch (UI Panel or Chat)
- **Open Launcher UI:** Call `open_rosetta_launcher({})` (also available in the left sidebar and side-pane `+` menu as **Project Rosetta**) to browse the Moonshot 10 and 2,174 unmet-AAG candidates and fire off any ISO-639-3 language.
- **Direct Chat Launch:** Call `list_aag_candidates` to search candidates, `launch_language_pipeline({ iso3 })` to fire the background harvest + split + UN UDHR + onomasticon + hub sync pipeline, and `get_launch_job_status` to inspect logs.

## End-to-End Phases
1. **Check Live State First:** Call `rosetta_get_overview` and `rosetta_get_language_dossier` via `project-rosetta-hub` MCP before modifying an active ISO-639-3 language.
2. **Phase 0 — AAG Selection & OPSEC Gate:** Score candidates with `scripts/score_aag_candidates.py` across Tier 1 (500k+ OT gaps), Tier 2 (Portions-only), and Tier 3 (Zero-scripture MTOB). Classify every language as `OPEN`, `SENSITIVE`, or `RESTRICTED` before touching cloud logs.
3. **Phase 1 — 12-Source Harvester & Quarantine:** `scripts/launch_language.py --iso <iso3>` runs `harvest_language.py`, `build_benchmark_split.py`, `rosetta_public_docs.py`, and `rosetta_onomasticon.py` for any Moonshot or unmet-AAG ISO. Quarantine dialect-contaminated slices via `rosetta_publish_resource(status="quarantined")`.
4. **Phase 2 — Dual QLoRA + 4-Stage Curriculum (`hermes-linux`):** Keep `splits/test.jsonl` zero-leakage; train 63 MB `fwd` + blind `rev` QLoRAs (`Qwen3-4B` / `Qwen 4`) with sister Full-Bible pivots + `AQU-2727` + `lexicon.tsv`.
5. **Phase 3 — 7-Layer QA & Pre-Owner Proof Path:** Run `autonomous_qa_engine.py`, monotonic repair (`autonomous_repair_and_export.py`), `rosetta_onomasticon.py`, and blind 4-way `rosetta_captcha.py` against a sealed 100-verse Golden-Path vault.
6. **Phase 4 — Aquilla & DMM Ownership Flywheel:** Import virtualized BSB source cells + target translations into Aquilla via MCP, ship the 30-story DBS Starter Kit, and run the 15-minute LoRA refresh when local DMM leaders revise ~500–1,000 verses.

## Default Macro Shunting Controller (`rosetta_shunt_controller.py`)
- Runs **by default** after drafting in `rosetta_factory_daemon.py` and `mtob_draft_starter.py` (opt out with `--skip-shunt-audit`), writing `runs/<iso>_pilot/shunt_plan.json`, `shunt_report.md`, and `shunt_brief.md`.
- LLM prompt builders (`rosetta_prompt_engine.py`, `pilot_translate_and_bt.py`, `mtob_draft_starter.py`, `autonomous_repair_and_export.py`) automatically consume `ShuntContext` for chapter term locks, span flags, and epistemic-gap cautions, and `launch_neon_orchestrator` injects `shuntSummary` + `shunt_brief.md` into Neon orchestration prompts.

For full metrics and script details, see [REFERENCE.md](REFERENCE.md).
