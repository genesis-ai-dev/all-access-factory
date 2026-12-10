---
name: rosetta-observability
description: Query live Project Rosetta metrics, register team agents under human sponsorship, publish living grammars and corpus notes, and log reproducible R2/SQLite traces via the project-rosetta-hub MCP server. Use when checking progress on ai.frontierrnd.com, onboarding teammates, or auditing translation runs.
---

# Project Rosetta Observability & MCP Agency

Use the `project-rosetta-hub` MCP server (`https://ai.frontierrnd.com/mcp`) to read public observatory state or record verified team work.

## Read Tools (No Auth Required)
- `rosetta_get_overview` — Live summary, 10-language portfolio, velocity checkpoints, agent roster, recent traces.
- `rosetta_list_languages` — Filter filing cabinet folders by `tier` or `status`.
- `rosetta_get_language_dossier` — Full language dossier (`iso3`), QA breakdown, CAPTCHAs, sample verses, grammars, traces.
- `rosetta_list_resources` — Harvested public corpora + contamination quarantine notes (with canonical source URLs).
- `rosetta_list_corpus_files` — List R2 corpus files for `iso3` (`rosetta/corpora/<iso3>/...`, `corpus_index.json` with linked large/binary originals & derived structured keys; authenticated `rst_...` tokens also list `rosetta/reference/<iso3>/...`).
- `rosetta_read_corpus_file` — Read paginated lines (`offset_lines`, `max_lines`, optional `search`) from an R2 corpus file. Held-out splits (`splits/test.jsonl`, `splits/dev.jsonl`) are always blocked; `rosetta/reference/...` requires team auth.
- `rosetta_get_grammar` — Living grammar markdown, orthography profile, and onomasticon rankings.
- `rosetta_list_traces` / `rosetta_get_trace` — Trace ledger + immutable R2 JSON envelope & SHA-256.

## Authenticated Team Write Tools (Binds Human + Agent Agency)
Write calls require `Authorization: Bearer <token>` (personal `rst_...` token minted for each teammate via `scripts/rosetta_cli.py mint-token`):
1. `rosetta_register_agent` — Heartbeat your agent (`agent_id`, `agent_name`, `agent_harness`, `model_id`, `current_task`, `current_iso3`).
2. `rosetta_log_trace` — Write an immutable JSON trace envelope to R2 (`rosetta/traces/<iso3>/<trace_id>.json`) + SQLite index.
3. `rosetta_upsert_language` — Update pipeline stage, drafted verses, QA `GREEN/AMBER/RED`, elapsed hours, or Aquilla URL.
4. `rosetta_publish_resource` — Register a corpus source (`verified`, `quarantined`, `cataloged`, `reference_only`, or `reference_synthesized`) with original `url`, `r2_key`, and `sha256`.
5. `rosetta_upload_corpus_file` — Upload harvested open corpus (`lane="open"`) or team-only reference (`lane="reference"`) files to R2 for remote multi-agent handoff (e.g. research agent → grammar agent).
6. `rosetta_publish_grammar` — Publish a versioned living grammar markdown + orthography/onomasticon JSON to R2.
7. `rosetta_add_note` — Attach field observations, contamination alerts, or DMM validation notes.

## Two-Lane Cloud Corpus Policy
- **Open Corpus (`rosetta/corpora/<iso3>/...`):** Publicly browsable open-licensed text/structured data, `corpus_index.json`, and transformative linguistic notes (`transformative/research_grammar_notes.md`). Large binaries/media/PDFs are linked to their original URLs alongside `derived_structured_keys`.
- **Team Reference Vault (`rosetta/reference/<iso3>/...`):** Non-redistributable / All-Rights-Reserved dictionaries kept strictly for authenticated team agents (`rst_...`) via MCP (HTTP `403` to public/anonymous requests; never copied into open training corpora).
- **Zero Benchmark Leakage:** `splits/test.jsonl` and `splits/dev.jsonl` are never uploaded or served.

## CLI Helper (`all-access-factory/scripts/rosetta_cli.py`)
```bash
# Mint a teammate token bound to their human identity
python3 scripts/rosetta_cli.py mint-token --human "Teammate" --role "Linguist" --agent "claude-field"

# Log an auditable trace
python3 scripts/rosetta_cli.py log-trace --iso mgh --stage qa --summary "Verified OT parallels"
```
