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
- `rosetta_list_resources` — Harvested public corpora + contamination quarantine notes.
- `rosetta_get_grammar` — Living grammar markdown, orthography profile, and onomasticon rankings.
- `rosetta_list_traces` / `rosetta_get_trace` — Trace ledger + immutable R2 JSON envelope & SHA-256.

## Authenticated Team Write Tools (Binds Human + Agent Agency)
Write calls require `Authorization: Bearer <token>` (personal `rst_...` token minted for each teammate via `scripts/rosetta_cli.py mint-token`):
1. `rosetta_register_agent` — Heartbeat your agent (`agent_id`, `agent_name`, `agent_harness`, `model_id`, `current_task`, `current_iso3`).
2. `rosetta_log_trace` — Write an immutable JSON trace envelope to R2 (`rosetta/traces/<iso3>/<trace_id>.json`) + SQLite index.
3. `rosetta_upsert_language` — Update pipeline stage, drafted verses, QA `GREEN/AMBER/RED`, elapsed hours, or Aquilla URL.
4. `rosetta_publish_resource` — Register a corpus source (`verified`, `quarantined`, or `cataloged`).
5. `rosetta_publish_grammar` — Publish a versioned living grammar markdown + orthography/onomasticon JSON to R2.
6. `rosetta_add_note` — Attach field observations, contamination alerts, or DMM validation notes.

## CLI Helper (`all-access-factory/scripts/rosetta_cli.py`)
```bash
# Mint a teammate token bound to their human identity
python3 scripts/rosetta_cli.py mint-token --human "Teammate" --role "Linguist" --agent "claude-field"

# Log an auditable trace
python3 scripts/rosetta_cli.py log-trace --iso mgh --stage qa --summary "Verified OT parallels"
```
