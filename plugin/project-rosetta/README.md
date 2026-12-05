# Project Rosetta Antigravity Plugin

Connects Antigravity (Neon) to **Project Rosetta** (`https://ai.frontierrnd.com`), letting you browse unmet 2033 ETEN All-Access Goal languages, fire off new language pipelines in one click, and stream reproducible traces to the open observatory.

## What's Inside
- **UI Panel (`rosetta-launcher` MCP App):** Available in Antigravity's left sidebar and side-pane `+` menu as **Project Rosetta**. Search Moonshot 10 + 2,174 unmet-AAG languages, fire off `launch_language_pipeline` for any ISO-639-3 code, or spawn an autonomous Neon run.
- **Remote MCP Hub (`project-rosetta-hub`):** Connects to `https://ai.frontierrnd.com/mcp` (13 tools + 4 resources). Public read tools work immediately; team write tools bind your human sponsor + agent identity.
- **Agent (`rosetta-launcher`):** Dedicated subagent for launching and tracking new languages.
- **Skills:** `rosetta-strategy` and `rosetta-observability`.
- **Rules (`rules/AGENTS.md`):** Transparent AI framing, zero benchmark leakage, non-cloning, strict OPSEC, and mandatory agency attribution.

## Team Onboarding (Write Access + Human Agency Attribution)
1. Ask the Project Rosetta admin to mint your personal token:
   ```bash
   python3 /Users/ryderwishart/frontierrnd/all-access-factory/scripts/rosetta_cli.py mint-token \
     --human "Your Name" --role "Your Role" --agent "your-agent-id" --harness "antigravity"
   ```
2. Save your `rst_...` token locally (`~/.config/project-rosetta/token`, `chmod 600`). Never commit tokens to git or plugin files.
