# Project Rosetta Technical Reference

## Repository & Proven Pilot
- **Factory root:** `/Users/ryderwishart/frontierrnd/all-access-factory`
- **Live Observatory & MCP Hub:** `https://ai.frontierrnd.com` (`/mcp` Streamable HTTP)
- **Pilot #1 (`mgh` Makhuwa-Meetto):** 30,952 canonical verses (9,520 human open spine + 21,432 AI OT verses), `40.29 chrF++` held-out on 37 unseen chapters, `63.61%` whole-Bible `GREEN`, `99.75%` adversarial 50%-omission CAPTCHA rejection, imported onto 34,181 pure-virtualized Berean Standard Bible (BSB) source cells in Aquilla (`6fca31a3-eca7-477a-8726-5ad8948698e1`).

## Key Scripts (`all-access-factory/scripts/`)
- `score_aag_candidates.py` — Phase 0 candidate scorer across Joshua Project, Glottolog, eBible, Door43, and optional ProgressBible CSV.
- `harvest_language.py` — Phase 1 multi-source seed builder (`seed_parallel.jsonl`, `seed_monolingual.txt`, `lexicon.tsv`, `orthography_profile.json`, `grammar_dossier.md`).
- `rosetta_public_docs.py` — UN OHCHR 615-edition UDHR & civic parallel document scanner.
- `build_benchmark_split.py` — Zero-leakage chapter-held-out `train`/`dev`/`test` splitter.
- `train_pilot_loras.py` — Trains forward (`fwd`) and strictly blind reverse (`rev`) QLoRAs.
- `pilot_translate_and_bt.py` — Drafts missing books + runs statistical IBM1 & blind neural back-translation.
- `autonomous_qa_engine.py` — 7-layer beyond-consultant QA engine + OT parallel consistency audit.
- `autonomous_repair_and_export.py` — Layer 6 closed-loop monotonic repair + USFM 3.0 + Aquilla QA heatmap + DMM DBS kit exporter.
- `rosetta_onomasticon.py` — 6-system proper-noun convention classifier + spelling fission detector.
- `rosetta_shunt_controller.py` — Default Macro UP / Micro DOWN Shunting Controller (`FastIso` + `FastNat` WASM via `rosetta_shunt_fast_bridge.mjs`, `EpistemicGapAuditor`, `Char4GramNonCloningGuard`); writes `shunt_plan.json`, `shunt_report.md`, and `shunt_brief.md` consumed by LLM prompt builders and Neon orchestrator.
- `rosetta_captcha.py` — Blind 4-way adversarial CAPTCHA suite (polarity-flip, omission, same-book neighbor).
- `aquilla_mcp_push.py` — RFC 8628 + Streamable HTTP pusher onto Aquilla virtualized BSB cells.
- `sync_rosetta_hub.py` & `rosetta_cli.py` — Sync artifacts to R2/SQLite and log authenticated MCP traces.
