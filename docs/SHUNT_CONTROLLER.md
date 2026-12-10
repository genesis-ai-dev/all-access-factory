# Project Rosetta — Macro Shunting Controller (`rosetta_shunt_controller.py`)

## Why Shunting Exists (Plain English)

When a QLoRA model drafts 21,000+ Old Testament verses one verse at a time, three things break even when individual sentences look fine:

1. **Chapter-wide terminology drift:** An OT concept like *covenant*, *offering*, or *tabernacle* gets translated one way in Exodus 25 and a completely different way in Exodus 27.
2. **Isolated fixes breaking flow:** Repairing a single bad verse without seeing its neighbors can fix a missing clause while creating a repeat loop or context bleed.
3. **Silent guessing on unknown concepts:** When the model hits a word it never saw in its training spine, it often guesses instead of flagging the gap.

**Shunting** borrows from Systemic Functional Linguistics (SFL): you **zoom UP** to the whole book/chapter to spot global drift and gaps, then **zoom DOWN** to repair only the broken verses with chapter-wide constraints, then **zoom UP** again to make sure nothing got worse.

---

## How the Loop Works

```mermaid
flowchart LR
    S["Lane 1 Open Spine (seed_scripture + lexicon)"] --> U["1. UP: Macro Book Audit (FastIso v2.1 + FastNat v1.0)"]
    D["Draft Bible JSONL"] --> U
    U --> L["Chapter Passage Locks & Remask Targets"]
    U --> E["Epistemic Gap Detector (unseen concepts)"]
    R["Lane 2 Atomic Reference Glossary (research_glossary.tsv)"] --> E
    E --> P["2. DOWN: Targeted Prompt (locks + safe span mask + Lane 2 hints)"]
    L --> P
    P --> G["QLoRA Candidate Generation (llama-server)"]
    G --> M["3. UP: Monotonic Gate (FastIso + FastNat + Char-4gram Non-Cloning)"]
    M -->|"Accept if strictly better"| D
```

---

## The 4 Signals & Two-Lane Licensing Guardrail

| Signal | Engine / Source | What It Catches |
|---|---|---|
| **Passage Consistency** | `FastIso v2.1` (`scanPassageDrift`, `localizeSpans`) | 3-verse window drift (`Win3 Iso`), `termSplits` across a book, context bleed, and `safeMaskedTemplate` spans |
| **Monolingual Naturalness** | `FastNat v1.0` (`scorePassage`, `localizeSpans`) | Unnatural phrasing, repeat loops (`repeat_loop`), foreign script bleed (`script_alien`), and typos with suggested fixes |
| **Epistemic Gaps** | `EpistemicGapAuditor` + Lane 2 bridge | Source concepts appearing $\le 1$ time in Lane 1. Bridges to Lane 2 atomic facts if present, or emits `[___:term]` for DMM review |
| **Non-Cloning Gate** | `Char4GramNonCloningGuard` | Ensures zero copied prose against `reference_only/cloning_guard_sentences.txt` (`Char-4gram Jaccard <= 0.35`) |

> **Two-Lane Design:** `FastIso`, `FastNat`, and support statistics fit **strictly on Lane 1** (`data/languages/<iso>/seed_scripture.jsonl` + `lexicon.tsv`). Non-redistributable / copyrighted dictionaries in `reference_only/` (**Lane 2**) are consulted **only as atomic lexical facts** (`research_glossary.tsv`) for ungrounded concepts and as a negative non-cloning filter — never verse-to-verse copying.

---

## Quick Commands

### 1. Fast CPU Audit (Zero GPU Contention)
Run this anytime on a drafted language (even while `kde` or `bjn` are running on GPU):

```bash
# Audit all AI-drafted books for Makhuwa-Meetto (mgh)
python3 scripts/rosetta_shunt_controller.py --iso mgh --mode audit-shunt

# Audit specific books only
python3 scripts/rosetta_shunt_controller.py --iso mgh --mode audit-shunt --books EXO,RUT
```

**Outputs in `runs/<iso>_pilot/`:**
- `shunt_report.md` — human-readable summary: worst books by `FastIso Win3`, chapter `passage_locks`, top prioritized `remask_targets`, and top ungrounded `epistemic_gaps` for DMM review.
- `shunt_plan.json` — machine-readable plan consumed by `--mode shunt-repair`, Aquilla QA overlays, or `rosetta_hub_client`.

### 2. Closed-Loop GPU Shunt Repair
Runs iterative **UP → DOWN → Monotonic UP** rounds over `llama-server`:

```bash
python3 scripts/rosetta_shunt_controller.py \
  --iso mgh \
  --mode shunt-repair \
  --rounds 2 \
  --max-per-round 400 \
  --gpu 1
```

Writes `runs/<iso>_pilot/whole_bible_shunted.jsonl` and `runs/<iso>_pilot/shunt_repair_summary.json` (pass `--sync-hub` to log a summary trace to `https://ai.frontierrnd.com`).

### 3. Optional 24/7 Daemon Integration
Pass `--enable-shunt-audit` to `rosetta_factory_daemon.py` to automatically run `--mode audit-shunt` after drafting finishes for any language.
