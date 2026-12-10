"""
Dynamic Antigravity Cloud Workflow for Anglish Bible Drafting & Monotonic Purity Repair.

Runs strictly on Antigravity's cloud models (zero local Linux GPUs, zero hub upload).
Reads `runs/anglish_pilot/chapter_tasks.json` (or `args["tasks_path"]`), drafts all
chapters in parallel, audits every verse with the deterministic 5-gate `AnglishQAEngine`,
and runs up to 2 rounds of closed-loop monotonic repair on any flagged verses.
"""
import json
import sys
from pathlib import Path

ROOT = Path("/Users/ryderwishart/frontierrnd/all-access-factory")
sys.path.insert(0, str(ROOT / "scripts"))

from anglish_qa_engine import AnglishQAEngine  # noqa: E402

TASKS_PATH = Path(args.get("tasks_path") or (ROOT / "runs" / "anglish_pilot" / "chapter_tasks.json"))
OUT_JSONL = Path(args.get("out_jsonl") or (ROOT / "runs" / "anglish_pilot" / "mrk_1pe_drafted.jsonl"))
OUT_REPORT = Path(args.get("out_report") or (ROOT / "runs" / "anglish_pilot" / "mrk_1pe_qa_report.json"))
CAUGHT_QUEUE_PATH = Path(args.get("caught_queue") or (ROOT / "runs" / "anglish_pilot" / "caught_loanwords_queue.json"))
CKPT_DIR = Path(args.get("ckpt_dir") or (ROOT / "runs" / "anglish_pilot" / "chapters_ckpt"))
CHUNK_SIZE = int(args.get("chunk_size") or 16)
INSPECTION_PATH = ROOT / "data" / "languages" / "anglish" / "raw" / "aquilla_inspection.json"

SYSTEM_RULES = """You are drafting the **Anglish Bible** for Aquilla (Project Rosetta cloud pipeline).

STRICT RULES (FROM AQUILLA TRANSLATION BRIEF & LIVING MEMORY):
1. **The Greek Governs:** Translate verse-by-verse from the SBL Greek New Testament (use the BSB English gloss only to confirm meaning, never to copy Latinate/Romance vocabulary). Keep SBL variant/bracket markers if present. Do NOT harmonize with other Gospels or add details.
2. **Germanic-Only Word-Hoard (Modern Anglish):** Use ONLY native Old English / Old Norse roots and transparent Old English-style compounds (Heliand spirit). ZERO Latin, Greek, or French loanwords when a native word or compound exists!
   - Remember `@anglishsayings` craft principles: think from Germanic root-fields rather than clunky 1:1 word-swapping; avoid semantic-displacement confusion; prefer warm, rhythmic, concrete Anglo-Saxon ("heart, hearth, and home") over abstract Latinate phrasing.
   - Watch out for sneaky everyday Latin/French verbs & nouns that often slip in: NEVER use `voice` (use `steven` / `cry`), `face` (use `anlet` / `looks`), `place` (use `stead` / `stow` / `spot`), `carry/carried` (use `bear/bore`), `concerning` (use `about` / `over`), `according` (use `after` / `as`), `praise` (use `herry` / `loave`), `pass` (use `fare` / `go by`), `pray` (use `bid` / `beseech`), `pure` (use `clean` / `sheer`), `receive` (use `take` / `get`), `enter` (use `go into` / `step into`), `depart` (use `wend away` / `leave`), `reply` (use `answer`), `remain/continue` (use `abide` / `stay`), `destroy` (use `fordo` / `lay waste`), `perish` (use `forfare` / `die`), `appear` (use `show`), `remember` (use `bethink`), `promise` (use `oath` / `plight`), `declare` (use `tell` / `bode`), `suffer/suffering` (use `thole` / `woe` / `hardship`), `glory/glorious` (use `reknown` / `bright`), `grace` (use `hield` / `goodwill`), `mercy` (use `ruth` / `mildheartness`), `faith` (use `troth` / `belief`), `peace` (use `frith`), `joy` (use `glee` / `gladness`), `power/authority` (use `might` / `wield` / `sway`), `people/nation` (use `folk` / `folkdom`), `city` (use `burg` / `borough`), `disciple` (use `thane`), `angel` (use `errandgast` for heavenly, `messenger` for human), `gospel` (use `goodspell`), `save/salvation` (use `leese` / `leesing`), `repent` (use `berue`), `baptize` (use `dip`), `cross/crucify` (use `rood` / `onrood`), `tomb` (use `barrow`), `temple` (use `hallow-hall`), `priest` (use `ealdorman` / `altarwarden`), `spirit` (use `ghost`, except `unclean spirit`), `inherit/inheritance` (use `heir` / `heirship`), `imperishable` (use `unwithering`), `precious` (use `dear` / `costly_NO -> dear-bought`), `obedient/obedience` (use `heedful` / `heedfulness`), `conduct` (use `walk` / `bearing`), `desire` (use `yearning` / `lust`), `ignorance` (use `unknowing`).
3. **Voice, Pronouns & Punctuation:**
   - Elevated, warm, skaldic/chronicler rhythm; short, strong Germanic clauses; Mark's "straightway" pace.
   - Present-day English spelling (NO þ/ð runes or cw-respelling).
   - Singular 2nd person: `thou / thee / thy / thine`. Plural 2nd person: `ye` (subject) / `you` (object).
   - `hath / shalt / cometh` sparingly and chiefly in direct speech; plain narration.
   - **Colon (`:`) introduces direct speech WITHOUT quotation marks** (e.g., `And Jesus said to them: Follow me, and I will make you fishers of men.`).
4. **Proper Names:** Keep usual English forms (`Jesus`, `Mary`, `Peter`, `Paul`, `Silvanus`, `Jerusalem`, `Galilee`, `Israel`, `Satan`, `Pharisees`, `Sadducees`, `Sabbath`, `Hosanna`, `Amen`, `Rabbi`). For Christ (`Χριστός`), use `Christ` or `the anointed one` consistently within a verse (never mix `Christ` and `Heliand` in one verse).
"""

VERSE_SCHEMA = {
    "type": "object",
    "properties": {
        "verses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cellId": {"type": "string"},
                    "vref": {"type": "string"},
                    "target": {"type": "string"},
                },
                "required": ["cellId", "vref", "target"],
            },
        }
    },
    "required": ["verses"],
}


def format_anchors(anchors):
    if not anchors:
        return "(none)"
    lines = []
    for a in anchors[:6]:
        tag = "VALIDATED" if a.get("validated") else "DRAFT"
        lines.append(f"- [{tag}] {a['vref']}: {a['target']}")
    return "\n".join(lines)


def format_chapter_terms(terms):
    if not terms:
        return "(no active termbase hits in this chapter)"
    lines = []
    for t in terms:
        pref = ", ".join(t.get("preferred") or [])
        adm = ", ".join(t.get("admitted") or [])
        forb = ", ".join(t.get("forbidden") or [])
        lines.append(f"- `{t['sourceTerm']}` -> PREFERRED: [{pref}] | admitted: [{adm}] | FORBIDDEN: [{forb}]")
    return "\n".join(lines)


phase("1. Load Chapter Tasks")
tasks_data = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
chapters = tasks_data["chapters"]
log(f"Loaded {len(chapters)} chapters totaling {sum(c['verse_count'] for c in chapters)} undrafted verses.")


async def draft_one_chapter(ch):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_file = CKPT_DIR / f"{ch['book']}_{ch['chapter']}.json"
    expected_cids = {v["cellId"] for v in ch["verses"]}
    if ckpt_file.exists():
        try:
            cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
            c_map = {v["cellId"]: (v.get("target") or "").strip() for v in cached.get("verses", []) if v.get("cellId")}
            if expected_cids.issubset(c_map.keys()) and all(c_map[cid] for cid in expected_cids):
                log(f"Loaded checkpoint for {ch['book']} {ch['chapter']} ({len(expected_cids)}v)")
                return {"chapter_key": f"{ch['book']}_{ch['chapter']}", "chapter": ch, "verses": cached["verses"]}
        except Exception:
            pass

    verses_payload = [
        {
            "cellId": v["cellId"],
            "vref": v["vref"],
            "greek": v["greek"],
            "bsb_meaning_check": v.get("bsb_en", ""),
            "terms_in_verse": [
                {
                    "greek": mt["sourceTerm"],
                    "preferred": mt["preferred"],
                    "admitted": mt["admitted"],
                    "forbidden": mt["forbidden"],
                }
                for mt in v.get("matched_terms", [])
            ],
        }
        for v in ch["verses"]
    ]
    prompt = f"""Draft {ch['book']} Chapter {ch['chapter']} ({len(verses_payload)} verses) into Modern Anglish.

{SYSTEM_RULES}

VALIDATED / EXISTING ANCHOR VERSES FROM THIS FILE (MATCH THIS EXACT VOICE):
{format_anchors(ch.get('anchors', []))}

ACTIVE AQUILLA TERMBASE LOCKS FOR THIS CHAPTER:
{format_chapter_terms(ch.get('chapter_terms', []))}

INPUT VERSES TO DRAFT (return EVERY cellId and vref in exact order with your Anglish `target` only):
{json.dumps(verses_payload, ensure_ascii=False, indent=2)}
"""
    res = await agent(
        prompt,
        schema=VERSE_SCHEMA,
        role=f"Draft {ch['book']} {ch['chapter']}",
        model="flash",
    )
    ckpt_file.write_text(json.dumps({"verses": res["verses"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"chapter_key": f"{ch['book']}_{ch['chapter']}", "chapter": ch, "verses": res["verses"]}


phase("2. Parallel Cloud Drafting")
draft_results = []
for start in range(0, len(chapters), CHUNK_SIZE):
    batch = chapters[start:start + CHUNK_SIZE]
    log(f"Drafting chunk {start // CHUNK_SIZE + 1}/{(len(chapters) + CHUNK_SIZE - 1) // CHUNK_SIZE} ({len(batch)} chapters)...")
    draft_results.extend(await parallel(batch, draft_one_chapter))

# Map drafted target by cellId
drafted_by_cid = {}
ordered_records = []
for dr in draft_results:
    ch = dr["chapter"]
    ans_map = {v["cellId"]: v["target"].strip() for v in dr["verses"] if v.get("cellId") and v.get("target")}
    for v in ch["verses"]:
        tgt = ans_map.get(v["cellId"], "")
        rec = {
            "fileId": ch["fileId"],
            "fileName": ch["fileName"],
            "book": ch["book"],
            "chapter": ch["chapter"],
            "cellId": v["cellId"],
            "canonicalRef": v["vref"],
            "source": v["greek"],
            "bsb_en": v.get("bsb_en", ""),
            "target": tgt,
        }
        drafted_by_cid[v["cellId"]] = rec
        ordered_records.append(rec)

log(f"Initial parallel draft complete: {len(ordered_records)} verses drafted.")

# Load latest terms (from inspection or Aquilla live cache if needed; QAEngine defaults to inspection, let's pass live terms if cached)
qa_engine = AnglishQAEngine()
# Also reload any updated terms from sync_anglish_forbidden_terms if inspection is stale -> refresh via MCP!
try:
    import aquilla_mcp_push as amp
    tok = amp.load_aquilla_token(require_org=True)
    mcp = amp.AquillaMCPClient(tok)
    live_terms = []
    tcur = None
    while True:
        targs = {"projectId": "3c4a6438-b27e-44a4-b2dc-07299554950c", "limit": 200}
        if tcur:
            targs["cursor"] = tcur
        tp = mcp.call_tool("list_terms", targs)
        batch = tp.get("terms") or tp.get("data") or tp.get("items") or []
        live_terms.extend(batch)
        tcur = tp.get("nextCursor")
        if not tcur or not batch:
            break
    if live_terms:
        qa_engine = AnglishQAEngine(terms=live_terms)
        log(f"Loaded {len(qa_engine.compiled_terms)} live active Aquilla termbase concepts for QA.")
except Exception as exc:
    log(f"Using cached terms for QA ({exc})")


def run_qa_all():
    report = qa_engine.audit_batch(ordered_records)
    qa_by_vref = {r["vref"]: r for r in report["results"]}
    return report, qa_by_vref


for round_idx in (1, 2):
    phase(f"3.{round_idx} Deterministic QA & Monotonic Cloud Repair (Round {round_idx})")
    report, qa_by_vref = run_qa_all()
    log(
        f"Before Round {round_idx}: total={report['total_verses']} | GREEN={report['status_counts'].get('GREEN', 0)} "
        f"| AMBER={report['status_counts'].get('AMBER', 0)} | RED={report['status_counts'].get('RED', 0)} "
        f"| purity_pass={report['purity_pass_rate_pct']}% | errors={report['error_code_counts']}"
    )

    if round_idx == 1:
        # Log every distinct LOANWORD_LEAK caught in initial drafts for forbidden-termbase promotion
        existing_q = {}
        if CAUGHT_QUEUE_PATH.exists():
            try:
                existing_q = json.loads(CAUGHT_QUEUE_PATH.read_text(encoding="utf-8"))
            except Exception:
                existing_q = {}
        by_word = dict(existing_q.get("caught_loanwords") or {})
        rec_by_vref = {r["canonicalRef"]: r for r in ordered_records}
        for qres in report["results"]:
            vr = qres["vref"]
            rec = rec_by_vref.get(vr, {})
            for lw in qres.get("loanwords") or []:
                w = (lw.get("word") or "").strip().lower()
                if not w:
                    continue
                entry = by_word.setdefault(w, {
                    "word": w,
                    "origin": lw.get("origin"),
                    "suggestions": lw.get("suggestions") or [],
                    "count": 0,
                    "sample_occurrences": [],
                })
                entry["count"] += 1
                if len(entry["sample_occurrences"]) < 5:
                    entry["sample_occurrences"].append({
                        "vref": vr,
                        "greek": (rec.get("source") or "")[:140],
                    })
        CAUGHT_QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CAUGHT_QUEUE_PATH.write_text(
            json.dumps({"caught_loanwords": dict(sorted(by_word.items(), key=lambda kv: -kv[1]["count"]))}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        log(f"Logged {len(by_word)} caught loanwords to {CAUGHT_QUEUE_PATH} for Aquilla forbidden-term promotion.")

    # Group flagged verses (error_count > 0 or quote warning) by chapter
    chapters_to_fix = []
    for ch in chapters:
        bad = []
        for v in ch["verses"]:
            rec = drafted_by_cid[v["cellId"]]
            qres = qa_by_vref.get(rec["canonicalRef"])
            if qres and (qres.get("error_count", len(qres.get("errors", []))) > 0 or any(w["code"] == "QUOTE_STYLE_WARN" for w in qres.get("warnings", []))):
                bad.append((rec, qres))
        if bad:
            chapters_to_fix.append((ch, bad))

    if not chapters_to_fix:
        log(f"Zero errors/quote warnings remaining before Round {round_idx} — stopping early!")
        break

    async def repair_chapter(item):
        ch, bad_list = item
        fix_items = []
        for rec, qres in bad_list:
            fix_items.append({
                "cellId": rec["cellId"],
                "vref": rec["canonicalRef"],
                "greek": rec["source"],
                "current_target": rec["target"],
                "errors": qres["errors"],
                "warnings": [w for w in qres["warnings"] if w["code"] == "QUOTE_STYLE_WARN"],
            })
        prompt = f"""Repair ONLY the flagged Anglish verses in {ch['book']} Chapter {ch['chapter']}.

{SYSTEM_RULES}

For each verse below:
- Replace EVERY flagged `LOANWORD_LEAK` and `FORBIDDEN_TERM` using the suggested Germanic/Anglish words (or another strictly native Old English/Old Norse word/compound) while keeping the sentence natural and faithful to the Greek.
- If `QUOTE_STYLE_WARN` is present, replace quotation marks with Aquilla's colon-introduced speech style (`said: ...`).
- Preserve all already-clean wording and SBL brackets.

FLAGGED VERSES TO REPAIR:
{json.dumps(fix_items, ensure_ascii=False, indent=2)}
"""
        res = await agent(
            prompt,
            schema=VERSE_SCHEMA,
            role=f"Repair R{round_idx} {ch['book']} {ch['chapter']}",
            model="inherit",
        )
        return res["verses"]

    repaired_batches = []
    for start in range(0, len(chapters_to_fix), CHUNK_SIZE):
        chunk_fix = chapters_to_fix[start:start + CHUNK_SIZE]
        repaired_batches.extend(await parallel(chunk_fix, repair_chapter))
    accepted = 0
    rejected = 0
    touched_chapters = set()
    for batch in repaired_batches:
        for item in batch:
            cid = item.get("cellId")
            new_tgt = (item.get("target") or "").strip()
            if not cid or cid not in drafted_by_cid or not new_tgt:
                continue
            rec = drafted_by_cid[cid]
            old_q = qa_engine.audit_verse(rec["canonicalRef"], rec["source"], rec["target"])
            new_q = qa_engine.audit_verse(rec["canonicalRef"], rec["source"], new_tgt)
            # Monotonic acceptance: strictly fewer errors, or equal errors with fewer quote warnings
            old_qw = sum(1 for w in old_q["warnings"] if w["code"] == "QUOTE_STYLE_WARN")
            new_qw = sum(1 for w in new_q["warnings"] if w["code"] == "QUOTE_STYLE_WARN")
            old_err = old_q.get("error_count", len(old_q.get("errors", [])))
            new_err = new_q.get("error_count", len(new_q.get("errors", [])))
            if (new_err < old_err) or (
                new_err == old_err and new_qw < old_qw
            ):
                rec["target"] = new_tgt
                accepted += 1
                touched_chapters.add((rec["book"], rec["chapter"]))
            else:
                rejected += 1
    # Refresh chapter checkpoints for repaired chapters
    for ch in chapters:
        if (ch["book"], ch["chapter"]) in touched_chapters:
            ckpt_file = CKPT_DIR / f"{ch['book']}_{ch['chapter']}.json"
            ckpt_verses = [
                {"cellId": v["cellId"], "vref": v["vref"], "target": drafted_by_cid[v["cellId"]]["target"]}
                for v in ch["verses"]
            ]
            ckpt_file.write_text(json.dumps({"verses": ckpt_verses}, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Round {round_idx} monotonic repair: accepted={accepted}, rejected_non_improving={rejected}")

phase("4. Save Final Drafts & QA Report")
final_report, _ = run_qa_all()
OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
OUT_JSONL.write_text(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_records) + "\n",
    encoding="utf-8",
)
OUT_REPORT.write_text(json.dumps(final_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

summary = {
    "verses_drafted": len(ordered_records),
    "status_counts": final_report["status_counts"],
    "purity_pass_rate_pct": final_report["purity_pass_rate_pct"],
    "strict_green_rate_pct": final_report["strict_green_rate_pct"],
    "error_code_counts": final_report["error_code_counts"],
    "warning_code_counts": final_report["warning_code_counts"],
    "top_remaining_loanwords": final_report["top_loanword_leaks"][:15],
    "out_jsonl": str(OUT_JSONL),
    "out_report": str(OUT_REPORT),
}
log("FINAL SUMMARY: " + json.dumps(summary))
print(json.dumps(summary, indent=2))
