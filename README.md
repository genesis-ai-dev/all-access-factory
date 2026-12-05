# All-Access Goals Factory (`all-access-factory`)

Reproducible seed-dataset harvesting, zero-leakage benchmarking, and hybrid low-resource **Full-Bible (66-book / 31,102-verse)** translation factory for **10 low-resource languages whose ETEN All-Access Goal (AAG) is unmet on `progress.bible`**.

Built as the low-resource, community-ownership sibling to `ebible-benchmark-factory`, `bible-factory-100`, and `bible-brain-audio-factory` — feeding directly into **Aquilla** (collaborative text editing + QA Lens) and **LangQuest** (oral/audio translation) so local **Disciple Making Movement (DMM)** and indigenous church teams can validate, reshape, and take true ownership of "their" Bible.

## Layout

- `panels/moonshot_10.json` — Frozen 10-language portfolio spanning Tier 1 (500k+ OT gaps), Tier 2 (Portions-only gaps), and Tier 3 (Zero-Scripture MTOB frontier).
- `data/catalogs/` — Cross-joined global catalogs (Joshua Project languages + PGIC, Glottolog CLDF, BibleNLP/eBible metadata, Door43 languages, OPUS language index, scored AAG shortlist).
- `data/pivots/` — Open-licensed 41,899-line `vref.txt`-aligned Full-Bible sister & trade-language pivots (`ind-indayt`, `swh-swhulb`, `hin-hin2017`, `ceb-cebulb`, `tgl-tglulb`, `eng-engULB`).
- `data/languages/<iso3>/` — Per-language **Seed Pack** (`seed_parallel.jsonl`, `seed_monolingual.txt`, `lexicon.tsv`, `orthography_profile.json`, `audio_inventory.json`, `grammar_dossier.md`, `seed_manifest.json`, and zero-leakage `splits/{train,dev,test}.jsonl`).
- `scripts/score_aag_candidates.py` — Phase 0 global unmet-AAG scorer (supports `--progress-bible-csv` override).
- `scripts/harvest_language.py` — Phase 1 multi-source harvester (Door43, open eBible, OPUS, Wikipedia, Wiktionary, Glottolog/SIL OAI-PMH, Bible Brain audio catalog, sister-language Full-Bible pivots).
- `scripts/build_benchmark_split.py` — Builds strict zero-leakage `train`/`dev`/`test` splits + baseline `FastIso`/orthography/lexicon diagnostics.

## Quickstart

```bash
# 1. Re-score global unmet-AAG candidates (optionally with official ProgressBible CSV)
python3 scripts/score_aag_candidates.py

# 2. Harvest a complete Language Seed Pack (e.g. Pilot #1: bjn Banjar, or Tier 1 Pilot: mgh Makhuwa-Meetto)
python3 scripts/harvest_language.py --iso bjn --max-opus-pairs 25000 --max-wiki-articles 500
python3 scripts/harvest_language.py --iso mgh --max-opus-pairs 25000 --max-wiki-articles 500

# 3. Build strict zero-leakage held-out evaluation splits & seed diagnostics
python3 scripts/build_benchmark_split.py --iso bjn
python3 scripts/build_benchmark_split.py --iso mgh
```

## Licensing & Community Ownership Guardrails

1. **Zero Copyrighted Copying:** Non-redistributable eBible texts (`Redistributable=False`) are never copied into open training corpora; all outputs are checked against copyrighted texts via `Char-4gram Jaccard` non-cloning gates.
2. **Transparent AI First-Draft Framing:** Every generated Bible is labeled an *Open AI First-Draft Starter Kit (CC BY-SA 4.0)* designed for local DMM / church validation, editing, and full ownership transfer.
3. **Strict OPSEC:** Restricted/sensitive region contacts and DMM identities are never stored in this repository.
