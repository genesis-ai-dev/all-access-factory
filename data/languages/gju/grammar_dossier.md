# Linguistic Dossier: Gujari / Gojri (`gju`)

## 1. Identity & AAG Metadata
- **ISO 639-3:** `gju` | **Glottocode:** `guja1253` | **Autonyms:** Gojri, Gujari, گوجری, गोजरी
- **Family:** Indo-Aryan (Central Group — closest linguistic relative is **Mewati Rajasthani**, per Grierson LSI Vol. IX Pt. IV)
- **Primary Countries / Region:** India (Jammu & Kashmir, Himachal Pradesh, Uttarakhand, Rajasthan) and Pakistan (Azad Jammu & Kashmir, Hazara, Swat, Chitral), plus Afghanistan
- **Estimated Speakers:** 1,282,000+ (ETEN AAG Target: Full Bible, Tier 2 Portions-Only Gap)
- **OPSEC Tier:** `OPEN`
- **Closest Sister / Trade Pivots:** `hin-hin2017`, `eng-engULB` (plus Urdu/Punjabi/Mewati Rajasthani structural parallels)

## 2. Two Major Dialect Clusters (Observed Contrast)
1. **Eastern Gojri** *(J&K, Himachal Pradesh, Uttarakhand/Rajaji)*:
   - Observed in Wikimedia Commons OpenSpeaks (Taukeer Alam, Gaindikhata/Rajaji) & Grierson (1916) Kashmir specimen.
   - Pronouns/dative: `mīnā` / `minā` (to me), `abā` (father), `jākat` / `gadrō` (boy/child), `jagtan nu` (to elders), `hū̃ / maī̃` (I), `baṭlō` (together).
   - Characteristic Kashmir past-participle suffix `-vī` (`baithō-vī hai`, `liō-vī hai`, `āyō-vī hai`).
2. **Western Gojri** *(Azad J&K, East Hazara, Swat, Yusufzai)*:
   - Observed in MIT `jhanzebkam/Gojri-Audio-Dataset` (AJK/Pakistan) & Grierson (1916) Hazara/Yusufzai specimens.
   - Pronouns/dative: `mana` (to me), `bājī` (father), `pūt` / `nikkā` (son/younger), `mhārō` (our), `maisa / maisaa` (buffaloes), `ham taan ... chalanga` (future `-ga` suffix), `mazoori` (wage labor), `damo` (rest).
3. **Quarantined False-Friend Dialect:**
   - **Khandeshi / Ahirani (`khn`)** in Maharashtra (sometimes called "Dhed Gujari" in colonial surveys and tagged `gujari` on Hugging Face `rupeez/khandeshi-gujari-*`) is Marathi-Gujarati contact speech — **quarantined** out of `gju`.

## 3. Dual Script & Spoken Register / Loanwords
- **Dual Scripts:** Perso-Arabic **Nastaliq** (dominant in Pakistan/AJK & J&K) and **Devanagari** (used in parts of India/Himachal/Uttarakhand). Transliteration and cross-script normalization must bridge both.
- **Natural Loanwords & QA Guardrails:**
  - Live spoken Eastern Gojri naturally borrows English administrative/modern nouns directly into Gojri syntax, e.g., *"ki ham kikkan apni maisan no le ke **migration** kara tha"* (OpenSpeaks), alongside *research*, *NGO*, *National Park*, *mainstream*, *G.O.*
  - Persian/Urdu vocabulary (*mulk*, *khushī*, *khizamt*, *gunāh*, *armān*, *sardār*, *zawāb*) is deeply nativized across both Eastern and Western Gojri.
  - **7-Layer QA note:** Do **not** flag nativized Urdu/Persian or modern English technical loanwords as `FOREIGN_LEAK` during `autonomous_qa_engine.py` evaluation.

## 4. Creative Harvest Corpus & License Gate
- **Verified Open Sources Ingested (55 parallel pairs, 32 Scripture verses):**
  - `grierson_lsi_1916_pd`: Public Domain Grierson LSI Vol. IX Pt. IV (1916) — Hazara Luke 15:11–32 (22v), Kashmir Luke 15:11–20 (10v), Yusufzai *Boy Who Cried Leopard* (5 pairs), numerals & grammar.
  - `commons_openspeaks_cc_by_sa`: Wikimedia Commons OpenSpeaks Gojri videos by Taukeer Alam (`CC BY-SA 4.0`) — 12 transcribed & English-aligned oral pairs.
  - `hf_jhanzebkam_mit`: `jhanzebkam/Gojri-Audio-Dataset` (`MIT`) — 6 transcribed Western Gojri spoken sentences.
- **Indexed / Queued Multimodal Sources:**
  - `obs4all_playlist`: Door43 `OBS-OBS4All/gju_obs` 50 Open Bible Stories YouTube playlist (`CC BY-SA 4.0`, 50 videos indexed; audio download blocked by YouTube bot gate on headless CLI).
  - `grn_oral_programs`: Global Recordings Network (`gju`) oral Scripture stories (*Words of Life*, *Good News*, *Massihi Yeshu*).
- **Quarantined Sources (Not Ingested):**
  - `junaidaslam/gojri-devanagari-nastaliq-lexicon` (`quarantined_license`: derived from copyrighted Rafique Anjum dictionary ISBN 978-81-19225-29-3).
  - `junaidaslam/gojri-english-dictionary` (`quarantined_license`: `CC BY-NC 4.0` non-commercial).
  - `rupeez/khandeshi-gujari-*` (`quarantined_dialect`: Khandeshi, not Gojri `gju`).

## 5. Transformative Orthography & Lexical Coverage Summary
- **Synthesis Mode (Guardrail #3 Compliant):** Extracted atomic concept↔orthography facts only into local `.gitignore`'d `reference_only/research_glossary.tsv`; source books and prose remain strictly outside open training corpora and public bundles.
- **Reference Lexical Coverage:** **37,205** deduplicated entries across **18,506** atomic English concepts (Roman: `36,971`, Devanagari: `1,159`, Nastaliq: `37,204`).
- **Quantitative Inflectional Signatures:** Most frequent stem/inflection endings observed across atomic headwords: `-hnu` (1127), `-anu` (1096), `-aar` (945), `-arh` (572), `-knu` (565), `-rho` (542) (verifying Gojri `-nu/-no` infinitives and `-o/-i/-a` gender-number endings across scripts).
- **Anti-Cloning Guard Active:** **2,650** dictionary example phrases & idioms indexed into `reference_only/cloning_guard_sentences.txt` for runtime `Char-4gram Jaccard <= 0.35` checks during drafting.

## 6. Grierson (1916) Comparative Grammar & Dialect Paradigms
- **Case Postpositions (Hazara vs. Swat vs. Kashmir):**
  - Agentive: `-nē` (Hazara/Kashmir) vs. unmarked or `-ī` (Swat)
  - Genitive: `-kō / -kā / -kī` across all three dialects
  - Dative / Accusative: `-nā / -nai` (Hazara, Kashmir) vs. `-tah` (Swat/Yusufzai)
  - Ablative: `-taī̃ / -thū̃` (Hazara, Kashmir) vs. `-tah / -tō` (Swat)
  - Locative: `-bichch / -mā̃` (Hazara) vs. `-mā` (Swat, Kashmir)
- **Pronouns (1SG / 2SG / 3SG):** `hū̃ / tū̃ / ōh-wū`; oblique `mērā / tērā / us`; dative `mana` (Hazara/Swat) vs. `mīnā` (Kashmir).
- **Verbal Inflections:**
  - Past copula: `thō (m.sg), thī (f.sg), thā (m.pl), thī̃ (f.pl)`
  - Future: `-gō / -gā / -gī` (`jāū̃gō`, `mārā̃gā`), with first-person plural hortative `-ā̃` (`karā̃`, `khā-lāī̃`)
  - Conjunctive participle: stem + `-kē` (`uṭh-kē`, `dauṛ-kē`, `chā-kē`); Kashmir perfective suffix `-vī` (`āyō-vī hai`).

<!-- community_contrib:ctb_mxfgwbmh_bb277b6641f0 -->
### Community Frontier Contribution (`orchestrate_chapter_brief` · `anthropic/claude-opus-5.5` via `donor-0639`)
- **Summary:** Execution brief for Gujari Mark 1:1-15: a dialect/script lock, 24 key terms with alternatives flagged for community decision, morphosyntax constraints drawn from Grierson 1916 (PD) paradigms, verse-by-verse notes, and a data-integrity flag on license-status contradictions in the gju pack.
- **base_dialect_lock:** Draft each run in ONE dialect. Recommended default: Western/Hazara–AJK Gojri (largest open specimen set: Grierson Hazara Luke 15 + MIT AJK audio). Do not mix: dative mana (W) vs mīnā (E/Kashmir); 'father' bājī/bāpp (W) vs abā (E); locative -bichch/-mā̃ (Hazara) vs -mā (Kashmir/Swat). Produce an Eastern variant only as a separate pass.
- **register:** Plain spoken Gojri as in the Grierson specimens; nativized Urdu/Persian religious vocabulary is expected and must not be flagged as FOREIGN_LEAK. Avoid importing Sanskritized Hindi (e.g., parmeshwar, sumachār, kshamā, man phirāv) from the hin-hin2017 pivot — use the pivot for meaning only.
- **script_lock:** Draft in the seed pack's Roman transliteration (ā ē ī ō ū, nasal ̃, retroflex ṭ ḍ ṇ ṛ ḷ). Nastaliq/Devanagari rendering is a downstream transliteration step, not part of this pass.
- **source_priority:** Meaning from BSB (CC0) first, eng-engULB second, hin-hin2017 for structural cues only. Do NOT copy phrasing from any non-open Urdu/Hindi Bible.
