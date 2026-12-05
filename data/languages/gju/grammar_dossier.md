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
