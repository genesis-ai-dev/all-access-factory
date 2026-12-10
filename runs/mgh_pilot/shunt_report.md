# Project Rosetta — Macro Shunting Audit Report (`mgh`)

- **Generated:** 2026-12-07T03:57:05.912478+00:00
- **Draft Source:** `/Users/ryderwishart/frontierrnd/all-access-factory/runs/mgh_pilot/whole_bible_v2_bt.jsonl`
- **Lane 1 Spine:** 9,520 human verses | **Lane 2 Atomic Glossary:** 0 entries
- **FastIso / FastNat Engines:** `FastIso 2.1.0` + `FastNat 1.0.0`

## 1. Whole-Draft Macro Summary

| Metric | Value | What It Means |
|---|---:|---|
| Books audited (with AI drafts) | 37 | Books containing AI-drafted verses |
| AI verses audited | 21,432 | Non-human spine verses checked |
| Mean `FastIso Win3` | -3.611 | 3-verse passage-level isomorphism (higher = better) |
| Mean `TermCons` | 0.179 | Cross-verse lexical consistency rate |
| Mean `FastNat` | -0.967 | Monolingual naturalness z-score (higher = better) |
| Verses queued for shunted repair | 6,098 (28.4%) | Flagged by `FastIso`, `FastNat`, term splits, or cloning guard |
| Verses with epistemic gaps | 11,154 | Contain >=1 source concept rare/unseen in Lane 1 |
| Non-cloning violations | 0 | Drafts exceeding `Char-4gram Jaccard` threshold vs. reference prose |

**Discovered SFL Clause Skip-Frames (from Lane 1):** `mwaana ___ mwaana`, `mena ___ mena`, `o ___ o`, `ni ___ ni`, `yoyo ___ uyo`, `yayo ___ ayo`, `a ___ a`, `cho ___ cho`, `a ___ mwaana`, `thoko ___ aya`

## 2. Worst Books by Passage Shunt Score (`FastIso Win3`)

| Book | AI Verses | Win3 Iso | TermCons | FastNat | Term Splits | Remask Targets | Epistemic Gaps | Top Chapter Locks |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `OBA` | 21 | -4.94 | 0.333 | -0.54 | 8 | 10 | 13 | `yahweh->nluku`, `mountain->umwaakoni`, `down->ni` |
| `EST` | 167 | -4.91 | 0.203 | -1.29 | 8 | 94 | 108 | `jews->ayahudi`, `against->ni`, `before->wa` |
| `NEH` | 398 | -4.74 | 0.173 | -1.30 | 8 | 230 | 180 | `before->wa`, `holy->ya` |
| `NAM` | 46 | -4.66 | 0.255 | -1.66 | 8 | 18 | 38 | `young->mmirawo`, `against->ni`, `everyone->onkhaye` |
| `RUT` | 85 | -4.59 | 0.144 | -0.76 | 8 | 37 | 37 | `judah->yutta`, `name->na` |
| `EZR` | 280 | -4.58 | 0.240 | -2.57 | 8 | 152 | 136 | `temple->inupa`, `work->ntheko`, `hands->miono`, `asked->nkaakoha` |
| `SNG` | 116 | -4.51 | 0.225 | -4.10 | 8 | 43 | 103 | `away->ni`, `tree->mwiri`, `hair->ikharari`, `sound->nlhove` |
| `JOS` | 658 | -4.41 | 0.114 | -2.15 | 8 | 335 | 257 | `commanded->wiira`, `waters->maasi`, `word->nlhove`, `evening->uchechilho` |
| `HAB` | 56 | -3.90 | 0.315 | -0.76 | 8 | 17 | 41 | `wrath->urushiya`, `make->wiira` |
| `LAM` | 154 | -3.88 | 0.250 | -0.47 | 8 | 29 | 82 | `yahweh->nluku`, `lord->athithi`, `enemy->mmalhaponi`, `heart->nrima` |
| `JOL` | 52 | -3.79 | 0.297 | -0.52 | 8 | 15 | 31 | `because->nlhatu`, `offering->isadaka` |
| `JDG` | 618 | -3.77 | 0.117 | -0.99 | 8 | 274 | 258 | `should->wiira`, `turned->nkaarukunuwa`, `brother->nhima`, `naphtali->uzabuloni` |
| `DAN` | 353 | -3.77 | 0.166 | -0.70 | 8 | 124 | 206 | `came->ni`, `mind->irusho`, `city->iwani`, `flood->mwiilaponi` |
| `MIC` | 104 | -3.69 | 0.229 | -0.43 | 8 | 24 | 63 | `land->ilapo`, `make->wiira`, `name->nchina`, `longer->tho` |
| `ISA` | 1290 | -3.69 | 0.111 | -0.92 | 8 | 311 | 876 | `woman->nthiyana`, `before->wa`, `surely->khweeli`, `wear->ikuwo` |

## 3. Top Priority Shunt Remask Targets (Sample)

### `JER 17:2` (priority `186.51`, `iso=-17.884`, `nat=-439.448`)
- **Reasons:** FASTISO_VERSE_ANOMALY, FASTNAT_NATURALNESS_ANOMALY, FASTNAT_REPEAT_LOOP
- **Source (EN):** Even their children remember their altars and their Asherah poles that were beside the spreading trees and on the high hills.
- **Current Draft:** Ni asaana aya anopuwelha madhubahu chaya ni miri cha Ashera chawe, chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri
- **Safe Masked Span:** `Ni asaana aya anopuwelha madhubahu chaya ni miri cha Ashera chawe, chiri [___] chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri`
- **Epistemic Gaps:** `altars` (ungrounded_needs_dmm_review); `poles` (ungrounded_needs_dmm_review); `spreading` (ungrounded_needs_dmm_review)

### `EXO 30:10` (priority `141.148`, `iso=-12.969`, `nat=-333.417`)
- **Reasons:** FASTISO_VERSE_ANOMALY, FASTNAT_NATURALNESS_ANOMALY, FASTNAT_REPEAT_LOOP
- **Source (EN):** Aaron must make atonement on its horns once a year. With the blood of the sin offering he will make atonement for it once a year throughout your generations. It is completely set apart to Yahweh.”
- **Current Draft:** Naharuni ahaawoona inyaka chaya ikhalhe nkwaha mmoka kila iyaakha, ni wo iphome yo isadaka yo uwonya yuulupale awe, anowa unhiya mpwittipwitthi. Ni yoyo phi toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko to
- **Safe Masked Span:** `Naharuni ahaawoona inyaka chaya ikhalhe nkwaha mmoka kila iyaakha, ni wo iphome yo isadaka yo uwonya yuulupale awe, anowa unhiya mpwittipwitthi. Ni yoyo phi toko toko [___] toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko toko to`
- **Epistemic Gaps:** `atonement` (ungrounded_needs_dmm_review)

### `SNG 1:17` (priority `133.221`, `iso=-18.004`, `nat=-306.047`)
- **Reasons:** FASTISO_VERSE_ANOMALY, FASTNAT_NATURALNESS_ANOMALY, FASTNAT_REPEAT_LOOP
- **Source (EN):** The beams of our house are cedars; our rafters are firs.
- **Current Draft:** Ntu nnaa inupa ihu nnaa ntu nnaa ntu nnaa nnaa ntu nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa n
- **Safe Masked Span:** `Ntu nnaa inupa ihu nnaa ntu [___] ntu nnaa nnaa ntu nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa n`
- **Epistemic Gaps:** `beams` (ungrounded_needs_dmm_review); `cedars` (ungrounded_needs_dmm_review); `rafters` (ungrounded_needs_dmm_review); `firs` (ungrounded_needs_dmm_review)

### `NUM 3:22` (priority `124.302`, `iso=-17.786`, `nat=-284.076`)
- **Reasons:** FASTISO_VERSE_ANOMALY, FASTNAT_NATURALNESS_ANOMALY, FASTNAT_REPEAT_LOOP
- **Source (EN):** All the males from a month old and older were counted, totaling 7,500.
- **Current Draft:** Nlopwana cothene ciri mweeri mmoka ni cothene ciri mweeri cinari cahalhaka nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa n
- **Safe Masked Span:** `Nlopwana cothene ciri mweeri mmoka ni [___] ciri mweeri cinari cahalhaka nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa nnaa n`
- **Epistemic Gaps:** `totaling` (ungrounded_needs_dmm_review)

### `JOS 19:38` (priority `108.57`, `iso=-14.614`, `nat=-249.504`)
- **Reasons:** FASTNAT_NATURALNESS_ANOMALY, FASTNAT_REPEAT_LOOP, FASTNAT_CHAR_SPIKE
- **Source (EN):** There were also Yiron, Migdal El, Horem, Beth Anath, and Beth Shemesh. There were nineteen cities, including their villages.
- **Current Draft:** Ni mmawani mmoka a Yironi, mmoka a Migadleeli, mmoka a Horemu, mmoka a Beti Anathi ni mmoka a Beti Semeshi. Mmawani cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinao cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa
- **Safe Masked Span:** `Ni mmawani mmoka a Yironi, mmoka a Migadleeli, mmoka a Horemu, mmoka a Beti Anathi ni [___] a Beti Semeshi. Mmawani cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinao cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa cinaa`
- **Epistemic Gaps:** `nineteen` (ungrounded_needs_dmm_review)

### `PSA 137:2` (priority `107.083`, `iso=-20.075`, `nat=-237.596`)
- **Reasons:** FASTISO_VERSE_ANOMALY, FASTNAT_NATURALNESS_ANOMALY, FASTNAT_REPEAT_LOOP
- **Source (EN):** On the poplars there we hung our harps.
- **Current Draft:** Nkamwiiwelhelha ceece chikwesha chinene chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri ch,
- **Safe Masked Span:** `Nkamwiiwelhelha ceece chikwesha chinene chiri [___] chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri ch,`
- **Epistemic Gaps:** `poplars` (ungrounded_needs_dmm_review); `hung` (ungrounded_needs_dmm_review)

### `ECC 1:2` (priority `106.374`, `iso=-12.938`, `nat=-246.527`)
- **Reasons:** FASTISO_VERSE_ANOMALY, FASTNAT_NATURALNESS_ANOMALY, FASTNAT_REPEAT_LOOP
- **Source (EN):** The Teacher says this. “Like a vapor of mist, like a breeze in the wind, everything vanishes, leaving many questions.
- **Current Draft:** Owiittuchiha aneera tho, “Chani chiri chiyo? Chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri cho iphiro yo uhiya ni othepa chinene.
- **Safe Masked Span:** `Owiittuchiha aneera tho, “Chani chiri chiyo? Chiri [___] chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri chiri cho iphiro yo uhiya ni othepa chinene.`
- **Epistemic Gaps:** `vapor` (ungrounded_needs_dmm_review); `breeze` (ungrounded_needs_dmm_review); `vanishes` (ungrounded_needs_dmm_review)

### `NUM 1:23` (priority `105.938`, `iso=-17.847`, `nat=-238.075`)
- **Reasons:** FASTISO_VERSE_ANOMALY, FASTNAT_NATURALNESS_ANOMALY, FASTNAT_REPEAT_LOOP
- **Source (EN):** They counted 59,300 men from the tribe of Simeon.
- **Current Draft:** Yamalheke yahopochera attu o nikosho ni Nasimeoni ayo yaari attu elufu nayaraa naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya n
- **Safe Masked Span:** `Yamalheke yahopochera attu o nikosho ni Nasimeoni ayo yaari attu elufu nayaraa naya nihuku naya [___] nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya nihuku naya naya n`

## 4. Top Ungrounded Concepts for DMM / Lane-2 Glossary Review

`declaration` (77x), `commander` (41x), `pasturelands` (35x), `bull` (30x), `decree` (29x), `walls` (28x), `ephah` (26x), `fighting` (26x), `objects` (24x), `cedar` (23x), `fortified` (23x), `repaired` (23x), `bases` (22x), `ephod` (22x), `community` (22x), `pillars` (21x), `poles` (21x), `acacia` (19x), `spear` (19x), `listed` (18x), `carved` (17x), `portico` (17x), `gatekeepers` (17x), `decrees` (16x), `shields` (16x)
