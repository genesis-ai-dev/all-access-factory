#!/usr/bin/env python3
"""
Idempotent Aquilla Termbase Sync for Anglish Bible:
  1. Verifies every candidate `forbidden` rendering against `pure_english_etymologies.json`
     so NO native Germanic/Old English/Old Norse word can ever be forbidden.
  2. Mines exact inflected Greek surface forms across all 26 SBLGNT files in Aquilla
     (`runs/anglish_pilot/all_nt_cells.json`) so `match.forms` (<= 100) fires reliably.
  3. Stages & commits `term.update` (adding `forbidden` loanword renderings to existing
     concepts while preserving preferred/admitted renderings) and `term.create` (`status: active`
     for newly added NT concepts) via Aquilla `EmitEvents`.
  4. Verifies via `list_terms` readback.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import aquilla_mcp_push as amp

PID = "3c4a6438-b27e-44a4-b2dc-07299554950c"
ALL_NT_PATH = ROOT / "runs" / "anglish_pilot" / "all_nt_cells.json"
ETYM_PATH = ROOT / "data" / "languages" / "anglish" / "reference_only" / "pure_english_etymologies.json"

GREEK_WORD_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]+")

# Forbidden loanword additions for existing Aquilla terms (keyed by sourceTerm)
EXISTING_TERM_FORBIDDEN_MAP: dict[str, list[str]] = {
    "εὐαγγελίου": ["gospel"],
    "ἄγγελος": ["angel"],
    "σωτήρ": ["savior", "saviour"],
    "μαθητής": ["disciple"],
    "προφήτης": ["prophet"],
    "σῴζω": ["save"],
    "σωτηρία": ["salvation"],
    "μετανοέω": ["repent"],
    "βαπτίζω": ["baptize"],
    "βάπτισμα": ["baptism"],
    "πνεῦμα ἅγιον": ["Holy Spirit"],
    "διάβολος": ["devil"],
    "πειράζω": ["tempt"],
    "δύναμις": ["miracle", "power"],
    "σημεῖον": ["sign", "miracle"],
    "παραβολή": ["parable"],
    "συνέδριον": ["council", "Sanhedrin"],
    "ὄχλος": ["multitude"],  # NOTE: 'crowd' is Germanic (OE crūdan), so NOT forbidden!
    "πόλις": ["city"],
    "ἱερόν": ["temple"],
    "ἔθνος": ["nation", "Gentile"],
    "λαός": ["people"],
    "εἰρήνη": ["peace"],
    "δόξα": ["glory"],
    "χαρά": ["joy"],
    "πιστός": ["faithful"],
    "στρατιώτης": ["soldier"],
    "ἐπιτιμάω": ["rebuke"],
    "κηρύσσω": ["preach", "proclaim"],
    "ἐξομολογέω": ["confess"],
    "μύρον": ["perfume", "ointment"],
    "μυρίζω": ["anoint"],
    "ἀλείφω": ["anoint"],
    "πτωχός": ["poor"],
    "ἀπώλεια": ["waste", "destruction"],
    "δῶρον": ["present", "offering"],
    "σταυρός": ["cross"],
    "σταυρόω": ["crucify"],
    "μνημεῖον": ["tomb", "sepulcher"],
    "ἀνάστασις": ["resurrection"],
    "διαθήκη": ["covenant", "testament"],
    "βρέφος": ["infant"],
    "ἀπογράφω": ["register"],
    "ἀπογραφή": ["census"],
    "στρατιά": ["army", "host"],
}

# New high-frequency NT concepts caught in BSB / 84-verse audits
NEW_CONCEPTS: list[dict[str, Any]] = [
    {
        "sourceTerm": "πρόσωπον",
        "prefixes": ["προσωπ", "προσώπ", "πρόσωπ"],
        "exact_only": ["πρόσωπον", "προσώπου", "προσώπῳ", "πρόσωπα", "προσώπων", "προσώποις", "πρόσωπόν"],
        "preferred": ["anlet"],
        "admitted": ["looks"],
        "forbidden": ["face"],
        "notes": "Caught 'face' in MRK 1:2. Use native 'anlet' or 'looks' (not Romance 'face').",
    },
    {
        "sourceTerm": "φωνή",
        "prefixes": ["φων"],
        "preferred": ["steven"],
        "admitted": ["cry", "call"],
        "forbidden": ["voice"],
        "notes": "Caught 'voice' in MRK 1:3 & MAT 3:17. Use 'steven' (or 'cry'/'call'), never Romance 'voice'.",
    },
    {
        "sourceTerm": "αἰνέω",
        "prefixes": ["αἰν", "ᾔν", "ἐπαιν"],
        "preferred": ["herry"],
        "admitted": ["loave"],
        "forbidden": ["praise"],
        "notes": "Caught 'praising' in LUK 2:13. Use OE 'herry' or 'loave', never Romance 'praise'.",
    },
    {
        "sourceTerm": "χάρις",
        "prefixes": ["χαριτ", "χάρι"],
        "preferred": ["hield"],
        "admitted": ["goodwill", "free gift"],
        "forbidden": ["grace"],
        "notes": "High-frequency NT concept (136x in BSB). Use 'hield', 'goodwill', or 'free gift', never 'grace'.",
    },
    {
        "sourceTerm": "ἔλεος",
        "prefixes": ["ἐλε"],
        "exact_only": ["ἔλεος", "ἐλέους", "ἐλέει", "ἐλέησον", "ἐλεήσω", "ἐλεηθήσονται", "ἐλεήμονες", "ἔλεον"],
        "preferred": ["ruth"],
        "admitted": ["mildheartness"],
        "forbidden": ["mercy"],
        "notes": "Use 'ruth' or 'mildheartness', never Romance 'mercy'.",
    },
    {
        "sourceTerm": "πίστις",
        "prefixes": ["πίστ", "πιστ"],
        "exact_only": ["πίστις", "πίστεως", "πίστει", "πίστιν"],
        "preferred": ["troth"],
        "admitted": ["belief"],
        "forbidden": ["faith"],
        "notes": "Use 'troth' or 'belief', never Romance 'faith'.",
    },
    {
        "sourceTerm": "ἀπόστολος",
        "prefixes": ["ἀποστολ", "ἀπόστολ"],
        "preferred": ["sendling"],
        "admitted": ["errand-bearer"],
        "forbidden": ["apostle"],
        "notes": "Use 'sendling' or 'errand-bearer', never Greek/Latin 'apostle'.",
    },
    {
        "sourceTerm": "ἐκκλησία",
        "prefixes": ["ἐκκλησι"],
        "preferred": ["gathering"],
        "admitted": ["moot"],
        "forbidden": ["church", "assembly"],
        "notes": "Use 'gathering' or 'moot', never 'church' or French 'assembly'.",
    },
    {
        "sourceTerm": "δοῦλος",
        "prefixes": ["δουλ", "δοῦλ"],
        "preferred": ["thrall"],
        "admitted": ["bondsman"],
        "forbidden": ["servant", "slave"],
        "notes": "Matches LUK 2:29 'thy thrall'; never French 'servant' or 'slave'.",
    },
    {
        "sourceTerm": "κρίνω",
        "prefixes": ["κρίν", "κριν", "ἔκριν", "κριθ", "κέκρικ"],
        "preferred": ["deem"],
        "admitted": ["doom"],
        "forbidden": ["judge"],
        "notes": "Use native OE 'deem', never Romance 'judge'.",
    },
    {
        "sourceTerm": "κριτής",
        "prefixes": ["κριτ"],
        "exact_only": ["κριτής", "κριτοῦ", "κριτῇ", "κριτήν", "κριταί", "κριτῶν", "κριταῖς", "κριτάς"],
        "preferred": ["deemer"],
        "admitted": ["doomsman"],
        "forbidden": ["judge"],
        "notes": "Use OE 'deemer' or 'doomsman', never Romance 'judge'.",
    },
    {
        "sourceTerm": "θυσία",
        "prefixes": ["θυσι"],
        "preferred": ["bloot"],
        "admitted": ["slaughter-gift"],
        "forbidden": ["sacrifice"],
        "notes": "Use OE 'bloot' or 'slaughter-gift', never Romance 'sacrifice'.",
    },
    {
        "sourceTerm": "θυσιαστήριον",
        "prefixes": ["θυσιαστ"],
        "preferred": ["weved"],
        "admitted": ["offering-stone"],
        "forbidden": ["altar"],
        "notes": "Use OE 'weved' or 'offering-stone', never Latinate 'altar'.",
    },
    {
        "sourceTerm": "ἐντολή",
        "prefixes": ["ἐντολ"],
        "preferred": ["bidding"],
        "admitted": ["behest"],
        "forbidden": ["commandment"],
        "notes": "Use 'bidding' or 'behest', never French 'commandment'.",
    },
    {
        "sourceTerm": "αἰώνιος",
        "prefixes": ["αἰωνι", "αἰώνι"],
        "preferred": ["everlasting"],
        "admitted": ["ay"],
        "forbidden": ["eternal"],
        "notes": "Use 'everlasting' or 'ay', never Romance 'eternal'.",
    },
    {
        "sourceTerm": "ἐχθρός",
        "prefixes": ["ἐχθρ"],
        "preferred": ["foe"],
        "admitted": [],
        "forbidden": ["enemy"],
        "notes": "Use OE 'foe', never Romance 'enemy'.",
    },
    {
        "sourceTerm": "ἐξουσία",
        "prefixes": ["ἐξουσι"],
        "preferred": ["wield"],
        "admitted": ["might", "sway"],
        "forbidden": ["authority", "power"],
        "notes": "Use 'wield', 'might', or 'sway', never Romance 'authority'/'power'.",
    },
    {
        "sourceTerm": "προσεύχομαι",
        "prefixes": ["προσευχ", "προσεύξ", "προσηύξ"],
        "preferred": ["bid"],
        "admitted": ["beseech"],
        "forbidden": ["pray"],
        "notes": "Caught 'prayed' in LUK 22:44. Use 'bid' or 'beseech', never Romance 'pray'.",
    },
    {
        "sourceTerm": "ἱερεύς",
        "prefixes": ["ἱερε", "ἱερέ"],
        "preferred": ["ealdorman"],
        "admitted": ["altarwarden"],
        "forbidden": ["priest"],
        "notes": "Matches Aquilla 'chief ealdorman' for high priest; never 'priest'.",
    },
    {
        "sourceTerm": "συναγωγή",
        "prefixes": ["συναγωγ"],
        "preferred": ["meetinghouse"],
        "admitted": ["mootstead"],
        "forbidden": ["synagogue"],
        "notes": "Use 'meetinghouse' or 'mootstead', never Greek 'synagogue'.",
    },
    {
        "sourceTerm": "μαρτυρέω",
        "prefixes": ["μαρτυρ", "ἐμαρτύρ", "μεμαρτύρ"],
        "preferred": ["witness"],
        "admitted": ["bear witness"],
        "forbidden": ["testify", "testimony"],
        "notes": "Use native OE 'witness', never Romance 'testify'/'testimony'.",
    },
    {
        "sourceTerm": "τόπος",
        "prefixes": ["τοπ", "τόπ"],
        "exact_only": ["τόπος", "τόπου", "τόπῳ", "τόπον", "τόποι", "τόπων", "τόποις", "τόπους"],
        "preferred": ["stead"],
        "admitted": ["stow", "spot"],
        "forbidden": ["place"],
        "notes": "Caught 'place' in MAT 27:33 & MRK 15:22. Use 'stead', 'stow', or 'spot'.",
    },
    {
        "sourceTerm": "ταράσσω",
        "prefixes": ["ταρασσ", "ταράσσ", "ἐταράχ", "τετάρακ", "ταραχ"],
        "preferred": ["angmood"],
        "admitted": ["shaken", "stirred"],
        "forbidden": ["trouble", "troubled"],
        "notes": "Caught 'troubled' in MRK 6:50. Use 'angmood', 'shaken', or 'stirred'.",
    },
    {
        "sourceTerm": "διακονέω",
        "prefixes": ["διακον", "διηκόν", "διακονή"],
        "preferred": ["help"],
        "admitted": ["wait on"],
        "forbidden": ["serve", "minister", "tend"],
        "notes": "Caught 'tended' in MAT 4:11. Use 'help' or 'wait on'.",
    },
    {
        "sourceTerm": "τίμιος",
        "prefixes": ["τιμι", "τίμι", "πολυτίμ", "πολύτιμ"],
        "exact_only": ["τίμιος", "τίμιον", "τιμίου", "τιμίῳ", "τιμία", "τιμίᾳ", "τίμια", "πολυτίμου", "πολύτιμον", "πολυτίμῳ"],
        "preferred": ["dear"],
        "admitted": ["dear-bought"],
        "forbidden": ["precious", "costly"],
        "notes": "Caught 'costly' in JHN 12:3. Use 'dear' or 'dear-bought'.",
    },
    {
        "sourceTerm": "καθαρός",
        "prefixes": ["καθαρ", "καθάρ"],
        "exact_only": ["καθαρός", "καθαρὸς", "καθαροῦ", "καθαρῷ", "καθαρόν", "καθαρὰ", "καθαρά", "καθαροί", "καθαροὶ", "καθαρῶν", "καθαροῖς", "καθαρούς", "καθαρᾷ", "καθαράν"],
        "preferred": ["clean"],
        "admitted": ["sheer"],
        "forbidden": ["pure"],
        "notes": "Caught 'pure' in JHN 12:3. Use 'clean' or 'sheer'.",
    },
    {
        "sourceTerm": "βαστάζω",
        "prefixes": ["βασταζ", "βαστάζ", "ἐβάστασ", "βαστάσ"],
        "preferred": ["bear"],
        "admitted": ["lift"],
        "forbidden": ["carry"],
        "notes": "Caught 'carries' in MAT 1:20. Use 'bear' or 'lift'.",
    },
    {
        "sourceTerm": "παρέρχομαι",
        "prefixes": ["παρερχ", "παρέρχ", "παρῆλθ", "παρέλθ"],
        "preferred": ["go by"],
        "admitted": ["fare away"],
        "forbidden": ["pass"],
        "notes": "Caught 'pass' in LUK 22:42. Use 'go by' or 'fare away'.",
    },
    {
        "sourceTerm": "δέχομαι",
        "prefixes": ["δεχ", "δέχ", "ἐδέξ", "δέξ"],
        "exact_only": ["δέχομαι", "δέχεται", "δέχονται", "δέξασθαι", "ἐδέξατο", "ἐδέξαντο", "δέξαι", "δέξηται", "δεξάμενος"],
        "preferred": ["take"],
        "admitted": ["welcome"],
        "forbidden": ["receive"],
        "notes": "Use 'take' or 'welcome', never Romance 'receive'.",
    },
    {
        "sourceTerm": "ἀποκρίνομαι",
        "prefixes": ["ἀποκριν", "ἀπεκρίθ", "ἀπεκρίθη", "ἀποκριθ"],
        "preferred": ["answer"],
        "admitted": [],
        "forbidden": ["reply"],
        "notes": "Use native OE 'answer', never Romance 'reply'.",
    },
    {
        "sourceTerm": "ἀπόλλυμι",
        "prefixes": ["ἀπολλ", "ἀπόλλ", "ἀπώλεσ", "ἀπώλ", "ἀπολ"],
        "exact_only": ["ἀπόλλυμι", "ἀπόλλυται", "ἀπολλύμεθα", "ἀπολλυμένοις", "ἀπολλυμένων", "ἀπώλεσεν", "ἀπόληται", "ἀπολέσαι", "ἀπολέσει", "ἀπολεῖται"],
        "preferred": ["forfare"],
        "admitted": ["fordo", "lose"],
        "forbidden": ["destroy", "perish"],
        "notes": "Use 'forfare', 'fordo', or 'lose', never Romance 'destroy'/'perish'.",
    },
    {
        "sourceTerm": "πάσχω",
        "prefixes": ["πασχ", "πάσχ", "ἔπαθ", "παθ"],
        "exact_only": ["πάσχω", "πάσχει", "πάσχειν", "πάσχων", "πάσχοντες", "ἔπαθεν", "ἐπάθετε", "παθεῖν", "παθών", "παθόντος"],
        "preferred": ["thole"],
        "admitted": ["bear"],
        "forbidden": ["suffer"],
        "notes": "Use OE 'thole' or 'bear', never Romance 'suffer'.",
    },
    {
        "sourceTerm": "ἐπαγγελία",
        "prefixes": ["ἐπαγγελι"],
        "preferred": ["oath"],
        "admitted": ["plight"],
        "forbidden": ["promise"],
        "notes": "Use 'oath' or 'plight', never Romance 'promise'.",
    },
    {
        "sourceTerm": "κληρονομία",
        "prefixes": ["κληρονομ"],
        "exact_only": ["κληρονομία", "κληρονομίας", "κληρονομίᾳ", "κληρονομίαν"],
        "preferred": ["heirship"],
        "admitted": ["birthright"],
        "forbidden": ["inheritance", "heritage"],
        "notes": "Use 'heirship' or 'birthright', never Romance 'inheritance'/'heritage'.",
    },
    {
        "sourceTerm": "ἐπιθυμία",
        "prefixes": ["ἐπιθυμι"],
        "preferred": ["yearning"],
        "admitted": ["lust", "longing"],
        "forbidden": ["desire"],
        "notes": "Use 'yearning', 'lust', or 'longing', never Romance 'desire'.",
    },
    {
        "sourceTerm": "ἀναστροφή",
        "prefixes": ["ἀναστροφ"],
        "preferred": ["walk"],
        "admitted": ["bearing"],
        "forbidden": ["conduct"],
        "notes": "Use 'walk' or 'bearing', never Latinate 'conduct'.",
    },
    {
        "sourceTerm": "ὑπακοή",
        "prefixes": ["ὑπακο"],
        "exact_only": ["ὑπακοή", "ὑπακοῆς", "ὑπακοῇ", "ὑπακοήν", "ὑπακοὴν"],
        "preferred": ["heedfulness"],
        "admitted": ["hearkening"],
        "forbidden": ["obedience"],
        "notes": "Use 'heedfulness' or 'hearkening', never Romance 'obedience'.",
    },
    {
        "sourceTerm": "ἄγνοια",
        "prefixes": ["ἀγνοι", "ἄγνοι"],
        "preferred": ["unknowing"],
        "admitted": [],
        "forbidden": ["ignorance"],
        "notes": "Use 'unknowing', never Romance 'ignorance'.",
    },
    {
        "sourceTerm": "φυλακή",
        "prefixes": ["φυλακ"],
        "exact_only": ["φυλακή", "φυλακῆς", "φυλακῇ", "φυλακήν", "φυλακὴν", "φυλακαῖς", "φυλακάς"],
        "preferred": ["ward"],
        "admitted": ["lockhouse"],
        "forbidden": ["prison"],
        "notes": "Use 'ward' or 'lockhouse', never Romance 'prison'.",
    },
    {
        "sourceTerm": "διώκω",
        "prefixes": ["διωκ", "διώκ", "ἐδίωξ", "διωξ"],
        "preferred": ["harry"],
        "admitted": ["hunt", "beset"],
        "forbidden": ["persecute"],
        "notes": "Use 'harry', 'hunt', or 'beset', never Romance 'persecute'.",
    },
    {
        "sourceTerm": "συκῆ",
        "prefixes": ["συκ", "σῦκ"],
        "exact_only": ["συκῆ", "συκῆς", "συκῇ", "συκῆν", "συκαῖ", "σῦκα"],
        "preferred": ["honey-apple tree"],
        "admitted": ["sweet-apple tree"],
        "forbidden": ["fig"],
        "notes": "Caught 'fig'/'figs' 15x in Gospels Round 1. Use 'honey-apple tree' or 'sweet-apple tree'.",
    },
    {
        "sourceTerm": "κληρονόμος",
        "prefixes": ["κληρονομ", "κληρονόμ"],
        "exact_only": ["κληρονόμος", "κληρονόμου", "κληρονόμῳ", "κληρονόμον", "κληρονόμοι", "κληρονόμων", "κληρονόμοις", "κληρονόμους"],
        "preferred": ["erve"],
        "admitted": ["birthrighter"],
        "forbidden": ["heir"],
        "notes": "Caught 'heir' 8x in Gospels Round 1. Use OE 'erve' (<OE ierfa) or 'birthrighter'.",
    },
    {
        "sourceTerm": "πλανάω",
        "prefixes": ["πλανα", "πλανῶ", "ἐπλαν", "πλανη"],
        "preferred": ["lead amiss"],
        "admitted": ["mislead"],
        "forbidden": ["astray"],
        "notes": "Caught 'astray' 4x in Gospels Round 1. Use 'lead amiss' or 'mislead'.",
    },
    {
        "sourceTerm": "σπλαγχνίζομαι",
        "prefixes": ["σπλαγχν", "ἐσπλαγχν"],
        "preferred": ["ruthed"],
        "admitted": ["heart-stirred"],
        "forbidden": ["moved", "move"],
        "notes": "Caught 'moved' 3x in Gospels Round 1. Use 'ruthed' or 'heart-stirred'.",
    },
    {
        "sourceTerm": "κάμηλος",
        "prefixes": ["καμηλ", "κάμηλ"],
        "preferred": ["olvend"],
        "admitted": [],
        "forbidden": ["camel"],
        "notes": "Caught 'camel' 4x in Gospels Round 1. Use OE 'olvend' (<OE olfend).",
    },
    {
        "sourceTerm": "λέων",
        "prefixes": ["λεοντ", "λεόντ", "λέων", "λέο"],
        "exact_only": ["λέων", "λέοντος", "λέοντι", "λέοντα", "λέοντες", "λεόντων", "λέουσι"],
        "preferred": ["manecat"],
        "admitted": [],
        "forbidden": ["lion"],
        "notes": "Caught 'lion' 3x in Epistles/Revelation Round 1. Use Anglish 'manecat'.",
    },
]
# Clean sentinel (no-op now)

# Exact Greek forms where prefix matching would collide with a sibling lemma
EXISTING_GREEK_EXACT_ONLY: dict[str, list[str]] = {
    "εὐαγγελίου": ["εὐαγγελίου", "εὐαγγέλιον", "εὐαγγελίῳ", "εὐαγγέλια", "εὐαγγελίων"],
    "σωτήρ": ["σωτήρ", "σωτὴρ", "σωτῆρος", "σωτῆρι", "σωτῆρί", "σωτῆρα", "σωτῆρες", "σωτήρων"],
    "χαρά": ["χαρά", "χαρὰ", "χαρᾶς", "χαρᾷ", "χαράν", "χαρὰν"],
    "πιστός": ["πιστός", "πιστὸς", "πιστοῦ", "πιστῷ", "πιστόν", "πιστὸν", "πιστοί", "πιστοὶ", "πιστῶν", "πιστοῖς", "πιστούς", "πιστή", "πιστῆς", "πιστήν", "πιστά", "πιστοῖς"],
    "ὄνος": ["ὄνος", "ὄνου", "ὄνῳ", "ὄνον", "ὄνοι", "ὄνων", "ὄνους"],
    "πόλις": ["πόλις", "πόλεως", "πόλει", "πόλιν", "πόλεις", "πόλεων", "πόλεσι", "πόλεσιν"],
}

# Greek lemma prefix hints for mining inflected SBLGNT forms for existing terms
EXISTING_GREEK_PREFIXES: dict[str, list[str]] = {
    "ἄγγελος": ["ἀγγελ", "ἄγγελ"],
    "μαθητής": ["μαθητ"],
    "προφήτης": ["προφητ", "προφῆτ"],
    "σῴζω": ["σῴζ", "σώζ", "σώσ", "ἔσωσ", "σωθ"],
    "σωτηρία": ["σωτηρι"],
    "μετανοέω": ["μετανο"],
    "βαπτίζω": ["βαπτιζ", "βαπτίζ", "βαπτισ", "ἐβάπτισ"],
    "βάπτισμα": ["βάπτισμ", "βαπτίσμ"],
    "διάβολος": ["διαβολ", "διάβολ"],
    "πειράζω": ["πειραζ", "πειράζ", "πειρασ", "ἐπείρασ"],
    "δύναμις": ["δυναμ", "δύναμ"],
    "σημεῖον": ["σημει", "σημεῖ"],
    "παραβολή": ["παραβολ"],
    "ἀρχιερεύς": ["ἀρχιερε", "ἀρχιερέ"],
    "πρεσβύτερος": ["πρεσβυτερ", "πρεσβύτερ"],
    "συνέδριον": ["συνεδρι", "συνέδρι"],
    "ὄχλος": ["ὀχλ", "ὄχλ"],
    "πόλις": ["πολ", "πόλ"],
    "ἱερόν": ["ἱερό", "ἱερῷ", "ἱεροῦ"],
    "ἔθνος": ["ἐθν", "ἔθν"],
    "λαός": ["λαό", "λαοῦ", "λαῷ", "λαόν", "λαοί"],
    "εἰρήνη": ["εἰρην", "εἰρήν"],
    "δόξα": ["δοξ", "δόξ"],
    "ἀναλαμβάνω": ["ἀναλαμβ", "ἀνελήμφθ"],
    "στρατιώτης": ["στρατιωτ", "στρατιῶτ"],
    "ἐπιτιμάω": ["ἐπιτιμ", "ἐπετίμ"],
    "παραδίδωμι": ["παραδιδ", "παραδίδ", "παρέδωκ", "παραδο"],
    "κηρύσσω": ["κηρυσσ", "κηρύσσ", "κήρυξ", "ἐκήρυξ"],
    "ἐξομολογέω": ["ἐξομολογ"],
    "μύρον": ["μυρ", "μύρ"],
    "μυρίζω": ["μυρισ", "ἐμύρισ"],
    "ἀλείφω": ["ἀλειφ", "ἤλειψ", "ἀλείψ"],
    "πτωχός": ["πτωχ"],
    "ἀπώλεια": ["ἀπωλει", "ἀπώλει"],
    "δῶρον": ["δωρ", "δῶρ"],
    "σταυρός": ["σταυρ"],
    "σταυρόω": ["σταυρο", "ἐσταύρ", "σταυρω"],
    "μνημεῖον": ["μνημει", "μνημεῖ"],
    "ἀνάστασις": ["ἀναστασ", "ἀνάστασ"],
    "εὐδοκέω": ["εὐδοκ", "ηὐδόκ"],
    "παιδίον": ["παιδι", "παιδί"],
    "διαθήκη": ["διαθηκ", "διαθήκ"],
    "φοῖνιξ": ["φοινικ", "φοίνικ"],
    "στρατιά": ["στρατι"],
    "βρέφος": ["βρεφ", "βρέφ"],
    "ἀπογράφω": ["ἀπογραφ", "ἀπογράφ"],
    "ἀπογραφή": ["ἀπογραφ"],
}


def verify_non_germanic_forbidden(word: str, etym: dict[str, Any]) -> bool:
    """Return True iff `word` is NOT purely Germanic/OE/Norse/German."""
    parts = [w.strip().lower() for w in word.split() if w.strip()]
    # Special compound allow (e.g. Holy Spirit -> Spirit is Romance)
    for p in parts:
        info = etym.get(p)
        if not info and p.endswith("ful") and p[:-3] in etym:
            info = etym[p[:-3]]
        if not info and p.endswith("ly") and p[:-2] in etym:
            info = etym[p[:-2]]
        if not info and p.endswith("ance") and p[:-4] in etym:
            info = etym[p[:-4]]
        if not info and p.endswith("ed") and p[:-2] in etym:
            info = etym[p[:-2]]
        if not info and p.endswith("ed") and p[:-1] in etym:
            info = etym[p[:-1]]
        if info:
            origin = str(info.get("origin") or "")
            if origin in ("Latin", "Romance", "French", "Greek", "Mixed"):
                return True
    # Also allow unambiguous known non-Germanic words missing from etymologies.json
    if word.lower() in {"sanhedrin", "sepulcher", "saviour"}:
        return True
    return False


def build_greek_vocab() -> Counter[str]:
    if not ALL_NT_PATH.exists():
        raise FileNotFoundError(f"Missing {ALL_NT_PATH}")
    data = json.loads(ALL_NT_PATH.read_text(encoding="utf-8"))
    counts: Counter[str] = Counter()
    for f in data.get("files", []):
        for c in f.get("cells", []):
            for w in GREEK_WORD_RE.findall(c.get("source") or ""):
                counts[w.lower()] += 1
    return counts


def mine_forms(prefixes: list[str], vocab: Counter[str], seed: list[str], exact_only: list[str] | None = None) -> list[str]:
    forms: list[str] = []
    seen: set[str] = set()
    for s in seed + (exact_only or []):
        sl = s.strip()
        if sl and sl.lower() not in seen:
            seen.add(sl.lower())
            forms.append(sl)
    if not exact_only:
        for w, _cnt in vocab.most_common():
            if any(w.startswith(p.lower()) for p in prefixes):
                if w not in seen:
                    seen.add(w)
                    forms.append(w)
                    if len(forms) >= 95:
                        break
    return forms[:95]


def fetch_all_live_terms(mcp: amp.AquillaMCPClient) -> list[dict[str, Any]]:
    terms: list[dict[str, Any]] = []
    cursor = None
    while True:
        args: dict[str, Any] = {"projectId": PID, "limit": 200}
        if cursor:
            args["cursor"] = cursor
        page = mcp.call_tool("list_terms", args)
        batch = page.get("terms") or page.get("data") or page.get("items") or []
        terms.extend(batch)
        cursor = page.get("nextCursor")
        if not cursor or not batch:
            break
    return terms


def main() -> None:
    ap = argparse.ArgumentParser(description="Push forbidden loanword renderings & NT terms to Aquilla")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    etym = json.loads(ETYM_PATH.read_text(encoding="utf-8"))
    vocab = build_greek_vocab()
    tok = amp.load_aquilla_token(require_org=True)
    mcp = amp.AquillaMCPClient(tok)

    live_terms = fetch_all_live_terms(mcp)
    by_source = {(t.get("sourceTerm") or "").strip(): t for t in live_terms if not t.get("deletedAt")}
    print(f"Live Aquilla terms: {len(by_source)}; SBLGNT Greek types: {len(vocab):,}")

    events: list[dict[str, Any]] = []
    updated_count = 0
    created_count = 0

    # 1. Update existing concepts with forbidden loanwords + mined SBLGNT forms
    for src_term, fb_list in EXISTING_TERM_FORBIDDEN_MAP.items():
        term = by_source.get(src_term)
        if not term:
            print(f"  [skip] existing term `{src_term}` not found in live terms")
            continue
        valid_fb: list[str] = []
        for fb in fb_list:
            if not verify_non_germanic_forbidden(fb, etym):
                print(f"  [BLOCKED-NATIVE] Refusing to forbid `{fb}` for `{src_term}`!")
                continue
            valid_fb.append(fb)

        existing_rends = list(term.get("renderings") or [])
        existing_lower = {(r.get("rendering") or "").strip().lower() for r in existing_rends}
        new_rends = [{"rendering": r.get("rendering"), "status": r.get("status")} for r in existing_rends if r.get("rendering")]
        added_any = False
        for fb in valid_fb:
            if fb.lower() not in existing_lower:
                new_rends.append({"rendering": fb, "status": "forbidden"})
                existing_lower.add(fb.lower())
                added_any = True

        # Enrich match.forms carefully while preserving excludedForms/affixes/foldMarks
        mo = dict(term.get("matchOptions") or {})
        old_forms = list(mo.get("forms") or [])
        prefixes = EXISTING_GREEK_PREFIXES.get(src_term, [])
        exact_only = EXISTING_GREEK_EXACT_ONLY.get(src_term)
        if exact_only:
            mined = mine_forms([], vocab, old_forms, exact_only=exact_only)
        elif prefixes and " " not in src_term:
            mined = mine_forms(prefixes, vocab, old_forms)
        else:
            mined = old_forms

        forms_changed = set(mined) != set(old_forms)
        if not added_any and not forms_changed:
            continue

        payload: dict[str, Any] = {
            "conceptId": term["conceptId"],
            "renderings": new_rends,
        }
        if forms_changed and mined:
            clean_match: dict[str, Any] = {"forms": mined}
            for k in ("excludedForms", "affixes", "foldMarks"):
                if k in mo and mo[k] is not None:
                    clean_match[k] = mo[k]
            payload["match"] = clean_match

        events.append({"kind": "term.update", "payload": payload})
        updated_count += 1

    # 2. Create new active NT concepts for unguarded loanwords
    for nc in NEW_CONCEPTS:
        src_term = nc["sourceTerm"]
        if src_term in by_source:
            print(f"  [skip-create] `{src_term}` already exists")
            continue
        rends: list[dict[str, str]] = []
        for p in nc["preferred"]:
            rends.append({"rendering": p, "status": "preferred"})
        for a in nc["admitted"]:
            rends.append({"rendering": a, "status": "admitted"})
        for fb in nc["forbidden"]:
            if not verify_non_germanic_forbidden(fb, etym):
                raise RuntimeError(f"Refusing to forbid native word `{fb}` in `{src_term}`")
            rends.append({"rendering": fb, "status": "forbidden"})
        forms = mine_forms(nc["prefixes"], vocab, [src_term], exact_only=nc.get("exact_only"))
        payload = {
            "sourceTerm": src_term,
            "renderings": rends,
            "status": "active",
            "notes": nc["notes"],
            "caseSensitive": False,
            "match": {"forms": forms},
        }
        events.append({"kind": "term.create", "payload": payload})
        created_count += 1

    print(f"Prepared {len(events)} EmitEvents ({updated_count} term.update, {created_count} term.create)")
    if args.dry_run or not events:
        print(json.dumps(events[:4], indent=2, ensure_ascii=False))
        return

    # Batch <= 200 per EmitEvents call
    for start in range(0, len(events), 100):
        chunk = events[start:start + 100]
        prep = mcp.call_tool("prepare_translations", {
            "projectId": PID,
            "commands": [{"kind": "EmitEvents", "events": chunk}],
        })
        cs_id = prep.get("changesetId")
        digest = prep.get("digest")
        mode = prep.get("mode")
        if mode == "ask":
            raise RuntimeError(f"Ask mode triggered: {prep.get('approvalUrl')}")
        if not cs_id or not digest:
            raise RuntimeError(f"Unexpected prepare response: {prep}")
        conf = mcp.call_tool("confirm_changeset", {
            "projectId": PID,
            "changesetId": cs_id,
            "digest": digest,
        })
        print(f"  [COMMITTED] changeset={cs_id} events={len(chunk)} -> status={conf.get('status')}")

    # Readback verification
    after = fetch_all_live_terms(mcp)
    active_after = [t for t in after if t.get("status") == "active" and not t.get("deletedAt")]
    with_forbidden = sum(
        1 for t in active_after
        if any((r.get("status") or "").lower() == "forbidden" for r in (t.get("renderings") or []))
    )
    total_forbidden = sum(
        1 for t in active_after for r in (t.get("renderings") or [])
        if (r.get("status") or "").lower() == "forbidden"
    )
    print(f"[VERIFIED READBACK] active_terms={len(active_after)}, concepts_with_forbidden={with_forbidden}, total_forbidden_renderings={total_forbidden}")


if __name__ == "__main__":
    main()
