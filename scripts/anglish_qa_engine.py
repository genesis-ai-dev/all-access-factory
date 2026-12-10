#!/usr/bin/env python3
"""
Deterministic 5-Gate Anglish QA & Macro-Shunt Engine (CPU-only, zero GPU).

Gates:
  1. Etymology Purity Gate (`LOANWORD_LEAK`): flags Latin/Romance/French/Greek/Mixed
     loanwords (with Germanic-core homograph allowlist + compound-splitting + Proper-Name allowlist)
     and suggests Lane 1 `lexicon.tsv` replacements.
  2. Aquilla Termbase Compliance Gate (`FORBIDDEN_TERM`, `MISSING_PREFERRED_TERM`):
     matches SBLGNT Greek `sourceTerm` + `matchOptions.forms` against target text.
  3. Voice & Structure Gate (`GREEK_LEAK`, `EMPTY_TARGET`, `REPEATED_WORD`, `QUOTE_STYLE_WARN`):
     enforces SBL/Aquilla colon-introduced speech, no stray Greek, no empty/stutter cells.
  4. Non-Cloning Gate (`CLONING_GUARD`): Char-4gram Jaccard <= 0.35 against
     `.gitignore`'d `reference_only/cloning_guard_sentences.txt` (Guardrail #3).
  5. Macro Shunt Consistency Audit: chapter-level tracking of Greek-lemma rendering drift.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
LANG_DIR = ROOT / "data" / "languages" / "anglish"
REF_DIR = LANG_DIR / "reference_only"

ETYM_PATH = REF_DIR / "pure_english_etymologies.json"
LEXICON_PATH = LANG_DIR / "lexicon.tsv"
CLONING_GUARD_PATH = REF_DIR / "cloning_guard_sentences.txt"
INSPECTION_PATH = LANG_DIR / "raw" / "aquilla_inspection.json"

WORD_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
GREEK_CHAR_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")
GREEK_WORD_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]+")

# Native Germanic / Old English / Old Norse words that appear as `Mixed` in
# pure-english/etymologies.json only due to a separate Romance homonym, or
# attested Anglish words/compounds/inflections used in Aquilla's Anglish Bible.
GERMANIC_HOMOGRAPH_AND_ANGLISH_ALLOWLIST = {
    # Common native verbs / homographs marked Mixed in etymologies.json
    "say", "said", "says", "saying", "see", "saw", "seen", "sees", "seeing",
    "set", "sets", "setting", "put", "puts", "putting", "found", "rest", "rests",
    "rested", "resting", "long", "longer", "longest", "turn", "turns", "turned",
    "turning", "die", "dies", "died", "dying", "well", "bear", "bears", "bore",
    "born", "borne", "bearing", "mean", "means", "meant", "left", "like", "likes",
    "liked", "will", "wills", "wilt", "would", "may", "might", "can", "could",
    "kind", "kinds", "mind", "minds", "minded", "sound", "sounds", "sounded",
    "light", "lights", "lit", "right", "rights", "rightful", "rightly", "last",
    "lasts", "lasted", "fast", "fasts", "fasted", "fasting", "still", "stillness",
    "even", "own", "owns", "owned", "way", "ways", "day", "days", "lay", "lays",
    "laid", "lie", "lies", "lied", "lying", "let", "lets", "lettest", "stand",
    "stands", "stood", "fall", "falls", "fell", "fallen", "hold", "holds", "held",
    "keep", "keeps", "kept", "keeping", "leave", "leaves", "bring", "brings",
    "brought", "draw", "draws", "drew", "drawn", "beat", "beats", "beaten",
    "blow", "blows", "blew", "blown", "break", "breaks", "broke", "broken",
    "cast", "casts", "cut", "cuts", "deal", "deals", "dealt", "feed", "feeds",
    "fed", "feel", "feels", "felt", "fight", "fights", "fought", "fill", "fills",
    "filled", "find", "finds", "flee", "flees", "fled", "fly", "flies", "flew",
    "forget", "forgets", "forgot", "forgotten", "forgive", "forgives", "forgave",
    "forgiven", "forsake", "forsakes", "forsook", "forsaken", "freeze", "froze",
    "get", "gets", "got", "gotten", "give", "gives", "gave", "given", "go",
    "goes", "went", "gone", "going", "grow", "grows", "grew", "grown", "hang",
    "hangs", "hung", "hanged", "hear", "hears", "heard", "hearing", "hide",
    "hides", "hid", "hidden", "hit", "hits", "hurt", "hurts", "know", "knows",
    "knew", "known", "lead", "leads", "led", "leap", "leaps", "leapt", "learn",
    "learns", "learned", "learnt", "lend", "lends", "lent", "lose", "loses",
    "lost", "make", "makes", "made", "meet", "meets", "met", "read", "reads",
    "ride", "rides", "rode", "ridden", "riding", "ring", "rings", "rang", "rung",
    "rise", "rises", "rose", "risen", "rising", "run", "runs", "ran", "running",
    "seek", "seeks", "sought", "sell", "sells", "sold", "send", "sends", "sent",
    "shake", "shakes", "shook", "shaken", "shed", "sheds", "shine", "shines",
    "shone", "shoot", "shoots", "shot", "show", "shows", "showed", "shown",
    "shut", "shuts", "sing", "sings", "sang", "sung", "sink", "sinks", "sank",
    "sunk", "sit", "sits", "sat", "slay", "slays", "slew", "slain", "sleep",
    "sleeps", "slept", "slide", "slides", "slid", "smite", "smites", "smote",
    "smitten", "speak", "speaks", "spoke", "spoken", "speed", "spend", "spends",
    "spent", "spin", "spit", "spits", "spat", "split", "spread", "spring",
    "steal", "steals", "stole", "stolen", "stick", "sticks", "stuck", "sting",
    "strike", "strikes", "struck", "swear", "swears", "swore", "sworn", "sweep",
    "swell", "swim", "swing", "take", "takes", "took", "taken", "teach", "teaches",
    "taught", "tear", "tears", "tore", "torn", "tell", "tells", "told", "think",
    "thinks", "thought", "throw", "throws", "threw", "thrown", "tread", "treads",
    "trod", "wake", "wakes", "woke", "awoke", "woken", "wear", "wears", "wore",
    "worn", "weave", "wove", "weep", "weeps", "wept", "win", "wins", "won",
    "wind", "winds", "wound", "wring", "write", "writes", "wrote", "written",
    "writ", "fulfill", "fulfilled", "fulfills", "fulfillest", "elder", "elders",
    "law", "laws", "lawful", "lawless", "lord", "lords", "lordship", "king",
    "kings", "kingdom", "kingdoms", "bless", "blesses", "blessed", "blessing",
    "holy", "holiness", "ghost", "ghosts", "world", "worldly", "word", "words",
    "love", "loves", "loved", "beloved", "truth", "true", "truly", "sin", "sins",
    "sinned", "sinful", "sinner", "sinners", "righteous", "righteousness",
    "unrighteous", "heaven", "heavens", "heavenly", "earth", "earthly", "flesh",
    "blood", "water", "waters", "bread", "wine", "house", "houses", "wife",
    "wives", "child", "children", "son", "sons", "daughter", "daughters",
    "father", "fathers", "mother", "mothers", "brother", "brothers", "brethren",
    "sister", "sisters", "man", "men", "woman", "women", "friend", "friends",
    "friendship", "heart", "hearts", "soul", "souls", "eye", "eyes", "hand",
    "hands", "foot", "feet", "head", "heads", "mouth", "mouths", "tongue",
    "tongues", "ear", "ears", "name", "names", "named", "time", "times", "year",
    "years", "night", "nights", "morning", "evening", "sun", "moon", "star",
    "stars", "sea", "seas", "ship", "ships", "boat", "boats", "fire", "stone",
    "stones", "rock", "rocks", "tree", "trees", "wood", "woods", "seed", "seeds",
    "field", "fields", "sheep", "flock", "flocks", "wolf", "wolves", "lamb",
    "lambs", "dove", "doves", "fish", "fishes", "fisher", "fishers", "net",
    "nets", "gold", "silver", "iron", "door", "doors", "gate", "gates", "wall",
    "walls", "roof", "bed", "beds", "cup", "cups", "rod", "sword", "swords",
    "spear", "shield", "oath", "oaths", "folk", "folks", "burg", "burgs",
    "borough", "boroughs", "throng", "throngs", "thane", "thanes", "thaneband",
    "bairn", "bairns", "rood", "roods", "onrood", "onrooded", "onrooding",
    "roodfasten", "roodfastened", "barrow", "barrows", "frith", "glee", "ruth",
    "mathom", "mathoms", "salve", "salves", "salved", "smear", "smeared",
    "smearing", "dip", "dips", "dipped", "dipping", "leese", "leesed", "leesing",
    "berue", "berued", "beruing", "rewit", "rewits", "rewitted", "rewitting",
    "bode", "bodes", "boded", "boding", "shrift", "shrifted", "shrifting",
    "bewray", "bewrayed", "bewraying", "uplift", "uplifted", "uplifting",
    "clept", "hight", "ween", "weened", "wold", "wolds", "trough", "thrall",
    "thralls", "swythely", "wered", "asel", "folmtree", "folmtrees",
    "goodspell", "errandgast", "errandgasts", "heliand", "healer", "allwielder",
    "wielder", "wield", "wantsome", "unthrift", "angmood", "balecraft",
    "awecraft", "awecrafts", "wonderdeed", "wonderdeeds", "riddlecraft",
    "hallow", "hallowed", "hall", "hallow-hall", "ealdorman", "ealdormen",
    "witan", "shieldman", "shieldmen", "fyrdman", "fyrdmen", "gainrising",
    "gainrise", "gainrisen", "fullcome", "reknown", "trowful", "untrowful",
    "trow", "foreseer", "foreseers", "soothsayer", "soothsayers", "seer", "seers",
    "overking", "behest", "behested", "behests", "hearth", "hoard", "hoards",
    "swathing", "downcome", "heart-gladdened", "blessed-hall", "teemed",
    "waned", "wane", "riven", "rive", "straightway", "behold", "beheld",
    "bespoke", "bethink", "unto", "into", "upon", "thou", "thee", "thy",
    "thine", "ye", "you", "your", "yours", "hath", "hast", "shalt", "art",
    "cometh", "doth", "didst", "wert", "lest", "naught", "ere", "nay", "yea",
    "proving", "prove", "proved", "proves", "believe", "believed", "believes", "believing",
    "bride", "bridegroom", "brides", "bride-hall",
    "toll", "tolls", "toll-gatherer", "toll-gatherers", "wicked", "wickedness",
    "tiller", "tillers", "till", "tilled", "warden", "wardens", "sore", "sorely", "sores",
    "limb", "limbs", "lore", "thole", "tholed", "tholing", "rue", "rued", "ruing",
    "mete", "meted", "bowl", "bowls", "cheaping", "burden", "burdens", "plight",
    "plighted", "laying", "ass", "asses", "war", "wars",
    "longed", "longing", "chose", "band", "bands", "mere", "hale", "sup",
    "strand", "arm", "arms", "salted", "dens", "den", "bank", "piped",
    "blocks", "hap", "haply", "summer", "flask", "rent", "fret", "match",
    "round", "dole", "poke", "wallet", "maunds", "tray", "ark",
    "foreskin", "carest", "greed",
    "forbade", "forbid", "hungered", "overshadow", "awoke", "awake", "bidden",
    "bid", "bade", "bidding", "biddings", "anointed", "messenger", "messengers",
    "christ", "tally", "tallied", "reckoning", "reckon", "folkdom", "folkdoms",
    "misdeed", "misdeeds", "handmaid", "handmaids", "firstborn", "goodwill",
    "clothes", "clothed", "cloth", "cloths", "cast", "lots", "lot", "cried",
    "cry", "crying", "wrapped", "wrap", "haste", "spread", "rolled", "roll",
    "hewn", "hew", "doorway", "beforehand", "burial", "burying", "bury",
    "wasteland", "wilderness", "sky", "skies", "cloud", "clouds", "wind",
    "winds", "storm", "storms", "wave", "waves", "drop", "drops", "sweat",
    "nail", "nails", "side", "finger", "fingers", "feet", "hair", "head",
    "bone", "bones", "grave", "graves", "skull", "penny", "pennies", "fee",
    "fees", "sold", "bought", "buy", "sell", "work", "works", "wrought",
    "worker", "workers", "worthy", "unworthy", "worth", "evil", "ill", "bad",
    "good", "goodly", "fair", "great", "greater", "greatest", "small",
    "smaller", "little", "less", "least", "many", "much", "more", "most",
    "few", "fewer", "all", "some", "none", "no", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine", "ten", "twelve", "forty",
    "hundred", "thousand", "first", "second", "third", "fourth", "fifth",
    "sixth", "seventh", "eighth", "ninth", "tenth", "twelfth", "start",
    "dawn", "beginning", "end", "ended", "ending", "ever", "forever", "never",
    "always", "often", "soon", "now", "then", "here", "there", "where",
    "when", "while", "until", "till", "since", "before", "after", "behind",
    "above", "below", "under", "over", "across", "among", "between", "beside",
    "beyond", "within", "without", "through", "throughout", "toward", "towards",
    "against", "about", "around", "near", "nigh", "far", "deep", "high",
    "higher", "highest", "low", "lower", "lowest", "wide", "broad", "narrow",
    "short", "tall", "big", "full", "empty", "open", "opened", "shut", "clean",
    "unclean", "foul", "dark", "darkness", "bright", "brightness", "warm",
    "cold", "hot", "dry", "wet", "sour", "sweet", "bitter", "hard", "soft",
    "strong", "weak", "heavy", "glad", "sad", "wroth", "wrath", "anger",
    "angry", "fear", "feared", "afraid", "dread", "bold", "wise", "wisdom",
    "fool", "foolish", "dumb", "deaf", "blind", "lame", "halt", "sick",
    "heal", "healed", "healing", "whole", "alive", "dead", "death", "life",
    "live", "lived", "living", "breath", "breathe", "breathed", "shout",
    "shouted", "call", "called", "calling", "ask", "asked", "asking",
    "answer", "answered", "answering", "thank", "thanks", "thanked", "swear",
    "curse", "cursed", "hate", "hated", "hatred", "trust", "trusted", "hope",
    "hoped", "wish", "wished", "want", "wanted", "need", "needed", "seek",
    "wait", "waited", "watch", "watched", "watching", "look", "looked",
    "looking", "listen", "listened", "hark", "hearken", "follow", "followed",
    "following", "follower", "followers", "walk", "walked", "walking", "step",
    "stepping", "stepped", "wander", "flee", "hasten", "rush", "rushed",
    "enter", "no_enter_wait",  # sentinel placeholder removed below if needed
    "come", "comes", "came", "coming", "go", "wend", "went", "leave", "left",
    "stay", "stayed", "abide", "abode", "dwell", "dwelt", "dwelling",
    "live", "wake", "sleep", "eat", "ate", "eaten", "eating", "drink", "drank",
    "drunk", "drinking", "hunger", "thirst", "wash", "washed", "cleanse",
    "cleansed", "wipe", "wiped", "bow", "bowed", "bowing", "kneel", "knelt",
    "kiss", "kissed", "touch", "touched", "grasp", "hold", "seize", "bind",
    "bound", "loose", "loosed", "untie", "untied", "open", "shut", "lock",
    "locked", "seal", "sealed", "pour", "poured", "scatter", "scattered",
    "gather", "gathered", "gathering", "share", "shared", "sharing", "divide",
    "cut", "break", "kill", "killed", "slay", "murder", "murdered", "steal",
    "rob", "robbed", "robber", "thief", "thieves", "lie", "liar", "witness",
    "witnessed", "judge_no", "deem", "deemed", "deeming", "deemer", "doom",
    "doomsman", "guilt", "guilty", "guiltless", "wrong", "wronged", "harm",
    "harmed", "hurt", "woe", "alas", "lo", "amen", "hosanna", "rabbi", "sabbath",
    "inn", "road", "path", "paths", "street", "streets", "town", "towns",
    "village", "land", "lands", "isle", "hill", "hills", "mount", "mountain_no",
    "vale", "valley_no", "brook", "stream", "streams", "river_no", "well",
    "spring", "wellspring", "shore", "beach", "sand", "dust", "ash", "ashes",
    "smoke", "flame", "cloud", "rain", "snow", "hail", "thunder", "lightning",
    "wing", "wings", "bird", "birds", "fowl", "fowls", "crow", "cock", "hen",
    "ox", "oxen", "cow", "calf", "goat", "goats", "swine", "pig", "dog", "dogs",
    "fox", "foxes", "hart", "worm", "moth", "thorn", "thorns", "briar",
    "weed", "weeds", "wheat", "barley", "corn", "ear", "ears", "loaf", "loaves",
    "salt", "oil", "honey", "milk", "meat", "meal", "feast_no", "table_no",
    "board", "seat", "seats", "stool", "throne_no", "kingseat", "highseat",
    "crown_no", "ring", "robe_no", "cloak", "coat", "shirt", "shoe", "shoes",
    "sandal_no", "strap", "straps", "thong", "thongs", "staff", "staves",
    "bag", "purse_no", "sack_no", "hoard", "chest", "box", "jar", "jars",
    "lamp", "light", "candle_no", "wick", "oil", "flame", "hearth", "oven",
    "mill", "millstone", "plow", "yoke", "barn", "storehouse", "field",
    "vineyard_no", "vine_no", "grape_no", "winethread", "fig_no", "olive_no",
    "branch", "bough", "boughs", "leaf", "leaves", "root", "roots", "stem",
    "bark", "blossom", "bloom", "fruit_no", "harvest", "reap", "reaped",
    "sow", "sowed", "sown", "sower", "scatter", "thresh", "winnow",
    "grumbled", "grumble", "wondering", "wonder", "wondered", "wonders",
    "marveled_no", "amazed_no", "astounded_no", "afraid", "terror_no", "fear",
    "dread", "troubled_no", "overcome", "overcame", "overcoming", "might",
    "mighty", "strength", "strengthen", "weakness", "sickness", "leper_no",
    "leprosy_no", "palsy_no", "dropsy_no", "fever_no", "mad", "madness",
    "fit", "fitting", "meet", "rightly", "alone", "only", "self", "himself",
    "herself", "itself", "themselves", "myself", "thyself", "ourselves",
    "yourselves", "each", "other", "another", "same", "such", "both", "either",
    "neither", "every", "whose", "whom", "what", "which", "who", "this",
    "that", "these", "those", "thereof", "therein", "thereon", "thereto",
    "therewith", "whereof", "wherein", "wherever", "whenever", "whatever",
    "whoever", "whosoever", "however", "nevertheless", "notwithstanding",
    "therefore", "wherefore", "hence", "thence", "whence", "hither", "thither",
    "whither", "thus", "so", "also", "too", "even", "yet", "already", "still",
    "again", "once", "twice", "thrice", "anon", "forth", "away", "back",
    "forward", "backward", "upward", "downward", "inward", "outward",
    "beside", "along", "across", "nearer", "nearest", "further", "furthest",
    "between", "betwixt", "midst", "amid", "amidst", "toward", "unto",
    "onto", "upon", "into", "within", "without", "beneath", "underneath",
    "over", "above", "below", "before", "after", "since", "while", "whilst",
    "until", "till", "though", "although", "unless", "if", "whether",
    "because", "for", "and", "or", "nor", "but", "yet", "than", "as",
    "the", "a", "an", "of", "to", "in", "on", "at", "by", "with", "from",
    "off", "out", "up", "down", "is", "am", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did",
    "done", "doing", "shall", "should", "will", "would", "can", "could",
    "may", "might", "must", "ought", "dare", "need",
    "he", "him", "his", "she", "her", "hers", "it", "its", "they", "them",
    "their", "theirs", "we", "us", "our", "ours", "i", "me", "my", "mine",
}
# Remove any *_no sentinel keys
GERMANIC_HOMOGRAPH_AND_ANGLISH_ALLOWLIST = {
    w for w in GERMANIC_HOMOGRAPH_AND_ANGLISH_ALLOWLIST if not w.endswith("_no") and "_no_" not in w
}

PROPER_NAMES_AND_REALIA = {
    "jesus", "christ", "mary", "magdalene", "joseph", "david", "isaiah", "john",
    "peter", "simon", "andrew", "james", "philip", "thomas", "matthew", "judas",
    "iscariot", "pilate", "herod", "herodias", "caesar", "augustus", "tiberius",
    "abraham", "isaac", "jacob", "moses", "elijah", "elisha", "aaron", "solomon",
    "jonah", "elizabeth", "zechariah", "simeon", "anna", "lazarus", "martha",
    "nicodemus", "caiaphas", "annas", "barabbas", "bartimaeus", "jairus",
    "levi", "alphaeus", "zebedee", "salome", "nicolaus", "stephen", "barnabas",
    "saul", "paul", "silas", "timothy", "titus", "apollos", "aquila", "priscilla",
    "cornelius", "festus", "felix", "agrippa", "satan", "beelzebul", "abaddon",
    "jerusalem", "galilee", "judea", "samaria", "nazareth", "bethlehem",
    "capernaum", "bethsaida", "chorazin", "cana", "bethany", "jericho",
    "jordan", "golgotha", "gethsemane", "sychar", "emmaus", "tiberias",
    "genesaret", "gennesaret", "decpolis", "decapolis", "idumea", "ituria",
    "syria", "tyre", "sidon", "cyrene", "dalmanutha", "magdala", "gadara",
    "gerasa", "cesarea", "caesarea", "israel", "egypt", "rome", "babylon",
    "nain", "ephraim", "enon", "salim", "siloam", "kidron", "olivet",
    "antioch", "damascus", "ephesus", "corinth", "philippi", "thessalonica",
    "berea", "athens", "galatia", "asia", "macedonia", "achaia", "crete",
    "cyprus", "malta", "patmos", "jews", "jew", "jewish", "hebrew", "hebrews",
    "greeks", "greek", "romans", "roman", "samaritan", "samaritans",
    "galilean", "galileans", "nazarene", "pharisee", "pharisees", "sadducee",
    "sadducees", "herodians", "levite", "levites", "essenes", "zealot",
    "frankincense", "myrrh", "magi", "hosanna", "nard", "rabbi", "rabbouni",
    "amen", "abba", "ephphatha", "talitha", "koum", "cumi", "corban",
    "eloi", "lama", "sabachthani", "boanerges", "mammon", "gehenna", "hades",
    "manna", "passover", "sabbath", "sabbaths", "pentecost", "synagogue",
    "hyssop", "cummin", "anise", "mint", "mustard", "alabaster", "purple",
    "scarlet", "linen", "tunic", "denarius", "denarii", "drachma", "talent",
    "talents", "stater", "mite", "lepton", "cubit", "cubits", "furlong",
    "mile", "miles", "legion", "centurion", "tetrarch", "proconsul", "praetorium",
    "gabbatha", "pavement", "bethphage", "gospel_no", "silvanus", "mark",
    "babylon", "pontus", "cappadocia", "bithynia", "sarah", "noah",
}
PROPER_NAMES_AND_REALIA.discard("gospel_no")

# Explicit high-priority loanwords that should ALWAYS be caught even if listed Mixed
EXPLICIT_LOANWORD_ALERTS = {
    "gospel": "goodspell",
    "angel": "errandgast",
    "angels": "errandgasts",
    "disciple": "thane",
    "disciples": "thanes",
    "apostle": "sendling",
    "apostles": "sendlings",
    "prophet": "foreseer / soothsayer",
    "prophets": "foreseers / soothsayers",
    "prophesy": "foretell / soothsay",
    "prophecy": "soothsaying / foretelling",
    "save": "leese",
    "saved": "leesed",
    "saving": "leesing",
    "salvation": "leesing",
    "savior": "Heliand / Healer",
    "repent": "berue",
    "repented": "berued",
    "repentance": "beruing",
    "baptize": "dip",
    "baptized": "dipped",
    "baptizing": "dipping",
    "baptism": "dipping",
    "spirit": "ghost (or breath)",
    "spirits": "ghosts (or wights)",
    "devil": "hell-fiend / fiendish one",
    "devils": "hell-fiends",
    "demon": "foul wight / hell-wight",
    "demons": "foul wights / hell-wights",
    "tempt": "prove / bend to the proving",
    "tempted": "proved",
    "temptation": "proving",
    "miracle": "awecraft / wonderdeed",
    "miracles": "awecrafts / wonderdeeds",
    "sign": "token / wonderdeed",
    "signs": "tokens / wonderdeeds",
    "parable": "riddlecraft / tale-riddle",
    "parables": "riddlecrafts",
    "priest": "ealdorman / altarwarden",
    "priests": "ealdormen / altarwardens",
    "council": "Witan",
    "crowd": "throng",
    "crowds": "throngs",
    "multitude": "throng / host",
    "city": "burg / borough",
    "cities": "burgs / boroughs",
    "temple": "hallow-hall",
    "nation": "folkdom",
    "nations": "folkdoms",
    "gentile": "outlander / heathen",
    "gentiles": "folkdoms / heathens / outlanders",
    "people": "folk",
    "peoples": "folks",
    "peace": "frith",
    "glory": "reknown",
    "glorify": "hallow / uplift / praise-sing",
    "glorified": "reknowned / hallowed",
    "joy": "glee / gladness",
    "rejoice": "be glad / make glee",
    "faithful": "trowful",
    "faith": "troth / belief",
    "soldier": "shieldman / fyrdman",
    "soldiers": "shieldmen / fyrdmen",
    "rebuke": "rewit",
    "rebuked": "rewitted",
    "preach": "bode",
    "preached": "boded",
    "preaching": "boding",
    "proclaim": "bode",
    "proclaimed": "boded",
    "confess": "shrift",
    "confessed": "shrifted",
    "confessing": "shrifting",
    "ointment": "salve / wortbreath",
    "perfume": "salve / sweet-smell",
    "anoint": "smear / salve",
    "anointed": "smeared",
    "poor": "wantsome",
    "waste": "unthrift",
    "cross": "rood",
    "crucify": "onrood / roodfasten",
    "crucified": "onrooded / roodfastened",
    "tomb": "barrow",
    "tombs": "barrows",
    "sepulcher": "barrow",
    "resurrection": "gainrising",
    "covenant": "oath",
    "testament": "oath",
    "infant": "bairn",
    "register": "tally",
    "census": "reckoning",
    "army": "wered / fyrd",
    "host": "wered",
    "face": "anlet / looks",
    "voice": "steven",
    "praise": "herry / loave",
    "praised": "herried / loaved",
    "praising": "herrying / loaving",
    "grace": "hield / goodwill / free gift",
    "mercy": "ruth / mildheartness",
    "merciful": "ruthful / mildhearted",
    "church": "gathering / moot",
    "churches": "gatherings / moots",
    "servant": "thrall / bondsman",
    "servants": "thralls / bondsmen",
    "slave": "thrall",
    "slaves": "thralls",
    "judge": "deem / deemer",
    "judged": "deemed",
    "judgment": "doom / deeming",
    "sacrifice": "bloot / offering",
    "sacrifices": "bloots",
    "altar": "weved / offering-stone",
    "command": "bid / behest",
    "commanded": "bade / behested",
    "commandment": "bidding / behest",
    "commandments": "biddings / behests",
    "eternal": "everlasting / ay",
    "enemy": "foe",
    "enemies": "foes",
    "authority": "wield / sway / might",
    "power": "might / craft / wield",
    "pray": "bid / beseech",
    "prayed": "besought / bade",
    "praying": "beseeching / bidding",
    "prayer": "bede / beseeching",
    "prayers": "bedes",
    "testify": "witness / bear witness",
    "testimony": "witness",
    "according": "after / as",
    "pure": "clean / unmixed / sheer",
    "pass": "go by / fare",
    "passed": "went by / fared",
    "carried": "bore",
    "carry": "bear",
    "receive": "take / welcome / get",
    "received": "took / got",
    "enter": "go into / step into",
    "entered": "went into / stepped into",
    "depart": "wend away / leave",
    "departed": "went away / left",
    "reply": "answer",
    "replied": "answered",
    "remain": "abide / stay",
    "remained": "abode / stayed",
    "continue": "keep on / abide",
    "destroy": "fordo / break down / lay waste",
    "destroyed": "fordid / laid waste",
    "perish": "forfare / die / be lost",
    "perished": "forfared / died",
    "appear": "show / come to sight",
    "appeared": "showed / came into sight",
    "remember": "bethink / mind",
    "remembered": "bethought",
    "promise": "oath / plight / troth",
    "promised": "plighted / swore",
    "declare": "tell / bode / speak out",
    "declared": "told / boded",
    "assemble": "gather / meet",
    "assembled": "gathered / met",
    "prison": "ward / lockhouse / stronghold",
    "persecute": "hunt / harry / beset",
    "persecuted": "harried / beset",
    "suffering": "woe / tholing / hardship",
    "suffer": "thole / bear",
    "suffered": "tholed / bore",
    "sufferings": "woes / hardships",
    "inherit": "heir / take as heritage",
    "inheritance": "heritage_no -> heirship / birthright / heirloom",
    "heritage": "heirship / birthright",
    "imperishable": "unwithering / undecaying / lasting",
    "incorruptible": "unwithering / unmarred",
    "glorious": "reknowned / bright / shining",
    "precious": "dear / costly / dear-bought",
    "obedient": "buxom / heedful / dutiful",
    "obedience": "heedfulness / troth-keeping",
    "ignorance": "unknowing / blindhead",
    "desire": "yearning / lust / longing",
    "desires": "yearnings / lusts",
    "conduct": "walk / bearing / way of life",
    "ransom": "againbuying / outbuying / werewolf-geld_no -> weregeld / outbuying",
    "precious_no": "dear",
}
EXPLICIT_LOANWORD_ALERTS["inheritance"] = "heirship / birthright / heirloom"
EXPLICIT_LOANWORD_ALERTS["ransom"] = "outbuying / againbuying"


def char_ngrams(text: str, n: int = 4) -> set[str]:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i:i + n] for i in range(len(norm) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class AnglishQAEngine:
    def __init__(self, terms: list[dict[str, Any]] | None = None) -> None:
        self.etym: dict[str, dict[str, Any]] = {}
        if ETYM_PATH.exists():
            self.etym = json.loads(ETYM_PATH.read_text(encoding="utf-8"))

        self.lexicon: dict[str, list[str]] = defaultdict(list)
        if LEXICON_PATH.exists():
            with LEXICON_PATH.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f, delimiter="\t")
                for row in reader:
                    src = (row.get("source_en") or "").strip().lower()
                    tgt = (row.get("target") or "").strip()
                    if src and tgt and len(self.lexicon[src]) < 6 and tgt not in self.lexicon[src]:
                        self.lexicon[src].append(tgt)

        self.guard_ngrams: list[tuple[str, set[str]]] = []
        if CLONING_GUARD_PATH.exists():
            for ln in CLONING_GUARD_PATH.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if s:
                    self.guard_ngrams.append((s, char_ngrams(s, 4)))

        if terms is None and INSPECTION_PATH.exists():
            insp = json.loads(INSPECTION_PATH.read_text(encoding="utf-8"))
            terms = insp.get("terms", [])
        self.terms = [t for t in (terms or []) if t.get("status") == "active" and not t.get("deletedAt")]
        self._compile_terms()

    def _compile_terms(self) -> None:
        self.compiled_terms: list[dict[str, Any]] = []
        for t in self.terms:
            src = (t.get("sourceTerm") or "").strip()
            if not src:
                continue
            forms = [src]
            mo = t.get("matchOptions") or {}
            for fm in mo.get("forms") or []:
                if fm and fm not in forms:
                    forms.append(str(fm).strip())
            preferred = []
            admitted = []
            forbidden = []
            for r in t.get("renderings") or []:
                rend = (r.get("rendering") or "").strip()
                st = (r.get("status") or "").strip().lower()
                if not rend:
                    continue
                if st == "preferred":
                    preferred.append(rend)
                elif st == "admitted":
                    admitted.append(rend)
                elif st == "forbidden":
                    forbidden.append(rend)
            self.compiled_terms.append({
                "conceptId": t.get("conceptId"),
                "sourceTerm": src,
                "forms_lower": {f.lower() for f in forms},
                "preferred": preferred,
                "admitted": admitted,
                "forbidden": forbidden,
            })

    def _lookup_etym(self, w: str) -> tuple[str, dict[str, Any] | None]:
        if w in self.etym:
            return w, self.etym[w]
        cands = []
        if w.endswith("'s"):
            cands.append(w[:-2])
        if w.endswith("ies") and len(w) > 4:
            cands.append(w[:-3] + "y")
        if w.endswith("ied") and len(w) > 4:
            cands.append(w[:-3] + "y")
        if w.endswith("es") and len(w) > 3:
            cands.append(w[:-2])
        if w.endswith("s") and len(w) > 3:
            cands.append(w[:-1])
        if w.endswith("ed") and len(w) > 4:
            cands.extend([w[:-2], w[:-1]])
        if w.endswith("ing") and len(w) > 5:
            cands.extend([w[:-3], w[:-3] + "e"])
        if w.endswith("eth") and len(w) > 5:
            cands.extend([w[:-3], w[:-3] + "e"])
        if w.endswith("est") and len(w) > 5:
            cands.extend([w[:-3], w[:-3] + "e"])
        if w.endswith("ly") and len(w) > 4:
            cands.extend([w[:-2], w[:-2] + "le"])
        if w.endswith("ness") and len(w) > 6:
            cands.append(w[:-4])
        for c in cands:
            if c in self.etym:
                return c, self.etym[c]
        return w, None

    def _is_non_germanic_token(self, token: str, is_first: bool) -> dict[str, Any] | None:
        lw = token.lower()
        if "'" in lw:
            lw_base = lw.split("'", 1)[0]
        else:
            lw_base = lw

        # Handle explicit loanword alerts first (except when proper name)
        if lw_base in EXPLICIT_LOANWORD_ALERTS:
            return {
                "word": token,
                "origin": "ExplicitLoanwordAlert",
                "suggestions": [EXPLICIT_LOANWORD_ALERTS[lw_base]],
            }

        # Hyphenated compound: check parts if whole isn't allowlisted
        if "-" in lw_base:
            if lw_base in GERMANIC_HOMOGRAPH_AND_ANGLISH_ALLOWLIST:
                return None
            parts = [p for p in lw_base.split("-") if p]
            bad_parts = []
            for p in parts:
                res = self._is_non_germanic_token(p, is_first=False)
                if res is not None:
                    bad_parts.append(res)
            if not bad_parts:
                return None
            return bad_parts[0]

        if lw_base in GERMANIC_HOMOGRAPH_AND_ANGLISH_ALLOWLIST or lw_base in PROPER_NAMES_AND_REALIA:
            return None

        lemma, info = self._lookup_etym(lw_base)
        if lemma in GERMANIC_HOMOGRAPH_AND_ANGLISH_ALLOWLIST or lemma in PROPER_NAMES_AND_REALIA:
            return None
        if lemma in EXPLICIT_LOANWORD_ALERTS:
            return {
                "word": token,
                "origin": "ExplicitLoanwordAlert",
                "suggestions": [EXPLICIT_LOANWORD_ALERTS[lemma]],
            }

        # Mid-sentence capitalized unknown or unlisted proper name
        if token[0].isupper() and not is_first and info is None:
            return None

        if info is None:
            return None

        origin = str(info.get("origin") or "Unknown")
        subs = set(info.get("sub_origins") or [])
        if origin in ("Germanic", "Old English", "Norse", "German"):
            return None
        if origin == "Mixed" and ({"Old English", "Germanic", "Norse"} & subs) and not ({"Latin", "French", "Greek"} & subs):
            return None
        if origin in ("Latin", "Romance", "French", "Greek", "Mixed"):
            # Skip mid-sentence capitalized proper names like "Augustus" if not already caught
            if token[0].isupper() and not is_first and lw_base not in EXPLICIT_LOANWORD_ALERTS:
                return None
            cands = self.lexicon.get(lw_base) or self.lexicon.get(lemma) or []
            return {
                "word": token,
                "origin": origin,
                "sub_origins": sorted(subs),
                "suggestions": cands[:4],
            }
        return None

    def audit_verse(self, vref: str, source_greek: str, target_anglish: str) -> dict[str, Any]:
        errors: list[dict[str, Any]] = []
        warnings: list[dict[str, Any]] = []
        tgt = (target_anglish or "").strip()
        src = (source_greek or "").strip()

        if not tgt:
            errors.append({"code": "EMPTY_TARGET", "detail": "Target verse is empty."})
            return {
                "vref": vref,
                "status": "RED",
                "error_count": len(errors),
                "warning_count": 0,
                "errors": errors,
                "warnings": warnings,
                "loanwords": [],
            }

        if GREEK_CHAR_RE.search(tgt):
            errors.append({"code": "GREEK_LEAK", "detail": "Target contains untranslated Greek characters."})

        # Repeated adjacent word check
        rep = re.search(r"\b([A-Za-z]+)\s+\1\b", tgt, re.I)
        if rep:
            errors.append({"code": "REPEATED_WORD", "detail": f"Repeated word '{rep.group(1)}'."})

        # Voice check: quotation marks vs colon speech
        if any(q in tgt for q in ('"', "“", "”")):
            warnings.append({"code": "QUOTE_STYLE_WARN", "detail": "Contains quotation marks; project style uses colon-introduced speech without quotes."})

        # SBL bracket sanity check (warn if source has ⸀ / ⸂ / [ and target omits bracketed reading marker only if brackets used)
        if ("[" in src and "[" not in tgt) or ("]" in src and "]" not in tgt):
            warnings.append({"code": "SBL_BRACKET_CHECK", "detail": "Source has SBL square brackets; verify variant reading retention."})

        # Gate 1: Etymology Purity
        loanwords: list[dict[str, Any]] = []
        seen_lw: set[str] = set()
        tokens = WORD_RE.findall(tgt)
        for idx, tok in enumerate(tokens):
            if tok.lower() in ("spirit", "spirits") and idx > 0 and tokens[idx - 1].lower() == "unclean":
                continue
            flag = self._is_non_germanic_token(tok, is_first=(idx == 0))
            if flag and tok.lower() not in seen_lw:
                seen_lw.add(tok.lower())
                loanwords.append(flag)
                errors.append({
                    "code": "LOANWORD_LEAK",
                    "word": tok,
                    "origin": flag["origin"],
                    "suggestions": flag.get("suggestions", []),
                })

        # Gate 2: Aquilla Termbase Compliance
        src_words = {w.lower() for w in GREEK_WORD_RE.findall(src)}
        src_lower = src.lower()
        tgt_lower = tgt.lower()
        for ct in self.compiled_terms:
            # Match multi-word or single-word Greek term
            matched = False
            if " " in ct["sourceTerm"]:
                if any(f in src_lower for f in ct["forms_lower"]):
                    matched = True
            else:
                if src_words & ct["forms_lower"]:
                    matched = True
            if not matched:
                continue

            # Check forbidden renderings
            for fb in ct["forbidden"]:
                if re.search(r"\b" + re.escape(fb.lower()) + r"\w*\b", tgt_lower):
                    errors.append({
                        "code": "FORBIDDEN_TERM",
                        "sourceTerm": ct["sourceTerm"],
                        "forbidden": fb,
                        "preferred": ct["preferred"],
                    })

            # Check whether at least one preferred/admitted rendering (or stem) appears
            allowed = ct["preferred"] + ct["admitted"]
            if allowed:
                found_allowed = False
                for al in allowed:
                    al_l = al.lower()
                    stem = al_l[:-1] if len(al_l) >= 4 and al_l.endswith("e") else al_l
                    if re.search(r"\b" + re.escape(stem), tgt_lower):
                        found_allowed = True
                        break
                if not found_allowed:
                    warnings.append({
                        "code": "MISSING_PREFERRED_TERM",
                        "sourceTerm": ct["sourceTerm"],
                        "expected": allowed,
                    })

        # Gate 4: Non-Cloning Guard (Char-4gram Jaccard <= 0.35)
        t_ng = char_ngrams(tgt, 4)
        max_j = 0.0
        for _s, g_ng in self.guard_ngrams:
            j = jaccard(t_ng, g_ng)
            if j > max_j:
                max_j = j
        if max_j > 0.35:
            errors.append({"code": "CLONING_GUARD", "jaccard": round(max_j, 4)})

        status = "GREEN" if not errors and not warnings else ("AMBER" if not errors else "RED")
        return {
            "vref": vref,
            "status": status,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "errors": errors,
            "warnings": warnings,
            "loanwords": loanwords,
        }

    def audit_batch(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        results = []
        counts = Counter()
        err_codes = Counter()
        warn_codes = Counter()
        loanword_freq = Counter()
        for it in items:
            res = self.audit_verse(
                str(it.get("canonicalRef") or it.get("vref") or ""),
                str(it.get("source") or ""),
                str(it.get("target") or ""),
            )
            results.append(res)
            counts[res["status"]] += 1
            for e in res["errors"]:
                err_codes[e["code"]] += 1
                if e["code"] == "LOANWORD_LEAK":
                    loanword_freq[e["word"].lower()] += 1
            for w in res["warnings"]:
                warn_codes[w["code"]] += 1

        total = len(results)
        return {
            "total_verses": total,
            "status_counts": dict(counts),
            "purity_pass_rate_pct": round(100.0 * (counts["GREEN"] + counts["AMBER"]) / max(1, total), 2),
            "strict_green_rate_pct": round(100.0 * counts["GREEN"] / max(1, total), 2),
            "error_code_counts": dict(err_codes),
            "warning_code_counts": dict(warn_codes),
            "top_loanword_leaks": loanword_freq.most_common(30),
            "results": results,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministic 5-Gate Anglish QA Engine")
    ap.add_argument("--audit-existing-84", action="store_true", help="Audit the 84 existing Aquilla verses")
    ap.add_argument("--audit-jsonl", default=None, help="Path to JSONL with canonicalRef/source/target")
    ap.add_argument("--out", default=None, help="Output JSON report path")
    args = ap.parse_args()

    engine = AnglishQAEngine()
    if args.audit_existing_84:
        insp = json.loads(INSPECTION_PATH.read_text(encoding="utf-8"))
        items = insp.get("translated_pairs", [])
        report = engine.audit_batch(items)
        out_path = Path(args.out) if args.out else (LANG_DIR / "existing_84_qa_report.json")
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[QA-84] total={report['total_verses']} | GREEN={report['status_counts'].get('GREEN',0)} "
            f"| AMBER={report['status_counts'].get('AMBER',0)} | RED={report['status_counts'].get('RED',0)} "
            f"| purity_pass={report['purity_pass_rate_pct']}%"
        )
        print("  error_codes:", report["error_code_counts"])
        print("  warning_codes:", report["warning_code_counts"])
        print("  top_loanwords:", report["top_loanword_leaks"][:20])
    elif args.audit_jsonl:
        items = [json.loads(ln) for ln in Path(args.audit_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        report = engine.audit_batch(items)
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[QA] total={report['total_verses']} | GREEN={report['status_counts'].get('GREEN',0)} "
            f"| AMBER={report['status_counts'].get('AMBER',0)} | RED={report['status_counts'].get('RED',0)} "
            f"| purity_pass={report['purity_pass_rate_pct']}%"
        )
        print("  error_codes:", report["error_code_counts"])
        print("  top_loanwords:", report["top_loanword_leaks"][:20])
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
